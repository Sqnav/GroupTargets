"""G2: learn hierarchical dynamics from unfiltered causal fusion observation histories."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import distributed_training as distributed

from multimodal_fusion.scripts.common import atomic_json, clean, digest, sha_file
from multimodal_fusion.scripts.query_radar import PROJECT
MODULE = Path(__file__).resolve().parents[1]
from ..src.evaluation import OfflineEvaluator
from ..src.tracker import HierarchicalTracker, SOURCE_MODE
from ..src.learning.data import prepare_sequences, validate_sequence_cache, SequenceDataset, collate_sequences
from ..src.learning.model import HierarchicalDynamicsNetwork, INPUT_CONTRACT, FORECAST_INITIALIZATION
from ..src.learning.losses import hierarchical_dynamics_loss
from ..src.learning.contracts import GROUP_CONTRACT, GROUP_DEFINITION, MOTION_CONTRACT
from .prepare_oof import load_oof_sources
from world_model.scripts.source_compatibility import core_files, source_key, source_sha

SCHEMA = 'hierarchical_group_member_world_dynamics_fixed_cohort_v3'
CHI2_3_95 = 7.814727903251179


def implementation_sha():
    return digest({source_key(p): distributed.source_identity(p,source_sha(p)) for p in core_files(recursive=True)})


def compact_binding(binding):
    return {key: value for key, value in binding.items() if key != 'sources'}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        torch.save(value, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def to_device(values, device):
    return {key: value.to(device, non_blocking=device.type == 'cuda') if torch.is_tensor(value) else value
            for key, value in values.items()}


def raw_model(model):
    return distributed.unwrap(model)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def checkpoint_load(path, binding):
    record = torch.load(path, map_location='cpu', weights_only=False)
    if record.get('schema') != SCHEMA or record.get('binding') != clean(binding):
        raise ValueError('G2 checkpoint inputs/config/code changed: ' + str(path))
    return record


def complete(output, binding):
    try:
        marker = json.loads((Path(output) / 'complete.json').read_text())
        artifacts = marker['artifacts_sha256']
        return (marker.get('status') == 'complete' and marker.get('binding') == clean(binding)
                and bool(artifacts) and all(sha_file(Path(output) / name) == sha for name, sha in artifacts.items()))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def make_loader(dataset, config, training=False, epoch=0):
    return DataLoader(dataset, batch_size=config['batch_size'], shuffle=training,
                      num_workers=config['loader_workers'], collate_fn=collate_sequences,
                      generator=torch.Generator().manual_seed(config['seed'] + epoch),
                      pin_memory=torch.cuda.is_available(), persistent_workers=False)


def configure_episode_cache(datasets, config, device):
    """Retain decoded sequences within a conservative host-RAM allowance.

    Randomly shuffled training otherwise reloads a whole NPZ for almost every
    sample with the default two-episode LRU. This changes only cache capacity.
    Each rank/loader process and both splits share a total 10% RAM allowance.
    """
    try:
        available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
    except (OSError, StopIteration, ValueError):
        return
    ranks = max(1, torch.cuda.device_count()) if str(device).startswith('cuda') else 1
    copies = ranks * (int(config['loader_workers']) + 1) * max(1, len(datasets))
    budget = available * .10 / copies
    for split, dataset in datasets.items():
        largest = 1
        for episode in dataset.episodes:
            with zipfile.ZipFile(dataset.root/'episodes'/(episode+'.npz')) as archive:
                largest = max(largest, sum(entry.file_size for entry in archive.infolist()))
        # Account for arrays, temporary decode buffers and Python overhead.
        dataset.cache_size = max(2, min(len(dataset.episodes), int(budget/(2*largest))))
        print(f'[G2 cache] {split}: retain {dataset.cache_size}/{len(dataset.episodes)} decoded episodes per process; '
              f'RAM allowance={budget/2**30:.2f} GiB.', flush=True)


def horizon_batch(batch, horizon, device):
    """Only the future query schedule is shortened; GT never enters model inputs."""
    inputs = to_device(batch['inputs'], device)
    inputs['future_dt'] = inputs['future_dt'][:, :horizon]
    labels = to_device(batch['labels'], device)
    # All sequence labels carry future time on dimension 1; metadata is separate.
    labels = {key: value[:, :horizon] if torch.is_tensor(value) and value.ndim >= 2 else value
              for key, value in labels.items()}
    return inputs, labels


def paired_mask(output, labels, baseline=None):
    valid = labels['member_valid'].bool() & torch.isfinite(labels['position']).all(-1)
    available = labels.get('future_available')
    if available is not None:
        valid &= available.bool()[..., None]
    if baseline is not None:
        valid &= baseline['member_valid'].bool()
    dropped = valid & ~output['member_valid'].bool()
    if bool(dropped.any()):
        raise ValueError('G2 dropped evaluated origin members; paired evaluation population must remain fixed')
    if not bool(torch.isfinite(output['position'][valid]).all()):
        raise ValueError('Nonfinite G2 positions on valid members')
    return valid


def epoch_pass(model, loader, device, config, optimizer=None, description='G2 validation'):
    training = optimizer is not None
    model.train(training)
    horizon = config['train_horizon_frames']
    totals = dict(loss=0., count=0, distance=0., position_count=0)
    with tqdm(loader, desc=description, unit='batch', dynamic_ncols=True, leave=False,disable=not distributed.primary()) as progress:
        for batch in progress:
            inputs, labels = horizon_batch(batch, horizon, device)
            with torch.enable_grad() if training else torch.inference_mode():
                output = model(inputs)
                loss, terms = hierarchical_dynamics_loss(output, labels, config)
                count = int(terms['count'])
                if not bool(torch.isfinite(loss)):
                    raise ValueError('Nonfinite G2 loss')
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'])
                    if not bool(torch.isfinite(norm)):
                        raise ValueError('Nonfinite G2 gradient')
                    if count:optimizer.step()
            totals['count'] += count
            totals['loss'] += float(loss.detach()) * count
            for key, value in terms.items():
                if key != 'count' and (torch.is_tensor(value) and value.numel() == 1 or isinstance(value, (float, int))):
                    totals[key] = totals.get(key, 0.) + float(value) * count
            baseline_valid = batch['baseline']['member_valid'][:, :horizon].to(device)
            mask = paired_mask(output, labels, {'member_valid': baseline_valid})
            mask &= mask.all(dim=1, keepdim=True)
            distance = torch.linalg.vector_norm(output['position'] - torch.nan_to_num(labels['position']), dim=-1)
            totals['distance'] += float(distance[mask].sum())
            totals['position_count'] += int(mask.sum())
            progress.set_postfix(loss=f"{totals['loss'] / max(totals['count'], 1):.4f}",
                                 ADE=f"{totals['distance'] / max(totals['position_count'], 1):.3f}m")
    if not totals['count'] or not totals['position_count']:
        raise ValueError('No valid supervised G2 trajectories in selected split')
    result = {key: value / totals['count'] for key, value in totals.items()
              if key not in ('count', 'distance', 'position_count')}
    return {**result, 'count': totals['count'], 'position_count': totals['position_count'],
            'ade_5_m': totals['distance'] / totals['position_count']}


def train_model(train, validation, output, config, binding, device):
    """Resume a fixed training budget; only G2 parameters enter the optimizer."""
    output = Path(output);device=distributed.device_for(device)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config['seed'])
    model = HierarchicalDynamicsNetwork(config).to(device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    history, first, best = [], 0, float('inf')
    last = output / 'last.pt'
    if last.exists():
        try:
            record = checkpoint_load(last, binding)
        except ValueError:
            # Keep previous weights reviewable; they cannot initialize a new input contract.
            previous = output / 'previous_checkpoints' / sha_file(last)[:16]
            previous.mkdir(parents=True, exist_ok=True)
            for name in ('best.pt', 'last.pt', 'history.json', 'loss.png', 'complete.json'):
                source = output / name
                if source.is_file():
                    destination = previous / name
                    if destination.exists() and sha_file(destination) != sha_file(source):
                        raise ValueError('Previous checkpoint preservation conflict: ' + str(destination))
                    shutil.copy2(source, destination)
                    source.unlink()
            print('[world dynamics] G2 输入或配置已变更，重新训练；旧权重保留于 ' + str(previous), flush=True)
        else:
            raw_model(model).load_state_dict(record['model'])
            optimizer.load_state_dict(record['optimizer'])
            history, first, best = record['history'], record['epoch'], record['best_validation_ade_5_m']
            distributed.restore_rng(record,device)
            if distributed.primary():print(f'[world dynamics] Resume G2 epoch {first}/{config["epochs"]}', flush=True)
    if first > config['epochs']:
        raise ValueError('Checkpoint exceeds the configured training budget')
    if distributed.launch(__name__,'train_model',(train,validation,str(output),config,binding,str(device)),device=device):
        saved=checkpoint_load(output/'best.pt',binding)
        model.load_state_dict(saved['model']);return model
    model=distributed.wrap(model,device)
    start = time.monotonic()
    for epoch in range(first, config['epochs']):
        tr = epoch_pass(model, make_loader(train, config, True, epoch), device, config, optimizer,
                        f'G2 train {epoch + 1}/{config["epochs"]}')
        va = epoch_pass(model, make_loader(validation, config), device, config, None,
                        f'G2 validation {epoch + 1}/{config["epochs"]}')
        history.append(dict(epoch=epoch + 1, train=tr, validation=va))
        improved = va['ade_5_m'] < best
        best = min(best, va['ade_5_m'])
        states=distributed.gather_rng(device)
        if distributed.primary():
            record = dict(schema=SCHEMA, binding=clean(binding), epoch=epoch + 1,
                          model=raw_model(model).state_dict(), optimizer=optimizer.state_dict(),
                          rng=states[0], rank_rng_states=states, history=history, best_validation_ade_5_m=best,
                          trainable_parameters=count, config=config,execution=distributed.execution_record())
            if improved:
                atomic_torch(output / 'best.pt', record)
            atomic_torch(last, record)
            atomic_json(output / 'history.json', history)
            remaining = (time.monotonic() - start) / (epoch + 1 - first) * (config['epochs'] - epoch - 1)
            eta = f'{int(remaining) // 3600}:{int(remaining) % 3600 // 60:02d}:{int(remaining) % 60:02d}'
            print(f'G2 epoch {epoch + 1}/{config["epochs"]}, loss={tr["loss"]:.4f}, '
                  f'val_loss={va["loss"]:.4f}, val_ADE5={va["ade_5_m"]:.4f}m, ETA={eta}', flush=True)
        distributed.barrier()
    saved = checkpoint_load(output / 'best.pt', binding)
    raw_model(model).load_state_dict(saved['model'])
    if distributed.primary():plot_history(output, history)
    distributed.barrier()
    return raw_model(model)


def figure(size):
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / f'group_targets_world_dynamics_{os.getuid()}'))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=size, layout='constrained')
    FigureCanvasAgg(fig)
    return fig


def plot_history(output, history):
    fig = figure((11, 4))
    axes = fig.subplots(1, 2)
    epochs = [row['epoch'] for row in history]
    for split in ('train', 'validation'):
        axes[0].plot(epochs, [row[split]['loss'] for row in history], label=split)
        axes[1].plot(epochs, [row[split]['ade_5_m'] for row in history], label=split)
    for ax, label in zip(axes, ('Training objective', '5-frame ADE (m)')):
        ax.set_xlabel('Epoch')
        ax.set_ylabel(label)
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(Path(output) / 'loss.png', dpi=150)
    fig.clear()


def numpy_values(values):
    return {key: value.detach().cpu().numpy() if torch.is_tensor(value) else value for key, value in values.items()}


def covariance_coverage(error, covariance):
    if not len(error):
        return 0, 0
    covariance = .5 * (covariance + np.swapaxes(covariance, -1, -2))
    if not np.isfinite(covariance).all():
        raise ValueError('Nonfinite predicted forecast covariance')
    eigenvalues = np.linalg.eigvalsh(covariance)
    if np.any(eigenvalues <= 0):
        raise ValueError('Forecast covariance must be positive definite')
    distance = np.einsum('...i,...i->...', error, np.linalg.solve(covariance, error[..., None])[..., 0])
    return int(np.count_nonzero(distance <= CHI2_3_95)), len(error)


def empty_metric():
    return dict(origins=0, trajectories=0, points=0, distance=0., squared_distance=0., final_distance=0.,
                covered=0, covariance_count=0, group_points=0, group_squared=0., shape_sum=0., shape_points=0,
                cohort_group_expected_points=0, cohort_group_missing_labels=0, full_population_mismatch=0,
                full_group_points=0, full_group_squared=0., full_shape_sum=0., full_shape_points=0,
                all_gt_member_steps=0, anchored_member_steps=0, partial_trajectories=0,
                origin_gt_count=0, origin_anchored_gt_count=0, missing_origin_gt_anchors=0,
                duplicate_gt_identity_claims=0, unlabelled_world_track_count=0,
                full_group_expected_points=0, full_group_missing_points=0)


def accumulate_metrics(storage, batch, output, horizons):
    """Paired G1/G2 evaluation uses the same origin identities and future GT masks."""
    predicted = numpy_values(output)
    labels = numpy_values(batch['labels'])
    baseline = numpy_values(batch['baseline'])
    for index, metadata in enumerate(batch['metadata']):
        for horizon in horizons:
            if horizon not in metadata['eligible_horizons']:
                continue
            available = labels['future_available'][index, :horizon].astype(bool)
            if not available.all():
                raise ValueError('Eligible horizon contains padded future timestamps')
            cohort = labels['cohort_member'][index, :horizon].astype(bool)
            if not np.array_equal(cohort, np.broadcast_to(cohort[:1],cohort.shape)):
                raise ValueError('Evaluation cohort changed during forecast')
            for values in (baseline, predicted):
                if not np.array_equal(values['member_valid'][index, :horizon].astype(bool),cohort):
                    raise ValueError('G1/G2 must predict exactly the same fixed origin cohort')
            complete_labels = cohort.any(-1) & ((~cohort) | labels['member_valid'][index, :horizon].astype(bool)).all(-1)
            if np.any(labels['group_valid'][index, :horizon].astype(bool) & ~complete_labels):
                raise ValueError('Incomplete cohort cannot enter fixed-cohort group metrics')
            mask = labels['member_valid'][index, :horizon].astype(bool)
            mask &= baseline['member_valid'][index, :horizon].astype(bool)
            mask &= np.isfinite(labels['position'][index, :horizon]).all(-1)
            if np.any(mask & ~predicted['member_valid'][index, :horizon].astype(bool)):
                raise ValueError('G2 and G1 must retain the same supervised origin identities')
            # ADE and FDE use members whose complete requested trajectory is labeled.
            members = mask.all(0)
            group_mask = labels['group_valid'][index, :horizon].astype(bool)
            group_mask &= baseline['group_valid'][index, :horizon].astype(bool)
            if np.any(group_mask & ~predicted['group_valid'][index, :horizon].astype(bool)):
                raise ValueError('G2 invalid group state changes the paired evaluation population')
            full_valid = labels['full_group_valid'][index, :horizon].astype(bool)
            operational_group = baseline['group_valid'][index, :horizon].astype(bool)
            if np.any(full_valid & operational_group & ~predicted['group_valid'][index, :horizon].astype(bool)):
                raise ValueError('G2 dropped a valid G1 group forecast from full-GT evaluation')
            for name, values in (('G1', baseline), ('G2', predicted)):
                current = storage.setdefault(name, {}).setdefault(str(horizon), empty_metric())
                current['origins'] += 1
                expected_group = cohort.any(-1)
                current['cohort_group_expected_points'] += int(expected_group.sum())
                current['cohort_group_missing_labels'] += int((expected_group & ~labels['group_valid'][index, :horizon].astype(bool)).sum())
                current['full_population_mismatch'] += int((full_valid & operational_group
                    & ~labels['full_group_same_cohort'][index, :horizon].astype(bool)).sum())
                current['trajectories'] += int(members.sum())
                current['all_gt_member_steps'] += int(labels['full_group_count'][index, :horizon].sum())
                current['anchored_member_steps'] += int(mask.sum())
                current['partial_trajectories'] += int((mask.any(0) & ~members).sum())
                for key, source in (('origin_gt_count', 'all_gt_count'),
                                    ('origin_anchored_gt_count', 'anchored_gt_count'),
                                    ('missing_origin_gt_anchors', 'missing_origin_gt_anchors'),
                                    ('duplicate_gt_identity_claims', 'duplicate_gt_identity_claims'),
                                    ('unlabelled_world_track_count', 'unlabelled_world_track_count')):
                    current[key] += int(metadata.get(source, 0))
                current['full_group_expected_points'] += int(full_valid.sum())
                current['full_group_missing_points'] += int((full_valid & ~operational_group).sum())
                error = values['position'][index, :horizon, members] - labels['position'][index, :horizon, members]
                # NumPy advanced indexing can move the selected member axis; the
                # aggregate is invariant, while FDE is explicitly indexed below.
                error = error.reshape(-1, 3)
                if not np.isfinite(error).all():
                    raise ValueError('Nonfinite paired forecast error')
                distance = np.linalg.norm(error, axis=-1)
                current['points'] += len(distance)
                current['distance'] += float(distance.sum())
                current['squared_distance'] += float((distance ** 2).sum())
                final_error = values['position'][index, horizon - 1, members] - labels['position'][index, horizon - 1, members]
                current['final_distance'] += float(np.linalg.norm(final_error, axis=-1).sum())
                covariance = values['covariance'][index, :horizon, members].reshape(-1, 3, 3)
                covered, covariance_count = covariance_coverage(error, covariance)
                current['covered'] += covered
                current['covariance_count'] += covariance_count
                for prefix, center_key, covariance_key, valid_key in (
                        ('', 'group_center', 'group_spatial_covariance', 'group_valid'),
                        ('full_', 'full_group_center', 'full_group_spatial_covariance', 'full_group_valid')):
                    if center_key not in labels:
                        continue
                    valid = (operational_group if prefix == 'full_' else group_mask)
                    valid = valid & labels[valid_key][index, :horizon].astype(bool)
                    center_error = values['group_center'][index, :horizon][valid] - labels[center_key][index, :horizon][valid]
                    shape_valid = valid & values['shape_valid'][index, :horizon].astype(bool)
                    shape_valid &= ((labels['full_group_count'][index, :horizon] >= 2) if prefix == 'full_'
                                    else labels['shape_valid'][index, :horizon].astype(bool))
                    shape_error = (values['group_spatial_covariance'][index, :horizon][shape_valid]
                                   - labels[covariance_key][index, :horizon][shape_valid])
                    current[prefix + 'shape_points'] += int(shape_valid.sum())
                    if not np.isfinite(center_error).all() or not np.isfinite(shape_error).all():
                        raise ValueError('Nonfinite group forecast on a valid paired sample')
                    current[prefix + 'group_points'] += int(valid.sum())
                    current[prefix + 'group_squared'] += float(np.square(center_error).sum())
                    current[prefix + 'shape_sum'] += float(np.linalg.norm(shape_error, axis=(-1, -2)).sum())


def summarize_metrics(storage):
    result = {}
    for model, horizons in storage.items():
        result[model] = {}
        for horizon, value in horizons.items():
            points, trajectories, groups = value['points'], value['trajectories'], value['group_points']
            full_groups = value['full_group_points']
            result[model][horizon] = dict(
                forecast_horizon_frames=int(horizon), eligible_origins=value['origins'],
                paired_trajectories=trajectories, paired_position_points=points,
                all_gt_member_steps=value['all_gt_member_steps'],
                anchored_member_steps=value['anchored_member_steps'],
                partial_trajectories_excluded=value['partial_trajectories'],
                complete_trajectory_gt_coverage=points / value['all_gt_member_steps'] if value['all_gt_member_steps'] else None,
                origin_gt_count=value['origin_gt_count'], origin_anchored_gt_count=value['origin_anchored_gt_count'],
                origin_anchor_coverage=value['origin_anchored_gt_count'] / value['origin_gt_count'] if value['origin_gt_count'] else None,
                missing_origin_gt_anchors=value['missing_origin_gt_anchors'],
                duplicate_gt_identity_claims=value['duplicate_gt_identity_claims'],
                unlabelled_world_track_count=value['unlabelled_world_track_count'],
                ade_m=value['distance'] / points if points else None,
                fde_m=value['final_distance'] / trajectories if trajectories else None,
                position_rmse_m=np.sqrt(value['squared_distance'] / points) if points else None,
                covariance_95_coverage=value['covered'] / value['covariance_count'] if value['covariance_count'] else None,
                covariance_count=value['covariance_count'], anchored_group_points=groups,
                anchored_group_center_rmse_m=np.sqrt(value['group_squared'] / groups) if groups else None,
                anchored_shape_frobenius_m2=value['shape_sum'] / value['shape_points'] if value['shape_points'] else None,
                cohort_group_center_rmse_m=np.sqrt(value['group_squared'] / groups) if groups else None,
                cohort_shape_frobenius_m2=value['shape_sum'] / value['shape_points'] if value['shape_points'] else None,
                cohort_shape_points=value['shape_points'],
                cohort_group_expected_points=value['cohort_group_expected_points'],
                cohort_group_missing_labels=value['cohort_group_missing_labels'],
                cohort_group_label_coverage=groups / value['cohort_group_expected_points'] if value['cohort_group_expected_points'] else None,
                full_gt_population_mismatch_points=value['full_population_mismatch'],
                full_gt_group_points=full_groups,
                full_gt_group_expected_points=value['full_group_expected_points'],
                full_gt_group_missing_predictions=value['full_group_missing_points'],
                full_gt_group_center_rmse_m=np.sqrt(value['full_group_squared'] / full_groups) if full_groups else None,
                full_gt_shape_frobenius_m2=value['full_shape_sum'] / value['full_shape_points'] if value['full_shape_points'] else None,
                full_gt_shape_points=value['full_shape_points'])
    return clean(result)


def prediction_record(metadata, output, index, checkpoint_sha):
    """Explicit allowlist: neither GT identities, labels nor evaluation coverage are exported."""
    values = numpy_values(output)
    ids = metadata['world_track_ids']
    count = len(ids)
    states = []
    for step, timestamp in enumerate(metadata['future_times']):
        members = []
        for member in range(count):
            members.append(dict(world_track_id=ids[member], origin_detection_uid=metadata['origin_detection_uids'][member],
                                source_track_uid=metadata['origin_source_track_uids'][member],
                                position_3d=values['position'][index, step, member],
                                velocity=values['velocity'][index, step, member],
                                position_covariance=values['covariance'][index, step, member],
                                valid=bool(values['member_valid'][index, step, member]),
                                velocity_valid=bool(values['velocity_valid'][index, step, member]),
                                observed=False, forecast_only=True, source='g2_learned_forecast',
                                relative_position=values['relative_position'][index, step, member],
                                relative_velocity=(values['relative_velocity'][index, step, member]
                                    if values['relative_velocity_valid'][index, step, member] else None),
                                relative_velocity_valid=bool(values['relative_velocity_valid'][index, step, member])))
        states.append(dict(frame_idx=metadata['future_frame_indices'][step], physical_time_s=float(timestamp),
                           group=dict(center=values['group_center'][index, step],
                                      velocity=(values['group_velocity'][index, step]
                                          if values['group_velocity_valid'][index, step] else None),
                                      spatial_covariance=values['group_spatial_covariance'][index, step],
                                      valid=bool(values['group_valid'][index, step]),
                                      velocity_valid=bool(values['group_velocity_valid'][index, step]),
                                      shape_valid=bool(values['shape_valid'][index, step]),
                                      member_count=int(values['member_valid'][index, step, :count].sum())), members=members))
    return clean(dict(episode_id=metadata['episode_id'], origin_frame_idx=metadata['origin_frame_idx'],
                      origin_time_s=metadata['origin_time_s'], history_frame_indices=metadata['history_frame_indices'],
                      coordinate_frame='base_local', checkpoint_sha256=checkpoint_sha,
                      mode='raw observation history + G2 open-loop learned rollout',
                      source_mode=SOURCE_MODE, input_contract=INPUT_CONTRACT, filtering_enabled=False,
                      forecast_initialization=FORECAST_INITIALIZATION,
                      group_contract=GROUP_CONTRACT, motion_contract=MOTION_CONTRACT,
                      cohort_world_track_ids=[uid for n,uid in enumerate(ids) if values['member_valid'][index,0,n]],
                      forecast_only=True, future_observations_used=False,
                      states=states))


class PredictionWriter:
    def __init__(self, output):
        self.output = Path(output)
        self.files = {}

    def write(self, name, record):
        if name not in self.files:
            path = self.output / 'predictions' / name / 'forecasts.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
            temporary.write_text('')
            self.files[name] = (path, temporary)
        with self.files[name][1].open('a') as stream:
            stream.write(json.dumps(clean(record), ensure_ascii=False, allow_nan=False) + '\n')

    def finish(self):
        paths = []
        for path, temporary in self.files.values():
            temporary.replace(path)
            paths.append(str(path.relative_to(self.output)))
        return paths

    def clean(self):
        for _, temporary in self.files.values():
            temporary.unlink(missing_ok=True)


def plot_forecast(path, batch, output, index):
    labels = numpy_values(batch['labels'])
    predicted = numpy_values(output)
    baseline = numpy_values(batch['baseline'])
    metadata = batch['metadata'][index]
    fig = figure((12, 5))
    spatial = fig.add_subplot(1, 2, 1, projection='3d')
    planar = fig.add_subplot(1, 2, 2)
    count = len(metadata['world_track_ids'])
    legend = set()
    for member in range(count):
        mask = labels['member_valid'][index, :, member].astype(bool) & labels['future_available'][index].astype(bool)
        for name, values, color, style in (('GT', labels, 'black', '-'), ('Raw CV', baseline, '#d88900', '--'),
                                           ('G2', predicted, '#0077bb', '-')):
            points = values['position'][index, :, member][mask]
            if not len(points):
                continue
            label = name if name not in legend else None
            spatial.plot(*points.T, color=color, linestyle=style, alpha=.8, label=label)
            planar.plot(points[:, 0], points[:, 1], color=color, linestyle=style, alpha=.8, label=label)
            legend.add(name)
    spatial.set(xlabel='Base X (m)', ylabel='Base Y (m)', zlabel='Base Z (m)')
    planar.set(xlabel='Base X (m)', ylabel='Base Y (m)')
    planar.set_aspect('equal', adjustable='datalim')
    planar.grid(alpha=.25)
    if legend:
        spatial.legend()
        planar.legend()
    fig.suptitle(f"{metadata['episode_id']} | origin frame {metadata['origin_frame_idx']} | no future observations")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    fig.clear()


def evaluate_and_export(model, datasets, output, config, device):
    model.eval()
    checkpoint_sha = sha_file(Path(output) / 'best.pt')
    writer = PredictionWriter(output)
    metrics, artifacts, visualized = {}, [], {}
    try:
        for split, dataset in datasets.items():
            storage = {}
            with torch.inference_mode(), tqdm(make_loader(dataset, config), desc=f'G2 {split} rollout',
                                              unit='batch', dynamic_ncols=True) as progress:
                for batch in progress:
                    predicted = {key: value.detach().cpu() if torch.is_tensor(value) else value
                                 for key, value in model(to_device(batch['inputs'], device)).items()}
                    accumulate_metrics(storage, batch, predicted, config['forecast_horizons'])
                    for index, metadata in enumerate(batch['metadata']):
                        episode = metadata['episode_id']
                        writer.write(episode, prediction_record(metadata, predicted, index, checkpoint_sha))
                        if split != 'validation':
                            continue
                        if episode not in visualized and len(visualized) < config['visualization_episodes']:
                            visualized[episode] = 0
                        if episode in visualized and visualized[episode] < config['visualization_origins_per_episode']:
                            relative = f'visualizations/{episode}/origin_{metadata["origin_frame_idx"]:05d}.png'
                            plot_forecast(Path(output) / relative, batch, predicted, index)
                            artifacts.append(relative)
                            visualized[episode] += 1
            metrics[split] = summarize_metrics(storage)
        artifacts.extend(writer.finish())
    finally:
        writer.clean()
    result = dict(schema=SCHEMA, metrics=metrics, model_selection='validation ADE at 5 future frames',
                  source_mode=SOURCE_MODE, input_contract=INPUT_CONTRACT, filtering_enabled=False,
                  model_labels={'G1': 'raw_cv_baseline', 'G2': 'learned_dynamics_from_raw_observations'},
                  sequence_statistics=datasets['train'].manifest.get('counts', {}),
                  sequence_counts={split: len(dataset) for split, dataset in datasets.items()},
                  paired_population='same forecast origins and GT identities fixed by origin detector matching; full labeled trajectories',
                  group_metrics=GROUP_DEFINITION, group_contract=GROUP_CONTRACT,
                  full_gt_metrics='population-mismatch diagnostic, not the fixed-cohort prediction task',
                  train_metrics='in-sample G2 diagnostics; not generalization results',
                  uncertainty='empirical 95% ellipsoid coverage; not a declaration of calibrated corrected uncertainty',
                  no_TEST=True, future_observations_used=False)
    atomic_json(Path(output) / 'metrics.json', result)
    return result, artifacts


def write_report(output, metrics, config, binding):
    lines = ['# G2 群体—成员动力学训练与验收', '',
             'G1 直接保留融合定位观测，按上游 Track UID 对齐历史并计算当前群状态；G2 读取过去 10 帧带缺失掩码的真实观测历史，独立向前滚动。',
             '当前观测不经过 IMM、Kalman 或平滑；缺失槽位没有补造位置，member_valid=false，但存活身份由 member_alive 单独保留。',
             'G2 从最后一次有效历史观测初始化；如起点缺测，仅在预测分支按历史运动量补偿已过去的时间，不把该临时状态写回观测。',
             'G1 指标是显式 raw_cv_baseline 匀速外推基线，不是滤波后的定位精度。',
             '滚动过程中不读未来观测、不进行 teacher forcing、不重新调用检测器或定位头。',
             '只训练轻量群体—成员动力学模型；原有 DINOv3、视觉深度头、主 B2 和 G1 均保持冻结。', '',
             'TRAIN 使用条件化的 Phase F 头级 OOF 输入：同一航迹不参与生成其预测的辅助 B2 训练。',
             '这不是完整视觉前端 OOF；既有视觉特征和 σ 校准的训练边界保留在来源绑定中。',
             'validation 使用原有冻结 B2；不增加 TEST。模型选择只看 validation 的 5 帧 ADE。', '',
             f'训练预算：{config["epochs"]} epochs，batch={config["batch_size"]}，history=10，训练滚动=5 帧，验收=5/10 帧。',
             '10 帧结果衡量训练长度之外的开放滚动，短航迹不补造 GT；实际物理时间来自时间戳。', '',
             '| 模型 | 未来帧数 | 配对轨迹数 | ADE(m) | FDE(m) | 固定成员群中心 RMSE(m) | 固定成员形状 Frobenius(m²) | 95% 椭球覆盖率 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    validation = metrics['metrics'].get('validation', {})
    def fmt(value):
        return '—' if value is None else f'{value:.4f}'
    for name in ('G1', 'G2'):
        for horizon in config['forecast_horizons']:
            row = validation.get(name, {}).get(str(horizon))
            if row:
                values = [row[key] for key in ('ade_m', 'fde_m', 'cohort_group_center_rmse_m',
                                              'cohort_shape_frobenius_m2', 'covariance_95_coverage')]
                lines.append(f'| {name} | {horizon} | {row["paired_trajectories"]} | ' + ' | '.join(map(fmt, values)) + ' |')
    lines += ['', 'ADE/FDE 使用相同起点、相同身份和完整可评估未来轨迹；GT 只出现在标签、离线评价和带 GT 的检查图中。',
              'metrics.json 同时列出全 GT 成员步数、完整轨迹覆盖率、未锚定 GT、重复身份及缺失群预测，避免仅看可匹配子集。',
              '主表采用起点固定成员队列的算术中心及 1/N 空间协方差。任一队列成员缺少唯一 GT 对应或未来 GT 时，该步不进入群级/相对量监督；仍保留可用成员的位置监督。',
              'cohort_group_label_coverage 与 cohort_group_missing_labels 报告群标签覆盖率，避免只报告完整子集。全 GT 群指标另外保留为成员集合可能不同的诊断，full_gt_population_mismatch_points 显式统计不一致步数。',
              '空间协方差描述成员散布；position_covariance 描述定位/预测不确定性，两者分别保存。',
              '预测 JSONL 不包含 GT ID、GT 轨迹、误差或标签。TRAIN 预测是 G2 的训练内诊断，不代表泛化。',
              '主要文件：best.pt/last.pt、history.json/loss.png、metrics.json、predictions/<episode>/forecasts.jsonl、visualizations/。', '',
              '复现绑定：', '```json', json.dumps(clean(binding), ensure_ascii=False, indent=2), '```', '']
    (Path(output) / 'WORLD_DYNAMICS_REPORT_CN.md').write_text('\n'.join(lines))


def load_config(args):
    config = json.loads(Path(args.learning_config).read_text())
    for key in ('epochs', 'batch_size', 'learning_rate', 'loader_workers'):
        value = getattr(args, 'dynamics_' + key, None)
        if value is not None:
            config[key] = value
    for key in ('epochs', 'batch_size', 'hidden_dim', 'history_frames', 'train_horizon_frames', 'rollout_frames'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('Expected positive integer ' + key)
    for key in ('loader_workers', 'visualization_episodes', 'visualization_origins_per_episode'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError('Expected nonnegative integer ' + key)
    for key in ('learning_rate', 'gradient_clip_norm', 'transverse_std_m'):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError('Expected positive ' + key)
    if type(config['seed']) is not int or config['seed'] < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not np.isfinite(config['weight_decay']) or config['weight_decay'] < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    if config['history_frames'] != 10 or config['train_horizon_frames'] != 5 or config['rollout_frames'] != 10 or config['forecast_horizons'] != [5, 10]:
        raise ValueError('G2 interface is fixed: 10 history frames, 5 training future frames, 5/10 evaluation frames')
    HierarchicalTracker(config.get('tracker', {}))
    return config


def make_binding(config, sources, evaluator, datasets):
    return clean(dict(schema=SCHEMA, config=config, implementation_sha256=implementation_sha(),
                      sources=compact_binding(sources.binding), evaluation=compact_binding(evaluator.binding),
                      sequences={split: compact_binding(dataset.binding) for split, dataset in datasets.items()},
                      source_mode=SOURCE_MODE, input_contract=INPUT_CONTRACT, filtering_enabled=False,
                      forecast_initialization=FORECAST_INITIALIZATION,
                      group_contract=GROUP_CONTRACT, motion_contract=MOTION_CONTRACT,
                      baseline='raw_cv_baseline', training_predictions='conditional_phase_f_head_oof', GT_in_forward=False,
                      future_observations_used=False, TEST_added=False))


def remove_retired_exports(output, previous, current):
    """Replace generated exports in place, without touching OOF or user files."""
    output = Path(output).resolve()
    for relative in set(previous) - set(current):
        if not relative.startswith(('predictions/', 'visualizations/')):
            continue
        path = (output / relative).resolve()
        if not path.is_relative_to(output):
            continue
        path.unlink(missing_ok=True)
        parent = path.parent
        while parent != output:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent


def run(args):
    config = load_config(args)
    output = Path(args.learning_output).resolve()
    for source in (args.localization_root, args.query_root, args.visual_root, args.data_root):
        path = Path(source).resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError('G2 learning output must be separate from frozen source directories')
    oof_root = Path(args.oof_root).resolve() if args.oof_root else output / 'oof_localization'
    sources = load_oof_sources(oof_root, args.localization_root, args.query_root, args.splits,
                               variant=args.variant, transverse_std_m=config['transverse_std_m'])
    if sources.binding.get('training_predictions') != 'conditional_phase_f_head_oof':
        raise ValueError('G2 TRAIN requires validated conditional Phase F head OOF predictions')
    evaluator = OfflineEvaluator(args.data_root, args.visual_root, args.splits)
    cache = output / 'sequence_cache'
    if args.check_only:
        try:
            validate_sequence_cache(sources, evaluator, cache, config)
            datasets = {split: SequenceDataset(cache, split) for split in ('train', 'validation')}
            binding = make_binding(config, sources, evaluator, datasets)
            valid = complete(output, binding)
        except (OSError, ValueError, KeyError, TypeError):
            valid = False
        print('[world dynamics] ' + ('G2 outputs verified; no GPU needed.' if valid else 'G2 outputs missing or stale.'), flush=True)
        return 0 if valid else 1
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.learning.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('G2 learning output is occupied by another process; wait for that run to finish') from None
        prepare_sequences(sources, evaluator, cache, config)
        datasets = {split: SequenceDataset(cache, split) for split in ('train', 'validation')}
        if any(not len(dataset) for dataset in datasets.values()):
            raise ValueError('G2 requires nonempty TRAIN and validation histories with at least 5 real future frames')
        binding = make_binding(config, sources, evaluator, datasets)
        if complete(output, binding):
            print('[world dynamics] Completed G2 model, metrics and predictions verified; skip.', flush=True)
            return 0
        try:
            previous_artifacts = json.loads((output / 'complete.json').read_text()).get('artifacts_sha256', {})
        except (OSError, ValueError, TypeError):
            previous_artifacts = {}
        if args.gpus and 'CUDA_VISIBLE_DEVICES' not in os.environ:
            os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable; --device cpu supports a small engineering check')
        device = torch.device(args.device)
        configure_episode_cache(datasets, config, device)
        atomic_json(output / 'run_config.json', dict(binding=binding, device=str(device),
                    gpu_count=torch.cuda.device_count() if device.type == 'cuda' else 0,
                    sequence_counts={split: len(dataset) for split, dataset in datasets.items()}))
        model = train_model(datasets['train'], datasets['validation'], output, config, binding, device)
        metrics, artifacts = evaluate_and_export(model, datasets, output, config, device)
        write_report(output, metrics, config, binding)
        evaluator.validate_unchanged()
        for dataset in datasets.values():
            dataset.validate_unchanged()
        if hasattr(sources, 'validate_unchanged'):
            sources.validate_unchanged()
        if implementation_sha() != binding['implementation_sha256']:
            raise ValueError('World model source changed during G2 training')
        artifacts += ['best.pt', 'last.pt', 'history.json', 'loss.png', 'metrics.json', 'run_config.json', 'WORLD_DYNAMICS_REPORT_CN.md']
        remove_retired_exports(output, previous_artifacts, artifacts)
        atomic_json(output / 'complete.json', dict(status='complete', binding=binding,
                    artifacts_sha256={name: sha_file(output / name) for name in artifacts}))
    print('[world dynamics] Complete: ' + str(output / 'WORLD_DYNAMICS_REPORT_CN.md'), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learning-output', default=str(PROJECT / 'results/joint_processing/world_model/learning'))
    parser.add_argument('--learning-config', default=str(MODULE / 'configs/world_dynamics.json'))
    parser.add_argument('--oof-root')
    parser.add_argument('--localization-root', default=str(PROJECT / 'results/joint_processing/localization'))
    parser.add_argument('--query-root', default=str(PROJECT / 'results/joint_processing/radar_queries'))
    parser.add_argument('--visual-root', default=str(PROJECT / 'results/uav_vision'))
    parser.add_argument('--data-root', default=str(PROJECT / 'data'))
    parser.add_argument('--splits', default=str(PROJECT / 'code/uav_vision/configs/dataset_split.json'))
    parser.add_argument('--variant', choices=('B2',), default='B2')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--gpus', help='Resource launcher physical GPU indices/UUIDs; CUDA_VISIBLE_DEVICES takes precedence')
    parser.add_argument('--dynamics-epochs', type=int)
    parser.add_argument('--dynamics-batch-size', type=int)
    parser.add_argument('--dynamics-learning-rate', type=float)
    parser.add_argument('--dynamics-loader-workers', type=int)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        prefix = 'Not ready: ' if args.check_only else 'Error: '
        print('[world dynamics] ' + prefix + str(error), file=sys.stderr, flush=True)
        return 1 if args.check_only else 2


if __name__ == '__main__':
    raise SystemExit(main())
