"""Episode-level Phase F head cross-fitting for G2, conditional on frozen upstream inputs.

The published Phase F model is never overwritten or used to initialize folds.
Only auxiliary fusion heads are fitted. This is NOT complete visual-chain OOF:
the detector, visual depth head, and input sigma calibration remain frozen.
"""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import distributed_training as distributed
from torch.utils.data import Subset
from tqdm import tqdm

from multimodal_fusion.scripts.common import atomic_json, clean, digest, sha_file
from multimodal_fusion.scripts.query_radar import PROJECT
from multimodal_fusion.localization.data import FusionDataset
from multimodal_fusion.localization.tensor_cache import CachedFusionDataset, prepare_tensor_cache
from multimodal_fusion.localization.model import LocalizationNetwork
from multimodal_fusion.localization.run import (atomic_torch, epoch_pass, make_loader, prediction_export,
    raw_model, seed_everything, to_device)
from ..src.data import WorldSources
from .run_state import atomic_jsonl
from world_model.scripts.source_compatibility import source_name, source_sha

SCHEMA = 'conditional_phase_f_head_episode_oof_v1'


class OOFCachedDataset(CachedFusionDataset):
    """Reopen verified mmap shards in each DDP worker instead of sharing 5 GiB.

    The parent validates every shard against the frozen source binding. Spawn
    sends only metadata and filenames, not thousands of tensor-storage handles.
    """
    @classmethod
    def from_cached(cls, cached):
        instance = cls.__new__(cls)
        instance.__dict__.update(cached.__dict__)
        return instance

    def __getstate__(self):
        return {**self.__dict__, '_shards': None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        episodes = dict.fromkeys(episode for episode, _ in self._locations)
        self._shards = {episode: torch.load(self.cache_root/(episode+'.pt'),
            map_location='cpu', mmap=True, weights_only=True) for episode in episodes}


def cached_subset(dataset, indices):
    subset = Subset(dataset, indices)
    # Subset does not forward dataset attributes; retain the zero-worker mmap
    # path so each epoch does not spawn redundant DataLoader processes.
    subset.tensor_cache = getattr(dataset, 'tensor_cache', False)
    return subset


def implementation_sha():
    root = Path(__file__).parents[2] / 'multimodal_fusion'
    files = [Path(__file__), *sorted((root/'localization').glob('*.py'))]
    return digest({str(Path(source_name(p)).relative_to(root)): distributed.source_identity(p,source_sha(p)) for p in files})


def read(path):
    return json.loads(Path(path).read_text())


def make_folds(episodes, count, seed):
    names = sorted(episodes)
    if type(count) is not int or not 2 <= count <= len(names) or len(set(names)) != len(names):
        raise ValueError('OOF requires at least two disjoint episode folds')
    rng = np.random.default_rng(seed)
    order = rng.permutation(names).tolist()
    return [sorted(order[i::count]) for i in range(count)]


def plan(args):
    root = Path(args.localization_root).resolve()
    complete = read(root/'complete.json')
    if complete.get('status') != 'complete':
        raise ValueError('Complete and freeze Phase F before preparing G2 OOF')
    original = complete['binding']
    split = read(args.splits)['splits']
    if set(split) != {'train', 'validation'} or set(split['train']) & set(split['validation']):
        raise ValueError('Expected disjoint TRAIN / Validation episodes, no TEST')
    if original['split_manifest_sha256'] != sha_file(args.splits) or original.get('GT_in_forward') is not False:
        raise ValueError('Phase F input split or GT-free declaration differs')
    names = original['datasets']['train']['episodes']
    if set(names) != set(split['train']):
        raise ValueError('Formal G2 preparation needs all TRAIN episodes, not a partial Phase F run')
    if set(original['datasets']['validation']['episodes']) != set(split['validation']):
        raise ValueError('Phase F validation export is incomplete')
    config = dict(original['config'])
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.loader_workers is not None:
        config['loader_workers'] = args.loader_workers
    if type(config['epochs']) is not int or config['epochs'] < 1 or config['loader_workers'] < 0:
        raise ValueError('Invalid auxiliary OOF training settings')
    for source, key in ((Path(args.query_root)/'summary.json', 'query_summary_sha256'),
                        (Path(args.shared_root)/'summary.json', 'shared_summary_sha256')):
        if read(source).get('status') != 'complete' or sha_file(source) != original['datasets']['train'][key]:
            raise ValueError('Phase F and prepared evidence versions differ: '+str(source))
    model = root/args.variant/'best.pt'
    if sha_file(model) != complete['artifacts_sha256'][f'{args.variant}/best.pt']:
        raise ValueError('Frozen Phase F checkpoint changed')
    folds = make_folds(names, args.folds, config['seed'])
    binding = dict(schema=SCHEMA, variant=args.variant, window=original['window'], config=config,
        implementation_sha256=implementation_sha(),
        phase_f_complete_sha256=sha_file(root/'complete.json'), main_checkpoint_sha256=sha_file(model),
        split_manifest_sha256=sha_file(args.splits), train_episodes=sorted(names),
        validation_episodes=sorted(split['validation']), folds=folds,
        phase_f_input_binding=original['datasets']['train'],
        initialization='independent random initialization; never main Phase F weights',
        selection='fixed epoch budget; neither held-out fold labels nor Validation select weights',
        training_input_scope='conditional_phase_f_head_oof', full_visual_oof=False,
        frozen_upstream=['detector', 'visual depth head', 'TRAIN sigma calibration', 'D1/E evidence'],
        TEST_added=False, main_models_modified=False)
    return binding


def verified(directory, binding=None):
    try:
        directory = Path(directory)
        marker = read(directory/'complete.json')
        if marker.get('status') != 'complete' or (binding is not None and marker.get('binding') != clean(binding)):
            return False
        files = marker['artifacts_sha256']
        return bool(files) and all(sha_file(directory/name) == value for name, value in files.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


@torch.inference_mode()
def export_fold(model, dataset, config, device, path, fold_index, checkpoint_sha):
    model.eval()
    with atomic_jsonl(path) as write:
        for batch in tqdm(make_loader(dataset, config), desc=f'Fusion OOF fold {fold_index}: held-out episodes',
                          unit='batch', dynamic_ncols=True, leave=False):
            output = model(to_device(batch['inputs'], device))
            for index, meta in enumerate(batch['metadata']):
                row = prediction_export(meta, output, index)
                row.update(model=raw_model(model).variant if hasattr(raw_model(model), 'variant') else config['_variant'],
                           split='train', fold_index=fold_index, checkpoint_sha256=checkpoint_sha,
                           prediction_scope='conditional_phase_f_head_oof', GT_in_prediction=False)
                write(row)


def fit_fold(dataset, fold_index, output, binding, device):
    device=distributed.device_for(device)
    config = binding['config']
    holdout = set(binding['folds'][fold_index])
    fit = set(binding['train_episodes']) - holdout
    folder = Path(output)/f'fold_{fold_index}'
    fold_binding = dict(parent_sha256=digest(binding), fold_index=fold_index,
                        fit_episodes=sorted(fit), heldout_episodes=sorted(holdout),
                        validation_used_for_fit=False, heldout_used_for_selection=False)
    if verified(folder, fold_binding):
        if distributed.primary():print(f'[G2 OOF] fold {fold_index}: 已完成，跳过。', flush=True)
        return read(folder/'complete.json')
    if distributed.launch(__name__,'fit_fold',(dataset,fold_index,str(output),binding,str(device)),device=device):
        return read(folder/'complete.json')
    folder.mkdir(parents=True, exist_ok=True)
    seed_everything(config['seed']+fold_index)
    model = LocalizationNetwork(binding['variant'], config).to(device)
    model = distributed.wrap(model,device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    first = 0
    history = []
    last = folder/'last.pt'
    if last.is_file():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved.get('binding') != fold_binding or saved.get('schema') != SCHEMA:
            if distributed.primary():print(f'[G2 OOF] fold {fold_index}: 输入或配置已改变，从随机初始化重新准备该辅助折。', flush=True)
        else:
            raw_model(model).load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            first = saved['epoch']; history = saved['history']; distributed.restore_rng(saved,device)
    training = cached_subset(dataset, [i for i, sample in enumerate(dataset.samples) if sample[0] in fit])
    heldout = cached_subset(dataset, [i for i, sample in enumerate(dataset.samples) if sample[0] in holdout])
    if not len(training) or not len(heldout):
        raise ValueError('Empty fit or held-out frames in OOF fold')
    started = time.monotonic()
    for epoch in range(first, config['epochs']):
        loader = make_loader(training, config, True, config['seed']+10000*fold_index+epoch)
        terms = epoch_pass(model, loader, device, config, optimizer,
                           f'Fusion OOF {fold_index+1}/{len(binding["folds"])} epoch {epoch+1}/{config["epochs"]}')
        history.append(dict(epoch=epoch+1, train=terms))
        states=distributed.gather_rng(device)
        if distributed.primary():
            atomic_torch(last, dict(schema=SCHEMA, binding=fold_binding, config=config, epoch=epoch+1,
                         model=raw_model(model).state_dict(), optimizer=optimizer.state_dict(), rng=states[0], rank_rng_states=states, history=history, execution=distributed.execution_record()))
            remaining=(time.monotonic()-started)/(epoch+1-first)*(config['epochs']-epoch-1)
            print(f'Fusion OOF fold {fold_index+1}/{len(binding["folds"])} epoch {epoch+1}/{config["epochs"]} '
                  f'loss={terms["loss"]:.4f}, huber={terms["huber"]:.4f}, nll={terms["nll"]:.4f}, '
                  f'ETA={int(remaining)//3600}:{int(remaining)%3600//60:02d}:{int(remaining)%60:02d}', flush=True)
        distributed.barrier()
    if not distributed.primary():
        distributed.barrier();return read(folder/'complete.json')
    # Final fixed-budget weights, not a checkpoint selected on the held-out fold.
    atomic_torch(folder/'model.pt', dict(schema=SCHEMA, binding=fold_binding,
                 config=config, epoch=config['epochs'], model=raw_model(model).state_dict(),execution=distributed.execution_record()))
    checkpoint_sha = sha_file(folder/'model.pt')
    export_fold(raw_model(model), heldout, dict(config, _variant=binding['variant']), device,
                folder/'predictions.jsonl', fold_index, checkpoint_sha)
    atomic_json(folder/'history.json', history)
    marker = dict(status='complete', binding=fold_binding, checkpoint_sha256=checkpoint_sha,
                  artifacts_sha256={p: sha_file(folder/p) for p in ('model.pt', 'last.pt', 'history.json', 'predictions.jsonl')})
    atomic_json(folder/'complete.json', marker)
    distributed.barrier()
    return marker


def run(args):
    if not (Path(args.localization_root)/'complete.json').is_file():
        print('[G2 OOF] 缺少完整 Phase F 预测。', flush=True)
        return 1 if args.check_only else 2
    binding = plan(args)
    output = Path(args.oof_root).resolve()
    for source in (args.localization_root, args.query_root, args.shared_root, args.data_root, args.visual_root):
        path = Path(source).resolve()
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError('Auxiliary OOF output must be separate from frozen inputs')
    if verified(output, binding):
        print('[G2 OOF] 融合头条件 OOF 预测校验通过，跳过。', flush=True)
        return 0
    if args.check_only:
        print('[G2 OOF] 需要准备 TRAIN episode 级辅助融合头 OOF；不会覆盖原模型。', flush=True)
        return 1
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.oof.lock').open('a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another process is preparing these OOF outputs') from None
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but unavailable')
        device = torch.device(args.device)
        dataset = FusionDataset(args.query_root, args.shared_root, args.visual_root, args.data_root,
                                args.splits, split='train', window=binding['window'])
        if dataset.binding['source_sha256'] != binding['phase_f_input_binding']['source_sha256']:
            raise ValueError('Frozen Phase F TRAIN input artifacts changed')
        expected = dataset.expected
        if binding['config'].get('tensor_cache', True):
            cache_root = Path(args.localization_root)/'training_cache'/'tensors'
            try:
                cached = prepare_tensor_cache(dataset, cache_root, check_only=True)
                print('[G2 OOF] Reusing verified frozen fusion tensor cache (read-only).', flush=True)
            except (OSError, ValueError):
                cached = prepare_tensor_cache(dataset, output/'training_cache'/'tensors',
                    workers=binding['config'].get('tensor_cache_workers', 8))
            dataset = OOFCachedDataset.from_cached(cached)
        atomic_json(output/'run_config.json', binding)
        artifacts = ['run_config.json']
        for i in range(len(binding['folds'])):
            marker = fit_fold(dataset, i, output, binding, device)
            artifacts.append(f'fold_{i}/complete.json')
            artifacts.extend(f'fold_{i}/{name}' for name in marker['artifacts_sha256'])
        # Detect concurrent changes rather than publishing mismatched training receipts.
        if plan(args) != binding:
            raise ValueError('OOF source/configuration changed during preparation')
        for path, expected_sha in expected.items():
            if sha_file(path) != expected_sha:
                raise ValueError('OOF training input changed during preparation: '+path)
        atomic_json(output/'complete.json', dict(status='complete', binding=binding,
                    artifacts_sha256={p: sha_file(output/p) for p in artifacts}))
    print('[G2 OOF] Complete: '+str(output), flush=True)
    return 0


def load_oof_sources(oof_root, localization_root, query_root, splits_path, variant='B2', transverse_std_m=.5):
    """Replace TRAIN indices with verified held-out predictions; keep frozen Validation."""
    root = Path(oof_root).resolve()
    if not verified(root):
        raise ValueError('Complete verified conditional Phase F OOF before G2 training')
    marker = read(root/'complete.json'); binding = marker['binding']
    if binding.get('schema') != SCHEMA or binding['variant'] != variant:
        raise ValueError('OOF model/schema mismatch')
    if binding['implementation_sha256'] != implementation_sha():
        raise ValueError('OOF preparation implementation changed; refresh auxiliary folds')
    if binding['phase_f_complete_sha256'] != sha_file(Path(localization_root)/'complete.json') or binding['split_manifest_sha256'] != sha_file(splits_path):
        raise ValueError('OOF and frozen Phase F/split sources differ')
    source = WorldSources(localization_root, query_root, splits_path, variant, transverse_std_m)
    train = set(read(splits_path)['splits']['train'])
    if train != set(binding['train_episodes']) or source.window != binding['window']:
        raise ValueError('OOF training episode scope differs')
    replacements = {}; seen = set()
    source._source_files[str(root/'complete.json')] = sha_file(root/'complete.json')
    for fold, heldout_list in enumerate(binding['folds']):
        directory = root/f'fold_{fold}'; record = read(directory/'complete.json')
        heldout = set(heldout_list); expected = dict(parent_sha256=digest(binding), fold_index=fold,
            fit_episodes=sorted(train-heldout), heldout_episodes=sorted(heldout),
            validation_used_for_fit=False, heldout_used_for_selection=False)
        if not heldout or seen & heldout or not heldout <= train or not verified(directory, expected):
            raise ValueError('OOF episode exclusion or artifact checks failed')
        seen |= heldout
        checkpoint_sha = sha_file(directory/'model.pt')
        if checkpoint_sha != record['checkpoint_sha256']:
            raise ValueError('OOF checkpoint changed')
        prediction = directory/'predictions.jsonl'
        for path in (directory/'complete.json', directory/'model.pt', prediction):
            source._source_files[str(path)] = sha_file(path)
        stat = prediction.stat(); source._prediction_stat[str(prediction)] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        with prediction.open('rb') as stream:
            while True:
                offset = stream.tell(); raw = stream.readline()
                if not raw:
                    break
                row = json.loads(raw); name = row['episode_id']
                if (name not in heldout or row.get('prediction_scope') != 'conditional_phase_f_head_oof'
                    or row.get('checkpoint_sha256') != checkpoint_sha or row.get('fold_index') != fold
                    or row.get('model') != variant or row.get('coordinate_frame') != 'base_local'):
                    raise ValueError('OOF prediction attribution/held-out episode mismatch')
                replacements.setdefault(name, []).append((int(row['frame_idx']), float(row['physical_time_s']), prediction, offset))
    if seen != train or set(replacements) != train:
        raise ValueError('OOF does not cover every TRAIN episode exactly once')
    for name, rows in replacements.items():
        if [(r[0], r[1]) for r in rows] != [(r[0], r[1]) for r in source._indices[name]]:
            raise ValueError('OOF must preserve every physical frame in each episode')
        source._indices[name] = rows
    source.binding = {**source.binding, 'schema': SCHEMA,
        'TRAIN_scope': 'conditional_phase_f_head_oof', 'training_input_scope': 'conditional_phase_f_head_oof',
        'training_predictions': 'conditional_phase_f_head_oof', 'training_oof_validated': True,
        'full_visual_oof': False, 'frozen_visual_frontend': True,
        'oof_complete_sha256': sha_file(root/'complete.json'), 'fold_count': len(binding['folds']),
        'folds': binding['folds'], 'sources_sha256': digest(source._source_files), 'sources': source._source_files}
    return source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    base = PROJECT/'results/joint_processing'
    parser.add_argument('--oof-root', default=str(base/'world_model/learning/oof_localization'))
    parser.add_argument('--localization-root', default=str(base/'localization'))
    parser.add_argument('--query-root', default=str(base/'radar_queries'))
    parser.add_argument('--shared-root', default=str(base/'shared_evidence'))
    parser.add_argument('--visual-root', default=str(PROJECT/'results/uav_vision'))
    parser.add_argument('--data-root', default=str(PROJECT/'data'))
    parser.add_argument('--splits', default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    parser.add_argument('--variant', choices=('B2',), default='B2')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--loader-workers', type=int)
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--gpus')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('[G2 OOF] '+str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
