"""Train and inspect a GT-conditioned group WAM without frozen perception."""
from contextlib import contextmanager
from dataclasses import asdict
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .. import SCHEMA
from ..layout import PROJECT, DEFAULT_OUTPUT, DATA, SPLITS, source_bindings, execution_sources, bindings_match
from ..src.controller import GTController
from ..src.data import GTDataset, collate_samples
from ..src.model import GroupWAM, ModelConfig

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


def episodes(values):
    if values is None:
        return None
    return [f'episode_{int(value):06d}' if value.isdigit() else value for value in values]


def model_config(args):
    values = {} if args.config is None else json.loads(Path(args.config).read_text())
    if args.tiny:
        values.update(image_size=32, hidden_dim=32, video_hidden_dim=48,
                      layers=2, heads=4, patch_size=8)
    return ModelConfig(**values)


def dataset(args, config, split):
    selected = episodes(args.train_episodes if split == 'train' else args.validation_episodes)
    return GTDataset(args.data_root, args.splits, split=split,
        history_frames=config.history_frames, horizon=config.horizon,
        image_size=config.image_size, episodes=selected,
        max_windows_per_episode=args.max_windows_per_episode, load_rgb=True)


def source_binding(args, config, datasets):
    files = source_bindings()
    split = json.loads(Path(args.splits).read_text())['splits']
    selected = {}
    for name in datasets:
        chosen = episodes(args.train_episodes if name == 'train' else args.validation_episodes)
        chosen = list(split[name]) if chosen is None else chosen
        selected[name] = chosen
        for episode in chosen:
            folder = Path(args.data_root) / episode
            for filename in ('metadata.json', 'frames.jsonl'):
                path = folder / filename
                files[str(path.resolve())] = digest(path)
    return dict(schema=SCHEMA, model=asdict(config),
        source='simulator_gt', causal_inputs=True, frozen_perception_models_used=[],
        future_GT_role='training_labels_and_offline_evaluation_only',
        action_definition='source-body displacement metres and wrapped yaw delta degrees',
        splits_sha256=digest(args.splits), episodes=selected,
        max_windows_per_episode=args.max_windows_per_episode,
        dataset_lengths={key: len(value) for key, value in datasets.items()},
        sources_sha256=files,
        rgb_binding='RGB is decoded when sampled; metadata/frame manifest and paths bound above')


def seed(value):
    random.seed(value)
    np.random.seed(value % (2**32))
    torch.manual_seed(value)


def evaluate_loss(model, data, args, device):
    model.eval()
    sums = dict(loss=0., action_loss=0., video_loss=0.)
    count = 0
    with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
        seed(args.seed + 99001)
        with torch.no_grad():
            for batch in DataLoader(data, batch_size=args.batch_size,
                                    collate_fn=collate_samples, shuffle=False):
                batch = move(batch, device)
                values = model.loss(batch)
                size = len(batch['inputs']['position'])
                for key in sums:
                    sums[key] += float(values[key]) * size
                count += size
    return {key: value / max(count, 1) for key, value in sums.items()}


class LossAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        return self.model.loss(batch)


def train_worker(args):
    primary = not dist.is_initialized() or dist.get_rank() == 0
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    device = torch.device('cuda', int(os.environ['LOCAL_RANK'])) if (
        args.device.startswith('cuda') and dist.is_initialized()) else torch.device(args.device)
    seed(args.seed)
    config = model_config(args)
    datasets = {split: dataset(args, config, split) for split in ('train', 'validation')}
    if any(len(data) == 0 for data in datasets.values()):
        raise ValueError('Both TRAIN and validation must contain usable GT windows')
    binding = source_binding(args, config, datasets)
    output = Path(args.output)
    model = GroupWAM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.01)
    history = []
    start_epoch = 0
    best = math.inf
    last = output / 'last.pt'
    if last.exists():
        if not args.resume:
            raise ValueError('Output already contains a checkpoint; use --resume or another --output')
        record = torch.load(last, map_location='cpu', weights_only=False)
        if not bindings_match(record['binding'], binding):
            raise ValueError('Resume rejected: GT sources, scope, configuration or WAM source changed')
        if record.get('training_parameters') != dict(seed=args.seed, batch_size=args.batch_size,
                learning_rate=args.learning_rate):
            raise ValueError('Resume training seed, global batch and learning rate must match')
        model.load_state_dict(record['model'])
        optimizer.load_state_dict(record['optimizer'])
        start_epoch, best, history = record['epoch'], record['best_validation_loss'], record['history']
    elif args.resume:
        raise ValueError('--resume requires an existing last.pt')
    if primary:
        atomic_json(output / 'run_config.json', dict(binding=binding, execution_sources_sha256=execution_sources(),
            training_parameters=dict(seed=args.seed, batch_size=args.batch_size,
                                     learning_rate=args.learning_rate), world_size=world))
    wrapped = LossAdapter(model)
    if world > 1:
        wrapped = DistributedDataParallel(wrapped,
            device_ids=[device.index] if device.type == 'cuda' else None,
            find_unused_parameters=True)
    for epoch in range(start_epoch, args.epochs):
        seed(args.seed + 100003 * epoch + rank)
        model.train()
        order = torch.randperm(len(datasets['train']), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        totals = torch.zeros(4, dtype=torch.float64, device=device)
        began = time.monotonic()
        for offset in range(0, len(order), args.batch_size):
            ids = order[offset:offset + args.batch_size]
            chunk = math.ceil(len(ids) / world)
            local_ids = [min(rank * chunk + index, len(ids) - 1) for index in range(chunk)]
            weights = torch.tensor([rank * chunk + index < len(ids) for index in range(chunk)],
                                   dtype=torch.float32, device=device)
            batch = move(collate_samples([datasets['train'][ids[index]] for index in local_ids]), device)
            optimizer.zero_grad(set_to_none=True)
            values = wrapped({'inputs': batch['inputs'], 'labels': batch['labels']})
            losses = values['per_sample_loss']
            objective = (losses * weights).sum() * world / len(ids)
            if not torch.isfinite(objective):
                raise ValueError('Non-finite WAM training loss')
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            for i, key in enumerate(('per_sample_loss', 'per_sample_action_loss', 'per_sample_video_loss')):
                totals[i] += (values[key].detach() * weights).sum().double()
            totals[3] += weights.sum()
        if world > 1:
            dist.all_reduce(totals)
        if primary:
            validation = evaluate_loss(model, datasets['validation'], args, device)
            row = dict(epoch=epoch + 1,
                train={key: float(totals[i] / totals[3]) for i, key in enumerate(('loss', 'action_loss', 'video_loss'))},
                validation=validation, elapsed_seconds=time.monotonic() - began)
            history.append(row)
            improved = validation['loss'] < best
            best = min(best, validation['loss'])
            record = dict(schema=SCHEMA, binding=binding, execution_sources_sha256=execution_sources(), model_config=asdict(config),
                model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1,
                best_validation_loss=best, history=history,
                training_parameters=dict(seed=args.seed, batch_size=args.batch_size,
                                         learning_rate=args.learning_rate), world_size=world)
            if improved:
                atomic_torch(output / 'best.pt', record)
            atomic_torch(last, record)
            atomic_json(output / 'history.json', history)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        if world > 1:
            dist.barrier()
    if primary:
        atomic_json(output / 'complete.json', dict(schema=SCHEMA, status='complete', binding=binding,
            completed_epochs=max(start_epoch, args.epochs), best_validation_loss=best,
            validation='held-out GT-conditioned flow loss; not closed-loop tracking accuracy',
            artifacts_sha256={path.name: digest(path) for path in (last, output / 'best.pt', output / 'history.json') if path.exists()}))


@contextmanager
def output_lock(path):
    path = Path(path).resolve()
    for protected in (PROJECT / 'data', PROJECT / 'code', PROJECT / 'weights'):
        if path == protected or path.is_relative_to(protected) or protected.is_relative_to(path):
            raise ValueError('WAM outputs must be separate from data, code and existing weights')
    if path == PROJECT / 'results' or path == PROJECT / 'results/joint_processing':
        raise ValueError('Choose a dedicated WAM result directory')
    path.mkdir(parents=True, exist_ok=True)
    with (path / '.wam.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('Another WAM run owns this output directory') from error
        yield path


def load_model(path, device):
    record = torch.load(path, map_location='cpu', weights_only=False)
    if record.get('schema') != SCHEMA:
        raise ValueError('Checkpoint is not a GT-conditioned GroupTargets WAM')
    config = ModelConfig(**record['model_config'])
    model = GroupWAM(config).to(device)
    model.load_state_dict(record['model'])
    return model.eval(), config


def jsonable(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def inspect(args):
    seed(args.seed)
    device = torch.device(args.device)
    if args.command == 'plan' and args.policy == 'wam' and not args.checkpoint:
        raise ValueError('WAM planning requires --checkpoint; use --policy feedback for the GT/CV baseline')
    if args.checkpoint:
        model, config = load_model(args.checkpoint, device)
    else:
        config = model_config(args)
        model = None if args.command == 'plan' and args.policy == 'feedback' else GroupWAM(config).to(device)
    split = args.split
    if split == 'train' and args.train_episodes is None:
        args.train_episodes = ['1']
    if split == 'validation' and args.validation_episodes is None:
        args.validation_episodes = ['801']
    data = dataset(args, config, split)
    if not len(data):
        raise ValueError('No complete action windows in the selected episodes')
    if not 0 <= args.index < len(data):
        raise ValueError('--index is outside the selected GT dataset')
    batch = move(collate_samples([data[args.index]]), device)
    controller = GTController(model if args.policy == 'wam' or args.command == 'check' else None,
        candidate_count=args.candidates, sampling_steps=args.sampling_steps,
        include_feedback=args.include_feedback)
    result = controller.step(batch['inputs'], generator=torch.Generator(device=device).manual_seed(args.seed))
    report = dict(schema=SCHEMA, input_source='current_and_past_simulator_gt',
        frozen_perception_models_used=[], backend=config.backend,
        sample=batch.get('metadata'), selected_windows=len(data),
        input_shapes={key: list(value.shape) for key, value in batch['inputs'].items()},
        first_action=result['first_action'], selected_sources=result['selected_sources'],
        scores=result['scores'], evaluation_semantics='single GT-conditioned plan; not closed-loop evaluation')
    if args.command == 'check':
        model.eval()
        with torch.no_grad():
            losses = model.loss(batch)
        report.update(losses={key: float(losses[key]) for key in ('loss', 'action_loss', 'video_loss')},
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(json.dumps(jsonable(report), ensure_ascii=False, indent=2, allow_nan=False))


def evaluate(args):
    if not args.checkpoint:
        raise ValueError('evaluate requires --checkpoint')
    device = torch.device(args.device)
    model, config = load_model(args.checkpoint, device)
    data = dataset(args, config, 'validation')
    if not len(data):
        raise ValueError('Empty validation scope')
    controller = GTController(model, candidate_count=args.candidates,
        sampling_steps=args.sampling_steps, include_feedback=args.include_feedback)
    baseline = GTController()
    errors = {'wam': [0., 0., 0], 'gt_cv_feedback': [0., 0., 0]}
    selected = {}
    with torch.no_grad():
        for index, batch in enumerate(DataLoader(data, batch_size=args.batch_size, collate_fn=collate_samples)):
            batch = move(batch, device)
            generator = torch.Generator(device=device).manual_seed(args.seed + index)
            for name, decision in (('wam', controller.step(batch['inputs'], generator=generator)),
                                   ('gt_cv_feedback', baseline.step(batch['inputs']))):
                valid = batch['labels']['action_valid'][:, 0].bool()
                delta = decision['first_action'] - batch['labels']['actions'][:, 0]
                errors[name][0] += float(delta[valid, :3].square().sum())
                yaw_delta = (delta[valid, 3] + 180.) % 360. - 180.
                errors[name][1] += float(yaw_delta.square().sum())
                errors[name][2] += int(valid.sum())
                if name == 'wam':
                    for source in decision['selected_sources']:
                        selected[source] = selected.get(source, 0) + 1
    report = dict(schema=SCHEMA, evaluation='recorded_origin_GT_conditioned_action_imitation',
        future_GT_role='labels_only', frozen_perception_models_used=[], backend=config.backend,
        windows=len(data), flow_loss=evaluate_loss(model, data, args, device),
        first_action_metrics={name: dict(translation_vector_rmse_m=math.sqrt(v[0] / max(v[2], 1)),
            yaw_rmse_deg=math.sqrt(v[1] / max(v[2], 1)), count=v[2]) for name, v in errors.items()},
        selected_candidate_sources=selected,
        tracking_accuracy_claim=False,
        limitation='Recorded RGB belongs to the recorded pose; actual new viewpoints require a live renderer.')
    with output_lock(args.output) as output:
        atomic_json(output / 'evaluation.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'train', 'plan', 'evaluate'), nargs='?', default='train', help='Operation (default: train)')
    parser.add_argument('--data-root', default=str(DATA))
    parser.add_argument('--splits', default=str(SPLITS))
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--config')
    parser.add_argument('--tiny', action='store_true', help='Explicit native CPU test model; never a Wan fallback')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--train-episodes', nargs='+')
    parser.add_argument('--validation-episodes', nargs='+')
    parser.add_argument('--max-windows-per-episode', type=int)
    parser.add_argument('--epochs', type=int, default=5, help='Total training epochs (default: 5)')
    parser.add_argument('--batch-size', type=int, default=16, help='Global batch size, including DDP')
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=20261211)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint')
    parser.add_argument('--split', choices=('train', 'validation'), default='validation')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--policy', choices=('wam', 'feedback'), default='wam')
    parser.add_argument('--candidates', type=int, default=4)
    parser.add_argument('--sampling-steps', type=int, default=10)
    parser.add_argument('--include-feedback', action='store_true', help='Add explicitly attributed feedback candidates')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--ddp-workers', type=int, help='CPU test workers, or one per visible CUDA device')
    parser.add_argument('--gpus', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        # The shell launches from code/ for Python imports. User-facing paths
        # are always interpreted relative to the project root.
        for key in ('data_root', 'splits', 'output', 'config', 'checkpoint'):
            value = getattr(args, key)
            if value is not None:
                path = Path(value).expanduser()
                setattr(args, key, str(path if path.is_absolute() else PROJECT / path))
        if min(args.epochs, args.batch_size, args.sampling_steps, args.candidates, args.cpu_threads) < 1:
            raise ValueError('Epochs, batch size, sampling steps, candidates and CPU threads must be positive')
        if args.ddp_workers is not None and args.ddp_workers < 1:
            raise ValueError('DDP workers must be positive')
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError('Learning rate must be positive and finite')
        if args.tiny and args.config:
            raise ValueError('Choose either --tiny or --config')
        torch.set_num_threads(args.cpu_threads)
        if args.command == 'train':
            from distributed_training import launch
            with output_lock(args.output):
                if not launch('WAM.scripts.workflow', 'train_worker', args=(args,),
                              device=args.device, workers=args.ddp_workers):
                    train_worker(args)
        elif args.command == 'evaluate':
            evaluate(args)
        else:
            inspect(args)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as error:
        print('[WAM] ' + str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
