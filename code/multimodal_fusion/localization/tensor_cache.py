"""Episode-sharded frozen training tensors, with labels kept outside model inputs.

Construction calls the original validated dataset exactly once per frame. Each
shard packs like-named tensors into contiguous CPU storage; training only creates
views of these mmap-backed storages and never opens the original NPZ/JSON files.
"""
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import re
import tempfile

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from ..scripts.common import atomic_json, clean, digest, sha_file

SCHEMA = 'fusion_frozen_tensor_cache_v1'
_WORKER_DATASET = None


def _binding(dataset):
    binding = {k:v for k,v in dataset.binding.items() if k != 'sources'}
    return dict(schema=SCHEMA, dataset=binding,
                cache_implementation_sha256=sha_file(__file__),
                data_implementation_sha256=sha_file(Path(__file__).with_name('data.py')),
                GT_in_model_inputs=False)


def _groups(dataset):
    result = OrderedDict()
    for index, sample in enumerate(dataset.samples):
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise ValueError('Tensor cache requires episode/frame sample identities')
        episode, frame = str(sample[0]), int(sample[1])
        if re.fullmatch(r'episode_\d{6}', episode) is None or frame < 0:
            raise ValueError('Invalid tensor-cache episode/frame identity')
        result.setdefault(episode, []).append((index, frame))
    for episode, entries in result.items():
        frames = [frame for _,frame in entries]
        if len(set(frames)) != len(frames):
            raise ValueError('Duplicate tensor-cache frame: '+episode)
    return result


def _valid_shard(root, episode, entries, binding):
    path, receipt = root/(episode+'.pt'), root/(episode+'.json')
    try:
        saved = json.loads(receipt.read_text())
        valid = (saved.get('status') == 'complete' and saved.get('schema') == SCHEMA
                 and saved.get('binding_sha256') == digest(binding)
                 and saved.get('episode_id') == episode
                 and saved.get('indices') == [i for i,_ in entries]
                 and saved.get('frame_ids') == [fid for _,fid in entries]
                 and saved.get('sha256') == sha_file(path))
        return saved if valid else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _pack(samples):
    groups = {}
    for part in ('inputs', 'labels'):
        keys = list(samples[0][part])
        if any(set(sample[part]) != set(keys) for sample in samples):
            raise ValueError('Tensor-cache frame tensor keys differ')
        if part == 'inputs' and any(key.startswith('gt_') or key in ('target_depth', 'matched') for key in keys):
            raise ValueError('GT supervision must remain outside tensor-cache inputs')
        fields = {}
        for key in keys:
            arrays = [sample[part][key] for sample in samples]
            if any(not torch.is_tensor(value) or value.device.type != 'cpu' for value in arrays):
                raise ValueError('Tensor cache only accepts CPU tensors')
            dtype = arrays[0].dtype
            if dtype not in (torch.float32, torch.bool) or any(value.dtype != dtype for value in arrays):
                raise ValueError('Unexpected or mixed tensor-cache dtype: '+key)
            offsets, shapes = [0], []
            for value in arrays:
                offsets.append(offsets[-1]+value.numel())
                shapes.append(list(value.shape))
            fields[key] = dict(data=torch.cat([value.detach().reshape(-1) for value in arrays]),
                               offsets=offsets, shapes=shapes)
        groups[part] = fields
    return groups


def _write_shard(task):
    root, episode, entries, binding = task
    dataset = _WORKER_DATASET
    if dataset is None:
        raise RuntimeError('Tensor-cache worker has no source dataset')
    # The original loader keeps only two episodes. Episode tasks ensure high
    # locality without changing any of its geometry, masks, checks or matching.
    samples = []
    for index, fid in entries:
        sample = dataset[index]
        if set(sample) != {'inputs', 'labels', 'metadata'}:
            raise ValueError('Unexpected tensor-cache sample contract')
        if (sample['metadata']['episode_id'], int(sample['metadata']['frame_idx'])) != (episode, fid):
            raise ValueError('Tensor-cache source identity changed')
        samples.append(sample)
    packed = _pack(samples)
    value = dict(schema=SCHEMA, binding_sha256=digest(binding), episode_id=episode,
                 indices=[i for i,_ in entries], frame_ids=[fid for _,fid in entries],
                 groups=packed, metadata=clean([sample['metadata'] for sample in samples]))
    root = Path(root)
    fd, temporary = tempfile.mkstemp(prefix='.'+episode+'_', suffix='.pt.tmp', dir=root)
    os.close(fd)
    temporary = Path(temporary)
    path = root/(episode+'.pt')
    try:
        torch.save(value, temporary)
        signature = sha_file(temporary)
        temporary.replace(path)
        receipt = dict(schema=SCHEMA, status='complete', binding_sha256=digest(binding),
                       episode_id=episode, indices=value['indices'], frame_ids=value['frame_ids'],
                       sha256=signature, file_bytes=path.stat().st_size,
                       tensor_bytes=sum(field['data'].numel()*field['data'].element_size()
                                        for fields in packed.values() for field in fields.values()))
        atomic_json(root/(episode+'.json'), receipt)
        return episode, receipt
    finally:
        temporary.unlink(missing_ok=True)


def _worker_init():
    torch.set_num_threads(1)


class CachedFusionDataset(Dataset):
    """Read-only mmap storages; per-frame dictionaries contain tensor views.

    A caller must not modify returned tensors in place. The existing collator
    copies them into its padded batch, so model forward cannot mutate the cache.
    """
    tensor_cache = True

    def __init__(self, source, root, groups, binding, receipts, stats):
        self.binding = source.binding
        self.samples = source.samples
        self.split = source.split
        self.window = getattr(source, 'window', 'rectangular')
        self.cache_root = Path(root)
        self.cache_stats = stats
        self._shards = {}
        self._locations = [None]*len(source)
        binding_sha = digest(binding)
        for episode, entries in tqdm(groups.items(), desc=f'{self.split.upper()} cached tensors', unit='episode', dynamic_ncols=True):
            path = self.cache_root/(episode+'.pt')
            # SHA was checked under the cache lock immediately before this load.
            value = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
            if (value.get('schema') != SCHEMA or value.get('binding_sha256') != binding_sha
                    or value.get('episode_id') != episode or value.get('indices') != [i for i,_ in entries]
                    or value.get('frame_ids') != [fid for _,fid in entries]
                    or len(value.get('metadata', [])) != len(entries)
                    or set(value.get('groups', {})) != {'inputs','labels'}):
                raise ValueError('Invalid tensor-cache shard: '+str(path))
            for part, fields in value['groups'].items():
                if part == 'inputs' and any(key.startswith('gt_') or key in ('target_depth','matched') for key in fields):
                    raise ValueError('GT supervision entered cached inputs')
                for field in fields.values():
                    offsets, shapes, data = field['offsets'], field['shapes'], field['data']
                    if (len(offsets) != len(entries)+1 or len(shapes) != len(entries) or offsets[0] != 0
                            or offsets[-1] != data.numel() or data.ndim != 1 or data.device.type != 'cpu'
                            or data.dtype not in (torch.float32, torch.bool)):
                        raise ValueError('Invalid tensor-cache offsets/shapes')
                    for j, shape in enumerate(shapes):
                        size = 1
                        for dim in shape:
                            if type(dim) is not int or dim < 0:
                                raise ValueError('Invalid tensor-cache shape')
                            size *= dim
                        if offsets[j+1]-offsets[j] != size:
                            raise ValueError('Tensor-cache shape/offset mismatch')
            for local, (index, fid) in enumerate(entries):
                metadata = value['metadata'][local]
                if (metadata['episode_id'], int(metadata['frame_idx'])) != (episode, fid):
                    raise ValueError('Cached tensor metadata identity differs')
                self._locations[index] = (episode, local)
            self._shards[episode] = value

    def __len__(self):
        return len(self._locations)

    def __getitem__(self, index):
        episode, local = self._locations[index]
        value = self._shards[episode]
        result = {'metadata':value['metadata'][local]}
        for part in ('inputs', 'labels'):
            result[part] = {key:field['data'][field['offsets'][local]:field['offsets'][local+1]].view(field['shapes'][local])
                            for key,field in value['groups'][part].items()}
        return result


def prepare_tensor_cache(dataset, cache_root, workers=8, check_only=False):
    """Build/reuse CPU shards and mmap them once before training begins.

    The source dataset must already have validated its frozen input binding.
    Missing/damaged shards are rebuilt independently; a changed source binding
    invalidates old shards. check_only never writes and raises when incomplete.
    Parallel construction uses fork only before CUDA has been initialized.
    """
    global _WORKER_DATASET
    if type(workers) is not int or workers < 0:
        raise ValueError('Tensor-cache workers must be a nonnegative integer')
    split = getattr(dataset, 'split', None)
    if split not in ('train', 'validation'):
        raise ValueError('Tensor cache requires TRAIN or validation split')
    root = Path(cache_root).resolve()/split
    for key in ('query_root','shared_root','visual_root','data_root'):
        source = getattr(dataset, key, None)
        if source is not None:
            source = Path(source).resolve()
            if root.is_relative_to(source) or source.is_relative_to(root):
                raise ValueError('Tensor cache must be separate from frozen source directories')
    groups, binding = _groups(dataset), _binding(dataset)
    if not groups:
        raise ValueError('Cannot cache an empty split')
    if not check_only:
        root.mkdir(parents=True, exist_ok=True)
    lock_path = root/'.tensor_cache.lock'
    lock = lock_path.open('rb' if check_only else 'a+b') if not check_only or lock_path.is_file() else None
    try:
        if lock is not None:
            fcntl.flock(lock, (fcntl.LOCK_SH if check_only else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        receipts, todo = {}, []
        for episode, entries in tqdm(groups.items(), desc=f'{split.upper()} tensor cache', unit='episode', dynamic_ncols=True):
            receipt = _valid_shard(root, episode, entries, binding)
            if receipt is None:
                todo.append((str(root), episode, entries, binding))
            else:
                receipts[episode] = receipt
        if check_only and todo:
            raise ValueError(f'{split}: {len(todo)} missing or stale tensor-cache episode(s)')
        stats = dict(frames=len(dataset), episodes=len(groups), written=len(todo), reused=len(receipts),
                     mode='mmap', source_binding_sha256=digest(binding))
        if todo:
            atomic_json(root/'manifest.json', dict(schema=SCHEMA, status='running', binding=binding, statistics=stats))
            _WORKER_DATASET = dataset
            try:
                parallel = workers > 1 and len(todo) > 1 and 'fork' in multiprocessing.get_all_start_methods() and not torch.cuda.is_initialized()
                if workers > 1 and not parallel:
                    print('[tensor cache] Using serial construction (no safe pre-CUDA fork available).', flush=True)
                if parallel:
                    with ProcessPoolExecutor(max_workers=min(workers,len(todo)), mp_context=multiprocessing.get_context('fork'),
                                             initializer=_worker_init) as pool:
                        futures = [pool.submit(_write_shard, task) for task in todo]
                        for future in tqdm(as_completed(futures), total=len(futures), desc=f'{split.upper()} pack tensors', unit='episode', dynamic_ncols=True):
                            episode, receipt = future.result()
                            receipts[episode] = receipt
                else:
                    for task in tqdm(todo, desc=f'{split.upper()} pack tensors', unit='episode', dynamic_ncols=True):
                        episode, receipt = _write_shard(task)
                        receipts[episode] = receipt
            except BaseException as error:
                atomic_json(root/'manifest.json', dict(schema=SCHEMA,status='incomplete',binding=binding,
                            statistics=stats,error=type(error).__name__+': '+str(error)))
                raise
            finally:
                _WORKER_DATASET = None
        stats['tensor_bytes'] = sum(r['tensor_bytes'] for r in receipts.values())
        stats['file_bytes'] = sum(r['file_bytes'] for r in receipts.values())
        cached = CachedFusionDataset(dataset, root, groups, binding, receipts, stats)
        if not check_only:
            atomic_json(root/'manifest.json', dict(schema=SCHEMA,status='complete',binding=binding,statistics=stats,
                        artifacts_sha256={episode+'.pt':receipts[episode]['sha256'] for episode in groups}))
        print(f'[tensor cache] {split}: {len(dataset)} frames; new={stats["written"]}, reused={stats["reused"]}; '
              f'{stats["tensor_bytes"]/2**30:.2f} GiB packed tensors.', flush=True)
        return cached
    except BlockingIOError:
        raise ValueError('Tensor cache is being prepared by another process: '+str(root)) from None
    finally:
        if lock is not None:
            lock.close()
