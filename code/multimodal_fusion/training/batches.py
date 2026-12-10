"""Global-batch sharding without duplicate training or validation samples."""
import copy
from pathlib import Path

import torch

from ..localization.data import collate_frames
from ..localization.tensor_cache import CachedFusionDataset


def describe_dataset(dataset):
    # Spawn workers reopen mmap files; never pickle several GiB of tensor storage.
    if isinstance(dataset, CachedFusionDataset):
        return dict(kind='mmap', root=str(dataset.cache_root),
                    locations=dataset._locations,
                    bindings={episode:value['binding_sha256']
                              for episode,value in dataset._shards.items()})
    return dict(kind='object', dataset=dataset)


def open_dataset(description):
    if description['kind']=='object':
        return description['dataset']
    dataset=CachedFusionDataset.__new__(CachedFusionDataset)
    dataset._locations=description['locations'];dataset._shards={}
    for episode,signature in description['bindings'].items():
        value=torch.load(Path(description['root'])/(episode+'.pt'),
                         mmap=True, map_location='cpu', weights_only=True)
        if value['binding_sha256']!=signature or value['episode_id']!=episode:
            raise ValueError('Validated tensor cache changed before worker startup')
        dataset._shards[episode]=value
    return dataset


def epoch_order(length,seed,shuffle):
    if not shuffle:return list(range(length))
    generator=torch.Generator().manual_seed(seed)
    # Match the old DataLoader base-seed draw followed by RandomSampler.
    torch.empty((),dtype=torch.int64).random_(generator=generator)
    return torch.randperm(length,generator=generator).tolist()


def rank_indices(indices,rank,world):
    start=len(indices)*rank//world;end=len(indices)*(rank+1)//world
    return indices[start:end]


def local_batch(dataset,indices):
    if indices:return collate_frames([dataset[i] for i in indices])
    # An empty rank still participates in DDP backward. Its placeholder contributes
    # no label, no member, no metric and no progress; it is not a repeated sample.
    sample=copy.deepcopy(dataset[0])
    sample['inputs']['member_valid'].zero_()
    sample['inputs']['candidate_valid'].zero_()
    sample['labels']['matched'].zero_()
    return collate_frames([sample])
