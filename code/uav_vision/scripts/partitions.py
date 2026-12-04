"""Visual training partitions, independent of immutable capture provenance."""
import hashlib
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST=Path(__file__).resolve().parents[1]/'configs/dataset_split.json'


def manifest_path(root,config=None):
    explicit=(config or {}).get('split_manifest')
    if explicit:return Path(explicit).expanduser().resolve()
    if Path(root).resolve()==PROJECT/'data' and DEFAULT_MANIFEST.is_file():return DEFAULT_MANIFEST
    return None


def read_splits(root,protocol,config=None):
    file=manifest_path(root,config)
    if file is None:return dict(protocol['splits'])
    saved=json.loads(file.read_text())
    checksum=hashlib.sha256((Path(root)/'protocol.json').read_bytes()).hexdigest()
    if saved['capture_protocol_sha256']!=checksum:raise ValueError('Visual partition capture protocol changed')
    splits=saved['splits'];names=sorted(protocol['episodes'],key=lambda name:int(name.split('_')[-1]))
    if saved.get('schema')!='sequential_episode_800_200_v1' or len(names)!=1000 or set(splits)!={'train','validation'}:
        raise ValueError('Expected 1000 episodes and train/validation partition')
    if splits['train']!=names[:800] or splits['validation']!=names[800:]:
        raise ValueError('Partition must use first 800 episodes for training and last 200 for validation')
    return {key:list(value) for key,value in splits.items()}


def validation_key(splits):
    return 'validation' if 'validation' in splits else 'val'


def identity(root,config=None):
    root=Path(root);protocol=json.loads((root/'protocol.json').read_text())
    return hashlib.sha256(json.dumps(read_splits(root,protocol,config),sort_keys=True).encode()).hexdigest()
