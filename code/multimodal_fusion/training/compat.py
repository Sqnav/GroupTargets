"""Read old checkpoints without rewriting weights or weakening input checks."""
import copy
import json
from pathlib import Path

import torch

from ..localization import run as legacy
from ..localization.runtime_compat import scientific_binding
from ..scripts.common import digest,sha_file

LEGACY_CORE='f93532dda030dbcd12629c51d004b26b5e6a5b4c406ac38695f3043a5658e563'
EXECUTION_KEYS={'parallel_mode','loader_workers','tensor_cache_workers','tensor_cache',
                'log_every_batches','execution_sha256'}


def execution_sha():
    return digest({p.name:sha_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def normalized(binding):
    value=scientific_binding(binding)
    # The legacy normalizer removes batch fields. Restore them here: execution
    # acceleration must not silently change the optimization budget on resume.
    value['config']={k:v for k,v in binding['config'].items() if k not in EXECUTION_KEYS}
    value['implementation_sha256']=binding.get('implementation_sha256')
    return value


def compatible(old,new):
    if old==new:return True
    if not isinstance(old,dict) or not isinstance(new,dict):return False
    if old.get('implementation_sha256')!=new.get('implementation_sha256'):return False
    if old.get('implementation_sha256')!=LEGACY_CORE:return False
    old_execution=old.get('config',{}).get('execution_sha256')
    if old_execution is not None and old_execution!=new.get('config',{}).get('execution_sha256'):
        return False
    return normalized(old)==normalized(new)


def load_checkpoint(path,binding):
    record=torch.load(path,map_location='cpu',weights_only=False)
    if (record.get('schema')!=legacy.SCHEMA or record.get('config')!=record.get('binding',{}).get('config')
            or not compatible(record.get('binding'),binding)):
        raise ValueError('Checkpoint scientific inputs/configuration changed: '+str(path))
    return record


def complete(root,binding):
    root=Path(root)
    try:
        marker=json.loads((root/'complete.json').read_text())
        return (marker['status']=='complete' and compatible(marker['binding'],binding)
                and bool(marker['artifacts_sha256'])
                and all(sha_file(root/name)==sha for name,sha in marker['artifacts_sha256'].items()))
    except (OSError,ValueError,KeyError,TypeError):return False


def resume_config(output,config,explicit_batch=False):
    config=copy.deepcopy(config);saved=[]
    for variant in ('B1','B2'):
        path=Path(output)/variant/'last.pt'
        if path.is_file():saved.append(torch.load(path,map_location='cpu',weights_only=False))
    if not saved:return config
    old=saved[0]['config']
    for record in saved:
        if (record['config']['batch_size']!=old['batch_size'] or
                record['config'].get('batch_size_schedule')!=old.get('batch_size_schedule')):
            raise ValueError('B1/B2 saved batch plans differ')
    if explicit_batch and config['batch_size']!=old['batch_size']:
        raise ValueError('Resume retains the B1/B2 batch plan; a different batch needs a new localization output')
    config['batch_size']=old['batch_size']
    if old.get('batch_size_schedule'):config['batch_size_schedule']=old['batch_size_schedule']
    else:config.pop('batch_size_schedule',None)
    return config
