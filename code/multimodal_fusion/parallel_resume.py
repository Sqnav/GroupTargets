"""Switch execution parallelism without changing the running trainer's source."""
import copy
import fcntl
import json
from pathlib import Path
import shutil
from .scripts.common import atomic_json, digest, sha_file


def prepare(output, mode):
    if mode not in ('single','data_parallel'):
        raise ValueError('Invalid parallel mode')
    root=Path(output);path=root/'run_config.json'
    if not path.exists() or (root/'complete.json').exists():return False
    saved=json.loads(path.read_text());old=saved['binding']
    previous=old['config'].get('parallel_mode')
    # The audited pre-cache checkpoint is handled by runtime_compat as before.
    if previous is None or previous==mode:return False
    with (root/'.localization.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Current training is running; stop it before switching GPU count') from None
        if json.loads(path.read_text())!=saved:raise ValueError('Training configuration changed while switching parallel mode')
        from .localization.run import implementation_sha,atomic_torch
        import torch
        if old['implementation_sha256']!=implementation_sha():
            raise ValueError('Training implementation changed; execution-mode migration refused')
        new=copy.deepcopy(old);new['config']['parallel_mode']=mode
        checkpoints=[];markers=[]
        for variant in ('B1','B2'):
            for name in ('best.pt','last.pt'):
                p=root/variant/name
                if not p.exists():continue
                record=torch.load(p,map_location='cpu',weights_only=False)
                before={**old,'variant':variant};after={**new,'variant':variant}
                if record['binding'] not in (before,after) or record['config']!=record['binding']['config']:
                    raise ValueError('Checkpoint differs beyond execution parallelism: '+str(p))
                if record['binding']==before:
                    record['binding']=after;record['config']=after['config']
                    record.setdefault('parallel_mode_transitions',[]).append(dict(previous=previous,current=mode,completed_epoch=record['epoch']))
                    checkpoints.append((p,record))
            p=root/variant/'complete.json'
            if p.exists():markers.append((p,{**old,'variant':variant},{**new,'variant':variant}))
        if (root/'complete.json').exists():markers.append((root/'complete.json',old,new))
        marker_values=[]
        for p,before,after in markers:
            value=json.loads(p.read_text())
            if value['binding'] not in (before,after):raise ValueError('Completion binding differs: '+str(p))
            for name,sha in value['artifacts_sha256'].items():
                if sha_file(p.parent/name)!=sha:raise ValueError('Completed artifact changed: '+str(p.parent/name))
            marker_values.append((p,value,after))
        backup=root/'training_cache'/'parallel_mode'/digest(old)[:16]
        for p in [path,*[p for p,_ in checkpoints],*[p for p,_,_ in marker_values]]:
            destination=backup/p.relative_to(root)
            if not destination.exists():
                destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,destination)
        for p,record in checkpoints:atomic_torch(p,record)
        # Child receipts are updated before the root receipt hashes them.
        saved['binding']=new
        saved.setdefault('parallel_mode_transitions',[]).append(dict(previous=previous,current=mode))
        atomic_json(path,saved)
        for p,value,after in marker_values:
            value['binding']=after
            value['artifacts_sha256']={name:sha_file(p.parent/name) for name in value['artifacts_sha256']}
            atomic_json(p,value)
        print(f'[training] Execution mode {previous} -> {mode}; saved weights, optimizer and epochs retained.',flush=True)
        return True
