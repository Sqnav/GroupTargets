"""Project-wide DDP execution for trainers with heterogeneous loss denominators.

Each rank evaluates a disjoint slice of the same global batch. Differentiable
all-gather reconstructs the original batch before the unmodified loss is applied.
This preserves member/group/horizon weighting, including uneven final batches.
Only rank zero publishes checkpoints or terminal progress.
"""
from datetime import timedelta
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distributed_functional
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel


def rank():return dist.get_rank() if dist.is_initialized() else 0
def world_size():return dist.get_world_size() if dist.is_initialized() else 1
def primary():return rank()==0
def barrier():
    if world_size()>1:dist.barrier()


def device_for(device):
    device=torch.device(device)
    if device.type=='cuda' and dist.is_initialized():return torch.device('cuda',int(os.environ['LOCAL_RANK']))
    return device


def _worker(index,count,module,function,args,kwargs,uri,backend):
    os.environ.update(RANK=str(index),LOCAL_RANK=str(index),WORLD_SIZE=str(count))
    torch.set_num_threads(1)
    if backend=='nccl':torch.cuda.set_device(index)
    dist.init_process_group(backend,init_method=uri,rank=index,world_size=count,timeout=timedelta(minutes=10))
    try:
        getattr(importlib.import_module(module),function)(*args,**kwargs)
        barrier()
    finally:dist.destroy_process_group()


def launch(module,function,args=(),kwargs=None,device='cuda',workers=None):
    """Return True in the parent after the workers finish; False inside a worker.

    The caller retains its output lock. Arguments must be spawn-picklable; no CUDA
    tensors or open file handles are sent. Child errors terminate sibling ranks.
    """
    if dist.is_initialized():return False
    kind=torch.device(device).type
    count=workers if workers is not None else (torch.cuda.device_count() if kind=='cuda' else 1)
    if count<=1:return False
    print(f'[DDP] {module}.{function}: {count} workers; one process per device; global batch unchanged.',flush=True)
    with tempfile.TemporaryDirectory(prefix='group_targets_ddp_') as tmp:
        uri=Path(tmp,'rendezvous').as_uri()
        context=mp.spawn(_worker,args=(count,module,function,args,kwargs or {},uri,
                                      'nccl' if kind=='cuda' else 'gloo'),nprocs=count,join=False)
        try:
            while not context.join(timeout=1):pass
        finally:
            for process in context.processes:
                if process.is_alive():process.terminate()
            for process in context.processes:process.join(timeout=5)
    return True


def _first_tensor(value):
    if torch.is_tensor(value):return value
    values=value.values() if isinstance(value,dict) else value
    for item in values:
        result=_first_tensor(item)
        if result is not None:return result
    return None


def _slice(value,indices,batch):
    if torch.is_tensor(value):
        if not value.ndim or value.shape[0]!=batch:raise ValueError('DDP inputs must carry a leading batch dimension')
        return value.index_select(0,indices.to(value.device))
    if isinstance(value,dict):return {key:_slice(item,indices,batch) for key,item in value.items()}
    if isinstance(value,tuple):return tuple(_slice(item,indices,batch) for item in value)
    if isinstance(value,list):return [_slice(item,indices,batch) for item in value]
    raise TypeError('Only tensor observation trees may enter DDP forward')


def _gather_tree(value,batch):
    leaves=[]
    def flatten(node):
        if torch.is_tensor(node):
            leaves.append(node);return ('tensor',len(leaves)-1)
        if isinstance(node,dict):return ('dict',[(k,flatten(v)) for k,v in node.items()])
        if isinstance(node,tuple):return ('tuple',[flatten(v) for v in node])
        if isinstance(node,list):return ('list',[flatten(v) for v in node])
        raise TypeError('DDP output must be a tensor tree')
    structure=flatten(value);groups={};restored=[None]*len(leaves)
    for i,tensor in enumerate(leaves):
        if tensor.ndim==0:raise ValueError('DDP outputs must retain their batch dimension')
        groups.setdefault(tensor.dtype,[]).append(i)
    for indices in groups.values():
        count=leaves[indices[0]].shape[0]
        flat=torch.cat([leaves[i].reshape(count,-1) for i in indices],dim=1).contiguous()
        if torch.is_grad_enabled() and flat.requires_grad:
            gathered=distributed_functional.all_gather(flat)
        else:
            # Collective workers mutate their buffers outside the caller's
            # inference-mode scope; those buffers must be ordinary tensors.
            with torch.inference_mode(False):
                gathered=[torch.empty_like(flat) for _ in range(world_size())]
                dist.all_gather(gathered,flat)
        full=torch.cat(gathered,dim=0)[:batch];start=0
        for i in indices:
            shape=leaves[i].shape[1:];size=math.prod(shape)
            restored[i]=full[:,start:start+size].reshape(batch,*shape);start+=size
    def restore(node):
        kind,items=node
        if kind=='tensor':return restored[items]
        if kind=='dict':return {k:restore(v) for k,v in items}
        if kind=='tuple':return tuple(restore(v) for v in items)
        return [restore(v) for v in items]
    return restore(structure)


class GlobalBatchDDP(torch.nn.Module):
    """Exact global objective with DDP; padding never reaches loss or metrics."""
    def __init__(self,module,device):
        super().__init__()
        self.parallel=DistributedDataParallel(module,device_ids=[device.index] if device.type=='cuda' else None,
            broadcast_buffers=False,find_unused_parameters=True,gradient_as_bucket_view=True)

    def forward(self,*args,**kwargs):
        tensor=_first_tensor(args if args else kwargs);batch=len(tensor)
        if batch<1:raise ValueError('Empty global training batch')
        chunk=math.ceil(batch/world_size());start=rank()*chunk
        indices=torch.arange(start,start+chunk).clamp_max(batch-1)
        local=self.parallel(*_slice(args,indices,batch),**_slice(kwargs,indices,batch))
        return _gather_tree(local,batch)


def wrap(module,device):
    return GlobalBatchDDP(module,device) if world_size()>1 else module


def unwrap(module):
    if isinstance(module,GlobalBatchDDP):return module.parallel.module
    return module.module if isinstance(module,DistributedDataParallel) else module


def gather_rng(device):
    """Save each rank's RNG without creating CUDA contexts on other GPUs."""
    import random
    import numpy as np
    state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
               cuda=[torch.cuda.get_rng_state(device)] if device.type=='cuda' else None)
    if world_size()==1:return [state]
    states=[None]*world_size() if primary() else None
    dist.gather_object(state,states,dst=0)
    return states


def restore_rng(record,device):
    import random
    import numpy as np
    states=record.get('rank_rng_states',[])
    state=states[rank()] if rank()<len(states) else record['rng']
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if device.type=='cuda' and state.get('cuda'):
        # Legacy DataParallel stores one entry per device; new DDP stores one
        # current-device entry inside each rank's record.
        torch.cuda.set_rng_state(state['cuda'][min(rank(),len(state['cuda'])-1)],device)


def source_identity(path,fallback=None):
    """Exact reviewed execution changes may retain the previous science identity.

    The actual new bytes and this helper's SHA are recorded in the compatibility
    manifest. Any later source/helper change falls back to its actual identity.
    """
    path=Path(path).resolve();actual=hashlib.sha256(path.read_bytes()).hexdigest()
    fallback=actual if fallback is None else fallback
    root=Path(__file__).resolve().parent
    try:
        name=str(path.relative_to(root))
        record=json.loads((root/'distributed_training_compat.json').read_text())
        helper=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        row=record['sources'].get(name)
        if (record['helper_sha256']==helper and row and actual==row['current_actual_sha256']):
            return row['previous_identity_sha256']
    except (OSError,ValueError,KeyError,TypeError):pass
    return fallback


def execution_record():
    return dict(backend='ddp' if world_size()>1 else 'single',world_size=world_size(),
                helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                compatibility_manifest_sha256=(hashlib.sha256(Path(__file__).with_name('distributed_training_compat.json').read_bytes()).hexdigest()
                    if Path(__file__).with_name('distributed_training_compat.json').is_file() else None),
                global_objective='unchanged full-batch loss; padding excluded')
