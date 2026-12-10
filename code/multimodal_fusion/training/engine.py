"""Persistent per-GPU DDP workers; one parent-owned progress bar and output lock."""
from datetime import timedelta
import math
from pathlib import Path
import queue
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from ..localization import run as legacy
from ..localization.model import LocalizationNetwork
from ..scripts.common import atomic_json,sha_file
from .batches import describe_dataset,open_dataset,epoch_order,rank_indices,local_batch
from .compat import complete,load_checkpoint,execution_sha
from .objective import sums,weighted_loss,metric_sums


class TrainNetwork(torch.nn.Module):
    def __init__(self,network):
        super().__init__();self.network=network

    def forward(self,inputs):
        output=self.network(inputs)
        # Empty-member batches must still enter the DDP gradient collectives.
        if inputs['mu'].shape[1]==0:
            anchor=sum(p.reshape(-1)[0]*0 for p in self.network.parameters())
        else:anchor=output['depth_mean_m'].sum()*0
        output['_gradient_anchor']=anchor
        return output


def reduce(value,world):
    if world>1:dist.all_reduce(value)
    return value


def metrics(totals,elapsed,batch_size):
    values=totals.cpu().tolist();count=values[5]
    if count<=0:raise ValueError('No matched targets in selected split')
    return dict(zip(('loss','huber','nll','position_huber'),[v/count for v in values[:4]]),
                position_rmse_m=math.sqrt(values[4]/count),count=int(count),
                frame_count=int(values[6]),elapsed_s=elapsed,
                frames_per_second=values[6]/max(elapsed,1e-9),batch_size=batch_size)


def epoch_pass(model,dataset,config,device,rank,world,epoch,optimizer=None,emit=None):
    training=optimizer is not None;model.train(training)
    size=legacy.batch_size_at_epoch(config,epoch) if training else config['batch_size']
    order=epoch_order(len(dataset),config['seed']+epoch-1,training)
    total=torch.zeros(7,dtype=torch.float64,device=device)
    start=time.monotonic();reported=0;steps=math.ceil(len(order)/size)
    for step,start_index in enumerate(range(0,len(order),size),1):
        global_indices=order[start_index:start_index+size]
        indices=rank_indices(global_indices,rank,world)
        batch=local_batch(dataset,indices)
        inputs=legacy.to_device(batch['inputs'],device);labels=legacy.to_device(batch['labels'],device)
        with torch.enable_grad() if training else torch.inference_mode():
            output=model(inputs)
            parts=sums(output,labels,config)
            counts=reduce(torch.stack((parts[3],parts[4])).detach(),world)
            loss=weighted_loss(parts,counts,config,world)
            if not torch.isfinite(loss):raise ValueError('Nonfinite localization loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss+output['_gradient_anchor']).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
                if int(counts[0]):optimizer.step()
        total+=metric_sums(parts,counts,config,len(indices))
        processed=min(start_index+size,len(order))
        if step%config.get('log_every_batches',20)==0 or step==steps:
            combined=reduce(total.clone(),world)
            if rank==0 and emit is not None:
                values=combined.cpu().tolist();den=max(values[5],1)
                emit(dict(event='progress',frames=processed-reported,split='train' if training else 'validation',
                          epoch=epoch,loss=values[0]/den,huber=values[1]/den,nll=values[2]/den,
                          frame_s=processed/max(time.monotonic()-start,1e-9)))
            reported=processed
    combined=reduce(total,world)
    return metrics(combined,time.monotonic()-start,size)


def worker(rank,world,spec,events):
    torch.set_num_threads(1)
    use_cuda=spec['device']=='cuda'
    device=torch.device('cuda',rank) if use_cuda else torch.device('cpu')
    if use_cuda:torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group('nccl' if use_cuda else 'gloo',init_method=spec['rendezvous'],
                                rank=rank,world_size=world,timeout=timedelta(minutes=3))
    emit=(lambda row:events.put(row)) if rank==0 else None
    try:
        config=spec['config'];variant=spec['variant'];directory=Path(spec['directory'])
        binding=spec['binding'];first=0;history=[];best=float('inf')
        legacy.seed_everything(config['seed'])
        network=LocalizationNetwork(variant,config).to(device)
        optimizer=torch.optim.AdamW(network.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        last=directory/'last.pt'
        if last.exists():
            record=load_checkpoint(last,binding)
            network.load_state_dict(record['model']);optimizer.load_state_dict(record['optimizer'])
            first=record['epoch'];history=record['history'];best=record['best_validation_rmse_m']
            state=record.get('rank_rng_states',[])
            saved=state[rank] if rank<len(state) else record['rng']
            # Preserve all CPU RNGs; each worker uses its own CUDA device only.
            import random
            import numpy as np
            random.setstate(saved['python']);np.random.set_state(saved['numpy']);torch.set_rng_state(saved['torch'])
            if use_cuda and saved.get('cuda'):
                torch.cuda.set_rng_state(saved['cuda'][rank if rank<len(saved['cuda']) else 0],device)
        train=open_dataset(spec['train']);validation=open_dataset(spec['validation'])
        wrapped=TrainNetwork(network)
        model=(DistributedDataParallel(wrapped,device_ids=[rank] if use_cuda else None,
                                       broadcast_buffers=False,gradient_as_bucket_view=True)
               if world>1 else wrapped)
        if emit:emit(dict(event='message',text=f'[training] {variant}: {world} worker(s), resume {first}/{config["epochs"]}; global batch plan retained.'))
        started=time.monotonic()
        for epoch in range(first+1,config['epochs']+1):
            tr=epoch_pass(model,train,config,device,rank,world,epoch,optimizer,emit)
            # Validation needs no DDP wrapper or gradient synchronization.
            va=epoch_pass(wrapped,validation,config,device,rank,world,epoch,None,emit)
            history.append(dict(epoch=epoch,batch_size=tr['batch_size'],train=tr,validation=va))
            improved=va['position_rmse_m']<best
            if improved:best=va['position_rmse_m']
            import random
            import numpy as np
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                     cuda=[torch.cuda.get_rng_state(device)] if use_cuda else None)
            states=[None]*world if rank==0 else None
            if world>1:dist.gather_object(rng,states,dst=0)
            else:states=[rng]
            if rank==0:
                if execution_sha()!=config['execution_sha256']:raise ValueError('Training execution source changed during run')
                record=dict(schema=legacy.SCHEMA,binding=binding,epoch=epoch,model=network.state_dict(),
                            optimizer=optimizer.state_dict(),rng=rng,rank_rng_states=states,history=history,
                            best_validation_rmse_m=best,trainable_parameters=sum(p.numel() for p in network.parameters()),
                            config=config,execution=dict(engine='ddp',world_size=world,FP32=True))
                if improved:legacy.atomic_torch(directory/'best.pt',record)
                legacy.atomic_torch(last,record);atomic_json(directory/'history.json',history)
                seconds=(time.monotonic()-started)/(epoch-first)*(config['epochs']-epoch)
                eta=f'{int(seconds)//3600}:{int(seconds)%3600//60:02d}:{int(seconds)%60:02d}'
                emit(dict(event='message',text=f'{variant} epoch {epoch}/{config["epochs"]} '
                    f'loss={tr["loss"]:.4f}, huber={tr["huber"]:.4f}, nll={tr["nll"]:.4f}, '
                    f'val_loss={va["loss"]:.4f}, val_3D_RMSE={va["position_rmse_m"]:.4f}m, '
                    f'batch={tr["batch_size"]}, train={tr["frames_per_second"]:.1f}frame/s, ETA={eta}'))
            if world>1:dist.barrier()
        if rank==0:
            legacy.plot_history(directory,history)
            files=['best.pt','last.pt','history.json','loss.png']
            atomic_json(directory/'complete.json',dict(status='complete',binding=binding,epochs=config['epochs'],
                        trainable_parameters=sum(p.numel() for p in network.parameters()),
                        artifacts_sha256={name:sha_file(directory/name) for name in files}))
        if world>1:dist.barrier()
    finally:
        if world>1 and dist.is_initialized():dist.destroy_process_group()


def train_variant(variant,train,validation,output,config,binding,device,progress=None,world_override=None):
    directory=Path(output)/variant;expected={**binding,'variant':variant}
    def message(text):
        if progress is None:print(text,flush=True)
        else:progress.write(text)
    if complete(directory,expected):message(f'[training] {variant}: completed checkpoint verified; reuse.')
    else:
        directory.mkdir(parents=True,exist_ok=True)
        world=(torch.cuda.device_count() if device.type=='cuda' and config['parallel_mode']=='ddp' else 1)
        if world_override is not None:world=world_override
        spec=dict(variant=variant,directory=str(directory),config=config,binding=expected,device=device.type,
                  train=describe_dataset(train),validation=describe_dataset(validation))
        def consume(row):
            if row['event']=='message':message(row['text'])
            elif progress is not None:
                progress.update(row['frames'])
                progress.set_postfix(stage=f'{variant} {row["split"]} {row["epoch"]}/{config["epochs"]}',
                    loss=f'{row["loss"]:.4f}',huber=f'{row["huber"]:.4f}',nll=f'{row["nll"]:.4f}',
                    frame_s=f'{row["frame_s"]:.1f}')
        if world==1:
            class Sink:
                def put(self,row):consume(row)
            worker(0,1,spec,Sink())
        else:
            context=mp.get_context('spawn');events=context.Queue(maxsize=128)
            with tempfile.TemporaryDirectory(prefix='fusion_ddp_') as tmp:
                spec['rendezvous']=Path(tmp,'rendezvous').as_uri()
                children=mp.spawn(worker,args=(world,spec,events),nprocs=world,join=False)
                try:
                    finished=False
                    while not finished:
                        try:consume(events.get(timeout=.2))
                        except queue.Empty:pass
                        finished=children.join(timeout=0)
                    while True:
                        try:consume(events.get(timeout=.1))
                        except queue.Empty:break
                finally:
                    for process in children.processes:
                        if process.is_alive():process.terminate()
                    for process in children.processes:process.join(timeout=5)
                    events.close()
    record=load_checkpoint(directory/'best.pt',expected)
    model=LocalizationNetwork(variant,config);model.load_state_dict(record['model'])
    return model.to(device),expected
