"""Cache frozen features, train only the depth MLP, evaluate held-out episodes."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from tqdm import tqdm

from ..layout import baseline_path, result_path, training_config_identity
from .features import prepare_cache,load_split,atomic_json,atomic_torch,digest
from .partitions import validation_key
from .model import DepthHead,loss_terms,localize
from .progress import compatible_source_sha,global_loss_stats
from uav_vision.scripts.dinov3_detector import sha256

ROOT=Path(__file__).resolve().parents[1]
ELASTIC_GPU_PREVIOUS_SHA='fe28c76175e9fccec553358b7a444c700a89f68700a75324c7443f5e9b13e22a'


def resume_signature(binding,saved,previous):
    """Preserve checkpoint lineage while explicitly recording execution changes."""
    current_source=binding['source']['train.py']
    allowed={current_source,ELASTIC_GPU_PREVIOUS_SHA}
    old=previous.get('signature_binding')
    if old is None:
        # Legacy run metadata records world size separately from its signature.
        for source in allowed:
            candidate=dict(binding,world_size=previous.get('world_size'),
                source=dict(binding['source'],**{'train.py':source}))
            if digest(candidate)==saved['signature']:
                old=candidate;break
    if (old is None or digest(old)!=saved['signature']
            or previous.get('training_signature')!=saved['signature']
            or old.get('features')!=binding['features']
            or saved.get('feature_fingerprint')!=binding['features']
            or old.get('config')!=binding['config']
            or old.get('source',{}).get('model.py')!=binding['source']['model.py']
            or old.get('source',{}).get('train.py') not in allowed
            or previous.get('executed_train_source_sha256',ELASTIC_GPU_PREVIOUS_SHA) not in allowed
            or not isinstance(old.get('world_size'),int) or old['world_size']<1):
        raise ValueError('Training configuration/source/data changed; choose a new --output')
    return saved['signature'],old


def arguments(argv=None):
    parser=argparse.ArgumentParser(description='Frozen DINOv3 detector + trainable ray-depth head')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/depth.json')
    parser.add_argument('--output',type=str)
    parser.add_argument('--epochs',type=int)
    parser.add_argument('--batch-per-gpu',type=int)
    parser.add_argument('--detector-weights',type=str)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--max-episodes-per-split',type=int,help='Small smoke run; use a separate --output')
    parser.add_argument('--extract-only',action='store_true')
    return parser.parse_args(argv)


def configuration(args):
    config=json.loads(args.config.read_text())
    if args.output is None and args.config.resolve()==(ROOT/'configs/depth.json').resolve():
        config['output']=str(baseline_path())
    for key in ('output','epochs','batch_per_gpu','detector_weights','max_episodes_per_split'):
        if getattr(args,key) is not None:config[key]=getattr(args,key)
    config['output']=str(result_path(config['output']))
    config['detector_weights']=str(result_path(config['detector_weights']))
    for key in ('epochs','batch_per_gpu'):
        if config[key]<1:raise ValueError(f'{key} must be positive')
    if config.get('max_episodes_per_split',1)<1:raise ValueError('max episodes must be positive')
    for key in ('learning_rate','huber_delta_m','sigma_floor_m'):
        if not math.isfinite(config[key]) or config[key]<=0:raise ValueError(f'Invalid {key}')
    for key in ('lambda_huber','lambda_nll','weight_decay'):
        if not math.isfinite(config[key]) or config[key]<0:raise ValueError(f'Invalid {key}')
    if config['lambda_huber']+config['lambda_nll']<=0:raise ValueError('At least one loss must be enabled')
    if not 0<config['match_iou']<=1 or not 0<=config['confidence']<=1:raise ValueError('Invalid detection/matching thresholds')
    return config


@torch.inference_mode()
def evaluate(model,data,device,batch,config,prediction_path=None):
    model.eval();mus=[];sigmas=[];positions=[]
    for start in range(0,len(data['roi']),batch):
        end=start+batch
        args=[data[k][start:end].to(device) for k in ('roi','geometry','origins','directions')]
        mu,sigma,position=localize(model,*args)
        mus.append(mu.cpu());sigmas.append(sigma.cpu());positions.append(position.cpu())
    if not mus:raise ValueError('No detections in evaluation split')
    mu,sigma,position=torch.cat(mus),torch.cat(sigmas),torch.cat(positions)
    mask=data['matched']
    if not mask.any():raise ValueError('No matched detections in evaluation split')
    if not torch.isfinite(mu).all() or not torch.isfinite(sigma).all():raise ValueError('Nonfinite predictions')
    error=mu[mask]-data['rho'][mask]
    loss,huber,nll=loss_terms(mu[mask],sigma[mask],data['rho'][mask],config)
    world_error=torch.linalg.vector_norm(position[mask]-data['positions'][mask],dim=1)
    oracle=data['origins'][mask]+data['rho'][mask,None]*data['directions'][mask]
    lateral=torch.linalg.vector_norm(oracle-data['positions'][mask],dim=1)
    metrics=dict(counts=data['counts'],conditional_on='one-to-one IoU-matched predicted boxes only',
        loss=float(loss),huber=float(huber),gaussian_nll=float(nll),depth_mae_m=float(error.abs().mean()),
        depth_rmse_m=float(error.square().mean().sqrt()),position_mae_m=float(world_error.mean()),
        position_rmse_m=float(world_error.square().mean().sqrt()),ray_lateral_floor_m=float(lateral.mean()),
        sigma_mean_m=float(sigma[mask].mean()),coverage_1sigma=float((error.abs()<=sigma[mask]).float().mean()),
        coverage_95=float((error.abs()<=1.96*sigma[mask]).float().mean()),
        sigma_semantics='longitudinal ray-depth uncertainty only, not full 3D uncertainty')
    if prediction_path is not None:
        path=Path(prediction_path);temporary=path.with_name(path.name+'.tmp')
        try:
            with temporary.open('w') as stream:
                for i,row in enumerate(data['records']):
                    value=dict(row,mu_m=float(mu[i]),sigma_m=float(sigma[i]),position_ned=position[i].tolist(),
                        camera_origin_ned=data['origins'][i].tolist(),ray_direction_ned=data['directions'][i].tolist(),
                        matched_gt=bool(mask[i]),rho_gt_m=float(data['rho'][i]) if mask[i] else None,
                        gt_position_ned=data['positions'][i].tolist() if mask[i] else None)
                    stream.write(json.dumps(value,allow_nan=False)+'\n')
            temporary.replace(path)
        finally:temporary.unlink(missing_ok=True)
    return metrics


def run(args):
    config=configuration(args)
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    local_rank=int(os.environ.get('LOCAL_RANK','0'))
    if args.device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; check selected GPUs or use --device cpu for a smoke test')
        torch.cuda.set_device(local_rank);device=torch.device('cuda',local_rank)
    else:device=torch.device('cpu')
    if world>1:dist.init_process_group('nccl' if device.type=='cuda' else 'gloo',timeout=timedelta(hours=6))
    torch.set_num_threads(2)
    random.seed(config['seed']);np.random.seed(config['seed']);torch.manual_seed(config['seed'])
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    try:
        cache,splits,fingerprint=prepare_cache(config,rank,world,device)
        if world>1:dist.barrier()
        if args.extract_only:return
        train=load_split(cache,splits['train'])
        mask=train['matched']
        if not mask.any():raise ValueError('No matched train boxes; cannot supervise depth')
        dataset=TensorDataset(train['roi'][mask],train['geometry'][mask],train['rho'][mask])
        train_counts=train['counts'];del train
        sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,seed=config['seed']) if world>1 else None
        generator=torch.Generator()
        loader=DataLoader(dataset,batch_size=config['batch_per_gpu'],sampler=sampler,
            shuffle=sampler is None,num_workers=0,pin_memory=device.type=='cuda',generator=generator)
        validation=load_split(cache,splits[validation_key(splits)]) if rank==0 else None
        module=DepthHead(config['sigma_floor_m']).to(device)
        optimizer=torch.optim.AdamW(module.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        # Fixed source + data/weights binding prevents accidental incompatible resumes.
        train_config=training_config_identity({k:v for k,v in config.items() if k not in ('epochs','output')})
        binding=dict(features=fingerprint,config=train_config,world_size=world,
            source={name:compatible_source_sha(Path(__file__).with_name(name)) for name in ('model.py','train.py')})
        signature=digest(binding)
        previous={};transitions=[]
        start=0;best=float('inf');last=output/'last.pt'
        if last.exists():
            saved=torch.load(last,map_location='cpu',weights_only=False)
            previous=json.loads((output/'run_config.json').read_text())
            signature,binding=resume_signature(binding,saved,previous)
            transitions=list(previous.get('execution_transitions',[]))
            if (previous['world_size']!=world or
                    previous.get('executed_train_source_sha256')!=sha256(__file__)):
                transitions.append(dict(previous_world_size=previous['world_size'],world_size=world,
                    previous_source_sha256=previous.get('executed_train_source_sha256',ELASTIC_GPU_PREVIOUS_SHA),
                    source_sha256=sha256(__file__),checkpoint_sha256=sha256(last),
                    resume_epoch=saved['epoch']+1,updated_unix=time.time()))
            module.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            start=saved['epoch']+1;best=saved['best_val_mae_m']
        model=DistributedDataParallel(module,device_ids=[local_rank] if device.type=='cuda' else None) if world>1 else module
        if rank==0:
            atomic_json(output/'run_config.json',dict(config=config,world_size=world,feature_fingerprint=fingerprint,
                training_signature=signature,train_counts=train_counts,training_splits=splits,
                signature_binding=binding,executed_train_source_sha256=sha256(__file__),
                execution_transitions=transitions,global_batch_size=world*config['batch_per_gpu'],
                trainable_parameters=sum(p.numel() for p in module.parameters()),
                frozen_modules=['DINOv3','FPN','RPN','detector ROI pool/box head/predictor']))
        total_steps=len(loader)*config['epochs']
        steps=resumed_steps=start*len(loader)
        started=time.monotonic()
        for epoch in range(start,config['epochs']):
            model.train();generator.manual_seed(config['seed']+epoch)
            if sampler is not None:sampler.set_epoch(epoch)
            sums=torch.zeros(4,device=device)
            progress=tqdm(loader,desc=f'Depth epoch {epoch+1}/{config["epochs"]}',disable=rank!=0,unit='batch',dynamic_ncols=True)
            for roi,geometry,target in progress:
                roi,geometry,target=(t.to(device,non_blocking=True) for t in (roi,geometry,target))
                optimizer.zero_grad(set_to_none=True)
                mu,sigma=model(roi,geometry)
                loss,huber,nll=loss_terms(mu,sigma,target,config)
                if not torch.isfinite(loss):raise ValueError('Nonfinite depth loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(module.parameters(),5.)
                optimizer.step()
                values=global_loss_stats(loss,huber,nll,len(target),world)
                sums+=values
                steps+=1
                if rank==0:
                    current=(values[:3]/values[3]).cpu().tolist()
                    eta=(time.monotonic()-started)/max(steps-resumed_steps,1)*(total_steps-steps)
                    progress.set_postfix(loss=f'{current[0]:.4f}',huber=f'{current[1]:.4f}',
                        nll=f'{current[2]:.4f}',step=f'{steps}/{total_steps}',ETA=str(timedelta(seconds=int(eta))))
                    if steps%10==0 or steps%len(loader)==0:
                        atomic_json(output/'training_status.json',dict(status='training',epoch=epoch+1,
                            epochs=config['epochs'],step=steps,total_steps=total_steps,
                            loss=current[0],huber=current[1],gaussian_nll=current[2],
                            eta_seconds=eta,updated_unix=time.time()))
            if rank==0:
                metrics=evaluate(module,validation,device,config['batch_per_gpu'],config)
                improved=metrics['depth_mae_m']<best
                best=min(best,metrics['depth_mae_m'])
                checkpoint=dict(schema='visual_ray_depth_head_v1',model=module.state_dict(),optimizer=optimizer.state_dict(),
                    epoch=epoch,best_val_mae_m=best,signature=signature,config=config,feature_fingerprint=fingerprint,
                    validation=metrics,training_splits=splits,detector_weights_sha256=sha256(config['detector_weights']))
                if improved:atomic_torch(output/'best.pt',checkpoint)
                atomic_torch(last,checkpoint)
                log=dict(epoch=epoch+1,train_loss=float(sums[0]/sums[3]),
                    train_huber=float(sums[1]/sums[3]),train_gaussian_nll=float(sums[2]/sums[3]),validation=metrics)
                with (output/'history.jsonl').open('a') as stream:stream.write(json.dumps(log)+'\n')
                print(f'epoch {epoch+1}: loss={float(sums[0]/sums[3]):.4f}; val_loss={metrics["loss"]:.4f}; val depth MAE={metrics["depth_mae_m"]:.3f}m; 3D MAE={metrics["position_mae_m"]:.3f}m; best={best:.3f}m',flush=True)
            if world>1:dist.barrier()
        if rank==0:
            saved=torch.load(output/'best.pt',map_location='cpu',weights_only=False)
            module.load_state_dict(saved['model'])
            prediction_name='validation_predictions.jsonl' if 'validation' in splits else 'val_predictions.jsonl'
            val_metrics=evaluate(module,validation,device,config['batch_per_gpu'],config,output/prediction_name)
            del validation
            report=dict(best_epoch=saved['epoch']+1,validation=val_metrics,training_splits=splits,
                selection='validation depth MAE',feature_fingerprint=fingerprint)
            if splits.get('test'):
                test=load_split(cache,splits['test'])
                report['test']=evaluate(module,test,device,config['batch_per_gpu'],config,output/'test_predictions.jsonl')
            atomic_json(output/'metrics.json',report)
            from .plotting import plot_history
            plot_history(output)
            atomic_json(output/'training_status.json',dict(status='complete',step=steps,total_steps=total_steps,
                best_epoch=saved['epoch']+1,updated_unix=time.time()))
            print(f'完成：validation depth MAE={val_metrics["depth_mae_m"]:.3f}m, 3D MAE={val_metrics["position_mae_m"]:.3f}m；结果：{output}',flush=True)
        if world>1:dist.barrier()
    finally:
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':run(arguments())
