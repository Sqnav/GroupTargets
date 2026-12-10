"""DDP entry reusing frozen data/model/evaluation contracts from localization.

Kept outside localization/ so an already running legacy trainer's scientific
source digest is not changed by deployment of this execution implementation.
"""
import argparse
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
import torch
from tqdm import tqdm

from ..localization.run import (SCHEMA,PROJECT,MODULE,implementation_sha,accepted_protocol,
    evaluate_models,export_train_predictions,write_report,validate_sigma_binding)
from ..localization.data import FusionDataset
from ..localization.tensor_cache import prepare_tensor_cache
from ..scripts.common import atomic_json,sha_file,clean
from .compat import resume_config,load_checkpoint,complete,execution_sha
from .engine import train_variant


def load_config(args):
    config=json.loads(Path(args.localization_config).read_text())
    for key in ('epochs','batch_size','learning_rate','loader_workers','tensor_cache_workers','parallel_mode','log_every_batches'):
        value=getattr(args,key,None)
        if value is not None:config[key]=value
    for key in ('epochs','batch_size','hidden_dim','bootstrap_replicates','tensor_cache_workers','log_every_batches'):
        if type(config[key]) is not int or config[key]<1:raise ValueError('Expected positive integer '+key)
    for key in ('learning_rate','gradient_clip_norm','sigma_floor_m','max_residual_m'):
        if not np.isfinite(config[key]) or config[key]<=0:raise ValueError('Expected positive '+key)
    if config['parallel_mode'] not in ('ddp','single'):raise ValueError('Expected ddp or single parallel mode')
    if type(config.get('tensor_cache')) is not bool:raise ValueError('tensor_cache must be boolean')
    if type(config.get('loader_workers')) is not int or config['loader_workers']<0:raise ValueError('Invalid loader_workers')
    config['execution_sha256']=execution_sha()
    return config


def training_progress_counts(output,binding,datasets,config):
    frames=len(datasets['train'])+len(datasets['validation']);completed=0
    for variant in ('B1','B2'):
        path=Path(output)/variant/'last.pt'
        if path.exists():
            record=load_checkpoint(path,{**binding,'variant':variant})
            epoch=int(record['epoch'])
            if not 0<=epoch<=config['epochs']:raise ValueError('Invalid saved epoch')
            completed+=epoch*frames
    return 2*config['epochs']*frames,completed


def run(args):
    output=Path(args.localization_output).resolve()
    for source in (args.output,args.shared_output,args.visual_root,args.data_root):
        if output.is_relative_to(Path(source).resolve()) or Path(source).resolve().is_relative_to(output):
            raise ValueError('Localization output must be separate from its sources')
    if args.check_only:
        if not (output/'complete.json').is_file():
            print('[localization] Missing completion marker; skip expensive input scan.',flush=True)
            return 1
        return _run_locked(args)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.localization.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Localization output is occupied by another process') from None
        return _run_locked(args)


def _run_locked(args):
    config=load_config(args);output=Path(args.localization_output).resolve()
    config=resume_config(output,config,explicit_batch=args.batch_size is not None)
    for source in (args.output,args.shared_output,args.visual_root,args.data_root):
        if output.is_relative_to(Path(source).resolve()) or Path(source).resolve().is_relative_to(output):
            raise ValueError('Localization output must be separate from its sources')
    protocol=accepted_protocol(args.frozen_input_manifest)
    query_summary=json.loads((Path(args.output)/'summary.json').read_text())
    validate_sigma_binding(query_summary,protocol)
    if query_summary.get('status')!='complete':raise ValueError('D1 query data are incomplete')
    if protocol['binding'].get('visual_profile')!=query_summary.get('visual_profile'):
        raise ValueError('Frozen calibration protocol and D1 refer to different visual models')
    if protocol['binding'].get('split_sha256')!=sha_file(args.splits):
        raise ValueError('Frozen calibration protocol and training split differ')
    shared=json.loads((Path(args.shared_output)/'summary.json').read_text())
    shared_protocol=shared.get('binding',{}).get('input_protocol') or {}
    if shared_protocol.get('sha256')!=protocol['sha256']:
        raise ValueError('Shared evidence uses a different frozen input protocol; regenerate Phase E')
    splits=json.loads(Path(args.splits).read_text())
    if set(splits['splits'])!={'train','validation'} or set(splits['splits']['train'])&set(splits['splits']['validation']):
        raise ValueError('Expected disjoint TRAIN/validation episode split; no TEST is added')
    datasets={}
    for split in ('train','validation'):
        episodes=splits['splits'][split]
        if args.max_episodes_per_split is not None:episodes=episodes[:args.max_episodes_per_split]
        print(f'[training] Checking frozen {split} sources once before tensor-cache reuse/build...',flush=True)
        datasets[split]=FusionDataset(args.output,args.shared_output,args.visual_root,args.data_root,args.splits,
            split=split,window=args.window,episodes=episodes)
        if not len(datasets[split]):raise ValueError('Empty '+split+' localization data')
    binding=dict(schema=SCHEMA,config=config,implementation_sha256=implementation_sha(),
        protocol=protocol,window=args.window,datasets={name:{k:v for k,v in d.binding.items() if k!='sources'} for name,d in datasets.items()},
        split_manifest_sha256=sha_file(args.splits),training_input_scope='frozen current visual predictions; TRAIN is not depth-head OOF',
        models=['B1','B2'],GT_in_forward=False,TEST_added=False)
    marker=output/'complete.json'
    def done():return complete(output,binding)
    if args.check_only:
        valid=done();print('[localization] '+('All outputs verified' if valid else 'Missing or stale outputs'),flush=True);return 0 if valid else 1
    if done():print('[localization] B1/B2 and comparison outputs verified; skip.',flush=True);return 0
    # Reject incompatible state before constructing caches or publishing run_config.
    for variant in ('B1','B2'):
        for name in ('best.pt','last.pt'):
            path=output/variant/name
            if path.exists():load_checkpoint(path,{**binding,'variant':variant})
    if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable; use --device cpu for a small verification')
    # Prepare CPU shards before CUDA initialization, then release original datasets.
    if config['tensor_cache']:
        for split in ('train','validation'):
            datasets[split]=prepare_tensor_cache(datasets[split],output/'training_cache'/'tensors',
                workers=config['tensor_cache_workers'])
    print(f'[training] parallel={config["parallel_mode"]}, global batch={config["batch_size"]}, '
          f'tensor_cache={config["tensor_cache"]}, log_every={config["log_every_batches"]}',flush=True)
    if config.get('batch_size_schedule'):
        print('[training] B1/B2 shared batch schedule: '+json.dumps(config['batch_size_schedule']),flush=True)
    with nullcontext():
        device=torch.device(args.device)
        atomic_json(output/'run_config.json',dict(binding=binding,device=str(device),gpu_count=torch.cuda.device_count() if device.type=='cuda' else 0))
        models={}
        total_frames,completed_frames=training_progress_counts(output,binding,datasets,config)
        with tqdm(total=total_frames,initial=completed_frames,desc='B1+B2 总训练进度',unit='frame',
                  dynamic_ncols=True,mininterval=.5) as progress:
            for variant in ('B1','B2'):
                model,_=train_variant(variant,datasets['train'],datasets['validation'],output,config,binding,device,progress=progress)
                # Keep one small model per variant for paired validation; no front end is loaded.
                models[variant]=model
        metrics=evaluate_models(models,datasets['validation'],output,config,device)
        export_train_predictions(models,datasets['train'],output,config,device)
        write_report(output,metrics,config,binding)
        if implementation_sha()!=binding['implementation_sha256'] or execution_sha()!=config['execution_sha256']:raise ValueError('Localization source changed during training')
        paths=['run_config.json','metrics.json','LOCALIZATION_REPORT_CN.md']
        for variant in ('B1','B2'):
            paths += [f'{variant}/{p}' for p in ('best.pt','last.pt','complete.json','history.json','loss.png','train_predictions.jsonl')]
        for variant in ('B0','B1','B2'):
            paths += [f'{variant}/{p}' for p in ('validation_predictions.jsonl','validation_metrics.json','evaluation_rows.json')]
        atomic_json(marker,dict(status='complete',binding=binding,artifacts_sha256={p:sha_file(output/p) for p in paths}))
    print('[localization] Complete: '+str(output/'LOCALIZATION_REPORT_CN.md'),flush=True)
    print(json.dumps(clean(metrics),ensure_ascii=False)[:2500],flush=True)
    return 0



def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--localization-config',default=str(MODULE/'configs/training.json'))
    p.add_argument('--localization-output',default=str(PROJECT/'results/joint_processing/localization'))
    p.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'))
    p.add_argument('--shared-output',default=str(PROJECT/'results/joint_processing/shared_evidence'))
    p.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--data-root',default=str(PROJECT/'data'))
    p.add_argument('--splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--frozen-input-manifest',default=str(PROJECT/'results/joint_processing/input_protocol/manifest.json'))
    p.add_argument('--window',choices=('rectangular',),default='rectangular',help='Rectangular processing only')
    p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--learning-rate',type=float)
    p.add_argument('--loader-workers',type=int);p.add_argument('--max-episodes-per-split',type=int)
    p.add_argument('--tensor-cache-workers',type=int)
    p.add_argument('--parallel-mode',choices=('single','ddp'))
    p.add_argument('--log-every-batches',type=int)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--gpus',help='Accepted resource-launcher GPU UUIDs; CUDA_VISIBLE_DEVICES controls physical selection')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args(argv)
    if args.max_episodes_per_split is not None and args.max_episodes_per_split<1:p.error('max-episodes-per-split must be positive')
    try:return run(args)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
        print('[localization] Error: '+str(error),file=sys.stderr,flush=True);return 2


if __name__=='__main__':raise SystemExit(main())
