"""Train exactly B1/B2, compare frozen B0 on held-out validation episodes."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..scripts.common import atomic_json,clean,digest,sha_file
from ..scripts.query_radar import PROJECT,MODULE
from .model import LocalizationNetwork
from .losses import localization_loss
from .data import FusionDataset,collate_frames
from .evaluation import prediction_rows,evaluate_rows,compare_models
from ..protocol.calibration import validate_sigma_binding

SCHEMA='group_aware_shared_evidence_localization_v1'


def implementation_sha():
    return digest({str(p.relative_to(MODULE)):sha_file(p)
        for p in sorted(Path(__file__).parent.glob('*.py'))})


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:torch.save(value,temporary);temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def to_device(batch,device):
    return {key:value.to(device,non_blocking=device.type=='cuda') if torch.is_tensor(value) else value
        for key,value in batch.items()}


def raw_model(model):return model.module if isinstance(model,torch.nn.DataParallel) else model


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda'])


def checkpoint_load(path,binding,device='cpu'):
    record=torch.load(path,map_location=device,weights_only=False)
    if record.get('schema')!=SCHEMA or record.get('binding')!=binding:
        raise ValueError('Checkpoint inputs/config/code changed; choose a separate --localization-output: '+str(path))
    return record


def training_complete(directory,binding):
    try:
        marker=json.loads((Path(directory)/'complete.json').read_text())
        return marker.get('status')=='complete' and marker.get('binding')==binding and all(
            sha_file(Path(directory)/name)==sha for name,sha in marker['artifacts_sha256'].items())
    except (OSError,ValueError,KeyError,TypeError):return False


def make_loader(dataset,config,train=False,seed=0):
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=config['batch_size'],shuffle=train,
        num_workers=config['loader_workers'],collate_fn=collate_frames,generator=generator,
        pin_memory=torch.cuda.is_available(),persistent_workers=False)


def epoch_pass(model,loader,device,config,optimizer=None,description='Validation'):
    training=optimizer is not None;model.train(training)
    totals=dict(loss=0.,huber=0.,nll=0.,position_huber=0.,squared_position=0.,count=0)
    with tqdm(loader,desc=description,unit='batch',dynamic_ncols=True,leave=False) as progress:
        for batch in progress:
            inputs=to_device(batch['inputs'],device);labels=to_device(batch['labels'],device)
            with torch.enable_grad() if training else torch.inference_mode():
                output=model(inputs);loss,terms=localization_loss(output,labels,config)
                count=int(terms['count'])
                if not torch.isfinite(loss):raise ValueError('Nonfinite localization loss')
                if training and count:
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'])
                    if not torch.isfinite(norm):raise ValueError('Nonfinite localization gradient')
                    optimizer.step()
            totals['count']+=count
            for key,value in [('loss',loss),*[(key,terms.get(key,0.)) for key in ('huber','nll','position_huber')]]:
                totals[key]+=float(value)*count
            valid=labels['matched'].bool() & output['localization_valid'].bool()
            valid&=torch.isfinite(labels['gt_position']).all(-1)
            squared=(output['position_3d']-torch.nan_to_num(labels['gt_position'])).square().sum(-1)
            totals['squared_position']+=float(squared[valid].sum())
            progress.set_postfix(loss=f"{totals['loss']/max(totals['count'],1):.4f}",
                huber=f"{totals['huber']/max(totals['count'],1):.4f}",nll=f"{totals['nll']/max(totals['count'],1):.4f}")
    if not totals['count']:raise ValueError('Selected split contains no valid matched localization targets')
    return {**{key:totals[key]/totals['count'] for key in ('loss','huber','nll','position_huber')},
        'position_rmse_m':float(np.sqrt(totals['squared_position']/totals['count'])),'count':totals['count']}


def train_variant(variant,train,validation,output,config,binding,device):
    directory=Path(output)/variant;binding={**binding,'variant':variant}
    if training_complete(directory,binding):
        print(f'[localization] {variant}: completed weights verified; reuse.',flush=True)
        saved=checkpoint_load(directory/'best.pt',binding)
        model=LocalizationNetwork(variant=variant,config=config);model.load_state_dict(saved['model'])
        return model.to(device),binding
    directory.mkdir(parents=True,exist_ok=True);seed_everything(config['seed'])
    model=LocalizationNetwork(variant=variant,config=config).to(device)
    parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if device.type=='cuda' and torch.cuda.device_count()>1:model=torch.nn.DataParallel(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    history=[];first=0;best=float('inf');last=directory/'last.pt'
    if last.exists():
        record=checkpoint_load(last,binding)
        raw_model(model).load_state_dict(record['model']);optimizer.load_state_dict(record['optimizer'])
        first=record['epoch'];best=record['best_validation_rmse_m'];history=record['history'];restore_rng(record['rng'])
        print(f'[localization] {variant}: resume epoch {first}/{config["epochs"]}',flush=True)
    start=time.monotonic()
    for epoch in range(first,config['epochs']):
        train_loader=make_loader(train,config,True,config['seed']+epoch)
        validation_loader=make_loader(validation,config)
        tr=epoch_pass(model,train_loader,device,config,optimizer,f'{variant} train {epoch+1}/{config["epochs"]}')
        va=epoch_pass(model,validation_loader,device,config,None,f'{variant} validation {epoch+1}/{config["epochs"]}')
        row=dict(epoch=epoch+1,train=tr,validation=va);history.append(row)
        improved=va['position_rmse_m']<best
        if improved:best=va['position_rmse_m']
        record=dict(schema=SCHEMA,binding=binding,epoch=epoch+1,model=raw_model(model).state_dict(),
            optimizer=optimizer.state_dict(),rng=rng_state(),history=history,best_validation_rmse_m=best,
            trainable_parameters=parameter_count,config=config)
        if improved:atomic_torch(directory/'best.pt',record)
        atomic_torch(last,record)
        atomic_json(directory/'history.json',history)
        remaining=(time.monotonic()-start)/(epoch+1-first)*(config['epochs']-epoch-1)
        eta=f'{int(remaining)//3600}:{int(remaining)%3600//60:02d}:{int(remaining)%60:02d}'
        print(f'{variant} epoch {epoch+1}/{config["epochs"]} loss={tr["loss"]:.4f}, '
            f'huber={tr["huber"]:.4f}, nll={tr["nll"]:.4f}, val_loss={va["loss"]:.4f}, '
            f'val_3D_RMSE={va["position_rmse_m"]:.4f}m, ETA={eta}',flush=True)
    saved=checkpoint_load(directory/'best.pt',binding)
    raw_model(model).load_state_dict(saved['model'])
    plot_history(directory,history)
    files=['best.pt','last.pt','history.json','loss.png']
    atomic_json(directory/'complete.json',dict(status='complete',binding=binding,epochs=config['epochs'],
        trainable_parameters=parameter_count,artifacts_sha256={name:sha_file(directory/name) for name in files}))
    return raw_model(model),binding


def plot_history(directory,history):
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/f'group_targets_localization_plots_{os.getuid()}'))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(10,4),layout='constrained');FigureCanvasAgg(fig)
    axes=fig.subplots(1,2);epochs=[r['epoch'] for r in history]
    for split in ('train','validation'):
        axes[0].plot(epochs,[r[split]['loss'] for r in history],label=split)
        axes[1].plot(epochs,[r[split]['position_rmse_m'] for r in history],label=split)
    for ax,title in zip(axes,('Localization loss','3D RMSE (m)')):ax.set(xlabel='Epoch',title=title);ax.grid(alpha=.25);ax.legend()
    fig.savefig(Path(directory)/'loss.png',dpi=140)


def baseline(inputs):
    mu=inputs['mu'];sigma=inputs['sigma']
    if mu.ndim==3:mu=mu.squeeze(-1)
    if sigma.ndim==3:sigma=sigma.squeeze(-1)
    position=inputs['ray_origin']+mu.unsqueeze(-1)*inputs['ray_direction']
    return dict(depth_mean_m=mu,depth_std_m=sigma,position_3d=position,
        localization_valid=inputs['member_valid'].bool()&torch.isfinite(position).all(-1),
        candidate_probability=None,depth_residual_m=torch.zeros_like(mu))


def prediction_export(metadata,output,index):
    count=len(metadata.get('track_ids',metadata.get('detection_uids',[])))
    def values(key):
        value=output.get(key)
        return None if value is None else value[index,:count].detach().cpu().numpy()
    return dict(episode_id=metadata['episode_id'],frame_idx=metadata['frame_idx'],
        physical_time_s=metadata.get('physical_time_s'),coordinate_frame='base_local',
        track_ids=metadata.get('track_ids'),detection_uids=metadata.get('detection_uids'),
        track_uids=metadata.get('track_uids'),
        depth_mean_m=values('depth_mean_m'),depth_std_m=values('depth_std_m'),position_3d=values('position_3d'),
        candidate_probability=values('candidate_probability'),depth_residual_m=values('depth_residual_m'),
        localization_valid=values('localization_valid'),uncertainty_status='predicted Gaussian scale; post-fusion calibration not established')


@torch.inference_mode()
def evaluate_models(models,dataset,output,config,device):
    root=Path(output);records={name:[] for name in ('B0','B1','B2')}
    checkpoint={name:sha_file(root/name/'best.pt') for name in models}
    streams={};temporaries={};finals={}
    try:
        for name in records:
            folder=root/name;folder.mkdir(parents=True,exist_ok=True)
            final=folder/'validation_predictions.jsonl';temporary=final.with_name(final.name+f'.{os.getpid()}.tmp')
            streams[name]=temporary.open('w');temporaries[name]=temporary;finals[name]=final
        for model in models.values():model.eval()
        for batch in tqdm(make_loader(dataset,config),desc='B0/B1/B2 validation',unit='batch',dynamic_ncols=True):
            inputs=to_device(batch['inputs'],device)
            for name in records:
                output=baseline(inputs) if name=='B0' else models[name](inputs)
                records[name].extend(prediction_rows(batch,output,name))
                for index,metadata in enumerate(batch['metadata']):
                    row=prediction_export(metadata,output,index)
                    row['model']=name
                    row['checkpoint_sha256']=checkpoint.get(name)
                    streams[name].write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n')
        for name,stream in streams.items():stream.close();temporaries[name].replace(finals[name])
    finally:
        for stream in streams.values():stream.close()
        for temporary in temporaries.values():temporary.unlink(missing_ok=True)
    metrics=compare_models(records,bootstrap_replicates=config['bootstrap_replicates'])
    atomic_json(root/'metrics.json',metrics)
    for name,rows in records.items():
        atomic_json(root/name/'validation_metrics.json',evaluate_rows(rows))
        atomic_json(root/name/'evaluation_rows.json',rows)
    return metrics


@torch.inference_mode()
def export_train_predictions(models,dataset,output,config,device):
    """Export operational TRAIN predictions separately from validation scores."""
    root=Path(output);streams={};paths={};temporary={}
    checkpoint={name:sha_file(root/name/'best.pt') for name in models}
    try:
        for name,model in models.items():
            model.eval();paths[name]=root/name/'train_predictions.jsonl'
            temporary[name]=paths[name].with_name(paths[name].name+f'.{os.getpid()}.tmp')
            streams[name]=temporary[name].open('w')
        for batch in tqdm(make_loader(dataset,config),desc='B1/B2 TRAIN predictions',unit='batch',dynamic_ncols=True):
            inputs=to_device(batch['inputs'],device)
            for name,model in models.items():
                prediction=model(inputs)
                for index,metadata in enumerate(batch['metadata']):
                    row=prediction_export(metadata,prediction,index)
                    row.update(model=name,checkpoint_sha256=checkpoint[name],split='train',
                        evaluation_scope='training-set predictions; not held-out scores')
                    streams[name].write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n')
        for name,stream in streams.items():stream.close();temporary[name].replace(paths[name])
    finally:
        for stream in streams.values():stream.close()
        for path in temporary.values():path.unlink(missing_ok=True)


def write_report(output,metrics,config,binding):
    lines=['# 群体感知共享证据联合定位','',
        'B0 复用原始视觉位置；只训练 B1、B2。两者使用相同基础输入、优化设置、训练轮数及随机种子，区别是跨成员共享证据消息。',
        '所有模型输入来自冻结视觉、群状态与雷达证据。GT 只进入训练标签/离线指标，不进入 forward。检测器和原始深度头不更新。',
        '训练、验证按 episode 划分，沿用前 800 / 后 200 段；没有新增 TEST。当前 TRAIN 冻结预测含视觉训练内样本，不宣称完整视觉链 OOF。',
        'σ 候选尺度由兼容 TRAIN 深度头 OOF 校准；检测器本身不是 OOF。融合输出 σ 尚未进行独立覆盖率校准。',
        '未验收 Doppler 时不使用窄速度先验或径向速度监督；40 维频谱仅作实测形状特征。',
        f'每模型训练 {config["epochs"]} 轮，batch={config["batch_size"]}，seed={config["seed"]}。',
        f'来源与配置 SHA：`{digest(binding)}`。','',
        '指标与群体规模/可见率分组、episode 配对 Bootstrap 见 metrics.json；逐模型 validation_metrics.json 保存独立指标。',
        '三维误差统计以匹配成功且有效的预测为分母；全 GT 成功率将漏检和无效定位计作失败。两个模型的配对比较使用相同帧/成员。',
        'validation_predictions.jsonl 仅保存预测及身份；GT 残差只保存在 evaluation_rows.json。',
        'Phase G 时序世界模型仍是后续工作，本次不会把验证集分数描述成独立盲测结果。','',
        '|模型|3D RMSE(m)|3D MAE(m)|P95(m)|全 GT ≤1m|全 GT ≤3m|',
        '|---|---:|---:|---:|---:|---:|']
    def fmt(value,percent=False):return '—' if value is None else f'{value*100:.2f}%' if percent else f'{value:.4f}'
    for name in ('B0','B1','B2'):
        m=metrics['models'][name]['overall']
        lines.append('|'+ '|'.join([name,*[fmt(m[key]) for key in ('position_rmse_m','position_mae_m','position_p95_m')],
            fmt(m['success_1m'],True),fmt(m['success_3m'],True)])+'|')
    lines+=['','差值为 B2−基线；误差负值表示改善，成功率正值表示改善。95% 区间按完整 episode 配对重采样。','',
        '|比较|指标|差值|95% 下限|95% 上限|','|---|---|---:|---:|---:|']
    for name,comparison in metrics['paired_comparisons'].items():
        for metric,result in comparison['metrics'].items():
            lines.append('|'+ '|'.join([name,metric,*[fmt(result[key],metric.startswith('success')) for key in ('estimate','lower','upper')]])+'|')
    lines.append('')
    (Path(output)/'LOCALIZATION_REPORT_CN.md').write_text('\n'.join(lines))


def accepted_protocol(path):
    p=Path(path);manifest=json.loads(p.read_text());signature=manifest.pop('content_sha256',None)
    if signature is None or digest(manifest)!=signature:raise ValueError('Frozen input protocol checksum mismatch')
    sigma=manifest['acceptance']['sigma']
    if sigma.get('status')!='calibrated':
        raise ValueError('Phase F requires compatible TRAIN OOF sigma calibration; prepare it and regenerate D1/shared evidence first')
    if sigma.get('validation_used_for_fit') is not False:raise ValueError('Sigma calibration must exclude validation episodes')
    return dict(file=str(p.resolve()),sha256=sha_file(p),content_sha256=signature,acceptance=manifest['acceptance'],binding=manifest.get('binding',{}))


def load_config(args):
    config=json.loads(Path(args.localization_config).read_text())
    for name in ('epochs','batch_size','learning_rate','loader_workers'):
        value=getattr(args,name,None)
        if value is not None:config[name]=value
    for key in ('epochs','batch_size','hidden_dim','bootstrap_replicates'):
        if type(config[key]) is not int or config[key]<1:raise ValueError('Expected positive integer '+key)
    if type(config['loader_workers']) is not int or config['loader_workers']<0:raise ValueError('Invalid loader_workers')
    for key in ('learning_rate','gradient_clip_norm','sigma_floor_m','max_residual_m'):
        if not np.isfinite(config[key]) or config[key]<=0:raise ValueError('Expected positive '+key)
    return config


def run(args):
    config=load_config(args);output=Path(args.localization_output).resolve()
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
        datasets[split]=FusionDataset(args.output,args.shared_output,args.visual_root,args.data_root,args.splits,
            split=split,window=args.window,episodes=episodes)
        if not len(datasets[split]):raise ValueError('Empty '+split+' localization data')
    binding=dict(schema=SCHEMA,config=config,implementation_sha256=implementation_sha(),
        protocol=protocol,window=args.window,datasets={name:{k:v for k,v in d.binding.items() if k!='sources'} for name,d in datasets.items()},
        split_manifest_sha256=sha_file(args.splits),training_input_scope='frozen current visual predictions; TRAIN is not depth-head OOF',
        models=['B1','B2'],GT_in_forward=False,TEST_added=False)
    marker=output/'complete.json'
    def done():
        try:
            m=json.loads(marker.read_text())
            return m.get('binding')==binding and m.get('status')=='complete' and all(sha_file(output/p)==s for p,s in m['artifacts_sha256'].items())
        except (OSError,ValueError,KeyError,TypeError):return False
    if args.check_only:
        valid=done();print('[localization] '+('All outputs verified' if valid else 'Missing or stale outputs'),flush=True);return 0 if valid else 1
    if done():print('[localization] B1/B2 and comparison outputs verified; skip.',flush=True);return 0
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.localization.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Localization output is occupied by another process') from None
        if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable; use --device cpu for a small verification')
        device=torch.device(args.device)
        atomic_json(output/'run_config.json',dict(binding=binding,device=str(device),gpu_count=torch.cuda.device_count() if device.type=='cuda' else 0))
        models={}
        for variant in ('B1','B2'):
            model,_=train_variant(variant,datasets['train'],datasets['validation'],output,config,binding,device)
            # Keep one small model per variant for paired validation; no front end is loaded.
            models[variant]=model
        metrics=evaluate_models(models,datasets['validation'],output,config,device)
        export_train_predictions(models,datasets['train'],output,config,device)
        write_report(output,metrics,config,binding)
        if implementation_sha()!=binding['implementation_sha256']:raise ValueError('Localization source changed during training')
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
    p.add_argument('--localization-config',default=str(MODULE/'configs/localization.json'))
    p.add_argument('--localization-output',default=str(PROJECT/'results/joint_processing/localization'))
    p.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'))
    p.add_argument('--shared-output',default=str(PROJECT/'results/joint_processing/shared_evidence'))
    p.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--data-root',default=str(PROJECT/'data'))
    p.add_argument('--splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--frozen-input-manifest',default=str(PROJECT/'results/joint_processing/input_protocol/manifest.json'))
    p.add_argument('--window',choices=('rectangular','hann'),default='hann',help='One processing view, not duplicated rectangular/Hann samples')
    p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--learning-rate',type=float)
    p.add_argument('--loader-workers',type=int);p.add_argument('--max-episodes-per-split',type=int)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--gpus',help='Accepted resource-launcher GPU UUIDs; CUDA_VISIBLE_DEVICES controls physical selection')
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args(argv)
    if args.max_episodes_per_split is not None and args.max_episodes_per_split<1:p.error('max-episodes-per-split must be positive')
    try:return run(args)
    except (OSError,ValueError,KeyError,TypeError) as error:
        print('[localization] Error: '+str(error),file=sys.stderr,flush=True);return 2


if __name__=='__main__':raise SystemExit(main())
