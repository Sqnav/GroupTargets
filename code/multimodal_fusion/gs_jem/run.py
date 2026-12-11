"""Continuous ray-depth Individual/Full training; frozen B2 is evaluation only."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import distributed_training as distributed

from ..scripts.common import atomic_json, clean, digest, sha_file
from ..scripts.query_radar import PROJECT, MODULE
from ..localization.run import (atomic_torch, baseline, load_config as legacy_config,
    plot_history, seed_everything, to_device, implementation_sha as baseline_implementation_sha)
from ..localization.model import LocalizationNetwork
from ..localization.losses import localization_loss
from ..localization.data import FusionDataset, collate_frames as legacy_collate
from ..localization.evaluation import prediction_rows, evaluate_rows, paired_bootstrap
from ..localization.tensor_cache import prepare_tensor_cache, _binding as tensor_binding
from ..training.batches import describe_dataset, open_dataset
from ..training.compat import load_checkpoint as load_baseline_checkpoint
from .data import GSJEMDataset, collate_frames
from .model import GSJEMNetwork

SCHEMA = 'continuous_group_structure_joint_echo_matching_v1'
VARIANTS = ('Individual', 'Full')
DEFAULT_OUTPUT = PROJECT/'results/joint_processing/localization/GS_JEM_CONTINUOUS'


def implementation_sources():
    paths = list(Path(__file__).parent.glob('*.py'))
    for folder in ('localization', 'observer'):
        paths.extend((MODULE/folder).glob('*.py'))
    paths += [MODULE/'training/batches.py', MODULE/'training/compat.py', MODULE/'protocol/calibration.py',
              MODULE/'scripts/common.py', MODULE/'scripts/v2g.py', MODULE/'scripts/radar.py',
              PROJECT/'code/distributed_training.py']
    paths.extend((PROJECT/'code/uav_vision/src/rvloc/group_joint/group').glob('*.py'))
    return {str(p.relative_to(PROJECT/'code')):sha_file(p) for p in sorted(set(paths))}


def load_checkpoint(path, binding):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('schema') != SCHEMA or saved.get('binding') != binding:
        raise ValueError('Continuous GS-JEM scientific inputs/configuration changed; choose a separate output: '+str(path))
    return saved


def complete(root, binding, marker='complete.json'):
    try:
        row = json.loads((Path(root)/marker).read_text())
        return (row.get('status') == 'complete' and row.get('binding') == binding
                and bool(row.get('artifacts_sha256'))
                and all(sha_file(Path(root)/name) == value for name,value in row['artifacts_sha256'].items()))
    except (OSError, ValueError, KeyError, TypeError):return False


class LossOutputs(nn.Module):
    """Move only the DDP-local slice of the native field onto each GPU."""
    def __init__(self, network):
        super().__init__();self.network=network

    def forward(self, inputs):
        device=next(self.network.parameters()).device
        output=self.network(to_device(inputs,device))
        return {key:output[key] for key in ('depth_mean_m','depth_std_m','position_3d','localization_valid')}


def make_loader(dataset, config, train=False, epoch=0, collate=collate_frames):
    generator=torch.Generator().manual_seed(int(config['seed'])+int(epoch))
    return DataLoader(dataset,batch_size=config['batch_size'],shuffle=train,num_workers=0,
                      collate_fn=collate,generator=generator,pin_memory=False,drop_last=False)


def epoch_pass(model, loader, device, config, optimizer, progress, description):
    """Exact global loss; CPU field batch is split before device transfer."""
    training=optimizer is not None;model.train(training)
    totals=torch.zeros(6,dtype=torch.float64,device=device);frames=0;start=time.monotonic()
    names=('loss','huber','nll','position_huber')
    for step,batch in enumerate(loader,1):
        labels=to_device(batch['labels'],device)
        with torch.enable_grad() if training else torch.inference_mode():
            output=model(batch['inputs'])
            loss,terms=localization_loss(output,labels,config);count=int(terms['count'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite continuous GS-JEM loss')
            if training:
                optimizer.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'])
                if not torch.isfinite(norm):raise ValueError('Nonfinite continuous GS-JEM gradient')
                if count:optimizer.step()
        with torch.no_grad():
            valid=labels['matched'].bool()&output['localization_valid'].bool()&torch.isfinite(labels['gt_position']).all(-1)
            squared=(output['position_3d']-torch.nan_to_num(labels['gt_position'])).square().sum(-1)
            values=torch.stack((loss.detach(),terms['huber'].detach(),terms['nll'].detach(),
                                terms['position_huber'].detach(),squared[valid].sum())).double()
            values[:4]*=count;totals[:5]+=values;totals[5]+=count
        frames+=len(batch['metadata']);progress.update(len(batch['metadata']))
        if step%config['log_every_batches']==0 or step==len(loader):
            numbers=totals.cpu().tolist();den=max(numbers[5],1)
            progress.set_postfix(stage=description,loss=f'{numbers[0]/den:.4f}',
                huber=f'{numbers[1]/den:.4f}',nll=f'{numbers[2]/den:.4f}',
                frame_s=f'{frames/max(time.monotonic()-start,1e-9):.1f}')
    numbers=totals.cpu().tolist();count=int(numbers[5]);elapsed=time.monotonic()-start
    if count<1:raise ValueError('Split has no valid matched targets')
    return {**{name:numbers[i]/count for i,name in enumerate(names)},
            'position_rmse_m':float(np.sqrt(numbers[4]/count)),'count':count,'frame_count':frames,
            'elapsed_s':elapsed,'frames_per_second':frames/max(elapsed,1e-9),'batch_size':config['batch_size']}


def train_worker(spec):
    config=spec['config'];base_binding=spec['binding'];root=Path(spec['output'])
    device=distributed.device_for(spec['device'])
    datasets={key:open_dataset(value) for key,value in spec['datasets'].items()}
    frame_count=sum(len(dataset) for dataset in datasets.values())
    completed=0
    for variant in VARIANTS:
        path=root/variant/'last.pt'
        if path.exists():completed+=int(load_checkpoint(path,{**base_binding,'variant':variant})['epoch'])*frame_count
    total=len(VARIANTS)*config['epochs']*frame_count
    with tqdm(total=total,initial=completed,desc='连续 GS-JEM 总训练进度',unit='frame',dynamic_ncols=True,
              mininterval=.5,disable=not distributed.primary()) as progress:
        for variant in VARIANTS:
            directory=root/variant;binding={**base_binding,'variant':variant}
            if complete(directory,binding,'training_complete.json'):continue
            seed_everything(config['seed'])
            network=GSJEMNetwork(config,variant=variant).to(device)
            optimizer=torch.optim.AdamW(network.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
            first=0;best=float('inf');history=[]
            if (directory/'last.pt').exists():
                saved=load_checkpoint(directory/'last.pt',binding)
                network.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
                first=saved['epoch'];best=saved['best_validation_rmse_m'];history=saved['history']
                distributed.restore_rng(saved,device)
            model=distributed.wrap(LossOutputs(network),device);start=time.monotonic()
            for epoch in range(first,config['epochs']):
                tr=epoch_pass(model,make_loader(datasets['train'],config,True,epoch),device,config,optimizer,progress,
                              f'{variant} train {epoch+1}/{config["epochs"]}')
                va=epoch_pass(model,make_loader(datasets['validation'],config),device,config,None,progress,
                              f'{variant} validation {epoch+1}/{config["epochs"]}')
                history.append(dict(epoch=epoch+1,batch_size=config['batch_size'],train=tr,validation=va))
                improved=va['position_rmse_m']<best
                if improved:best=va['position_rmse_m']
                states=distributed.gather_rng(device)
                if distributed.primary():
                    record=dict(schema=SCHEMA,binding=binding,variant=variant,model=network.state_dict(),
                                optimizer=optimizer.state_dict(),epoch=epoch+1,history=history,config=config,
                                best_validation_rmse_m=best,rank_rng_states=states,rng=states[0],
                                execution=distributed.execution_record(),
                                trainable_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad))
                    if improved:atomic_torch(directory/'best.pt',record)
                    atomic_torch(directory/'last.pt',record);atomic_json(directory/'history.json',history)
                    progress.write(f'{variant} epoch {epoch+1}/{config["epochs"]} loss={tr["loss"]:.4f}, '
                        f'huber={tr["huber"]:.4f}, nll={tr["nll"]:.4f}, val_loss={va["loss"]:.4f}, '
                        f'val_3D_RMSE={va["position_rmse_m"]:.4f}m, train={tr["frames_per_second"]:.1f}frame/s')
                distributed.barrier()
            if distributed.primary():
                if implementation_sources()!=base_binding['source_files_sha256']:
                    raise ValueError('Implementation changed during continuous training')
                plot_history(directory,history)
                files=('best.pt','last.pt','history.json','loss.png')
                atomic_json(directory/'training_complete.json',dict(status='complete',binding=binding,
                    artifacts_sha256={name:sha_file(directory/name) for name in files}))
            distributed.barrier()
            del model,network,optimizer
            if device.type=='cuda':torch.cuda.empty_cache()


def baseline_checkpoint(args, legacy_validation, continuous_validation):
    """Only the frozen baseline reader depends on legacy D1 / Phase E."""
    root=Path(args.baseline_root);path=root/'B2/best.pt'
    published=json.loads((root/'complete.json').read_text())
    if published.get('status')!='complete' or published.get('artifacts_sha256',{}).get('B2/best.pt')!=sha_file(path):
        raise ValueError('Frozen B2 checkpoint is not bound to its published completion receipt')
    binding={**published['binding'],'variant':'B2'};saved=load_baseline_checkpoint(path,binding)
    if binding.get('implementation_sha256')!=baseline_implementation_sha():raise ValueError('B2 scientific implementation changed')
    old=binding.get('datasets',{}).get('validation',{})
    for key in ('query_summary_sha256','shared_summary_sha256','split_manifest_sha256','protocol_sha256','frozen_visual_profile'):
        if old.get(key)!=legacy_validation.binding.get(key):raise ValueError('Frozen B2 validation input mismatch: '+key)
    if not set(legacy_validation.binding['episodes']).issubset(old.get('episodes',[])):
        raise ValueError('B2 baseline episode partition differs')
    for key in ('split_manifest_sha256','protocol_sha256','frozen_visual_profile'):
        if continuous_validation.binding.get(key)!=legacy_validation.binding.get(key):
            raise ValueError('Continuous and B2 source populations differ: '+key)
    return path,saved


def check_paired_batch(current, old):
    if len(current['metadata'])!=len(old['metadata']):raise ValueError('B2 paired batch length differs')
    for a,b in zip(current['metadata'],old['metadata']):
        for key in ('episode_id','frame_idx','physical_time_s','detection_uids','track_ids','gt_ids','gt_count'):
            if a[key]!=b[key]:raise ValueError('B2 paired frame identities/matching differ: '+key)
    for key in ('matched','target_depth','gt_position'):
        if not torch.allclose(current['labels'][key],old['labels'][key],atol=1e-5,rtol=0,equal_nan=True):
            raise ValueError('B2 paired supervision differs: '+key)
    for key in ('mu','sigma','ray_origin','ray_direction','roi','geometry','member_valid'):
        if not torch.allclose(current['inputs'][key],old['inputs'][key],atol=1e-5,rtol=0,equal_nan=True):
            raise ValueError('B2 paired visual observations differ: '+key)


def prediction_record(meta, output, index, inputs):
    """GT-free continuous outputs; no discrete candidate decision is exported."""
    n=meta['detection_count'];valid=inputs['evidence_valid'][index].bool()
    indices=torch.nonzero(valid,as_tuple=False).flatten();padded=inputs['mu'].shape[1]
    def member(key):return output[key][index,:n].detach().cpu().numpy()
    row={key:meta.get(key) for key in ('episode_id','frame_idx','physical_time_s','coordinate_frame','track_ids','track_uids','detection_uids')}
    for key in ('depth_mean_m','depth_std_m','position_3d','localization_valid','depth_residual_m'):
        if key in output:row[key]=member(key)
    # Member-major trajectories retain numerical sample coordinates and masks;
    # they are quadrature/query locations, not labels or classification choices.
    for key in ('depth_history','sigma_history','search_bounds_history','sample_depth_history','sample_valid_history',
                'sample_count_history','query_coverage_history','search_expanded_history'):
        if key in output:row[key]=member(key)
    row['evidence_indices']=indices.cpu().tolist()
    row['evidence_coordinates']=inputs['evidence_coordinates'][index].index_select(0,indices).detach().cpu().numpy()
    if 'member_evidence_attention' in output:
        row['member_evidence_attention']=output['member_evidence_attention'][index,:n].index_select(-1,indices).detach().cpu().numpy()
    if 'observer_evidence_attention' in output:
        row['observer_evidence_attention']=output['observer_evidence_attention'][index].index_select(0,indices).detach().cpu().numpy()
    if 'evidence_source_attention' in output:
        source=output['evidence_source_attention'][index].index_select(0,indices)
        row['evidence_source_attention']=torch.cat((source[:,:n],source[:,padded:padded+2]),dim=-1).detach().cpu().numpy()
        row['evidence_source_order']=list(meta['detection_uids'])+['observer','unknown']
    for key in ('member_attention',):
        if key in output:row[key]=output[key][index,:n,:n].detach().cpu().numpy()
    if 'observer_member_attention' in output:row['observer_member_attention']=member('observer_member_attention')
    row['observer_state']=inputs['observer_state'][index].detach().cpu().numpy()
    row['observer_feature_valid']=inputs['observer_feature_valid'][index].detach().cpu().numpy()
    row['observer_valid']=bool(inputs['observer_valid'][index])
    for key in ('radar_file','radar_receipt_sha256','radar_source_iq_sha256'):
        if key in meta:row[key]=meta[key]
    row.update(uncertainty_status='predicted marginal scale; post-fusion calibration not established',
               inference_contract='continuous depth updates; adaptive numerical ray queries; no candidate softmax',
               association_semantics='computational attention, not independently separated power or calibrated echo ownership')
    return row


@torch.inference_mode()
def evaluate_export(args, datasets, config, binding, baseline_saved, legacy_validation):
    root=Path(args.localization_output);device=torch.device(args.device)
    old=LocalizationNetwork('B2',baseline_saved['config']).to(device);old.load_state_dict(baseline_saved['model']);old.eval()
    models={};checkpoints={};shas={}
    for variant in VARIANTS:
        checkpoint=load_checkpoint(root/variant/'best.pt',{**binding,'variant':variant})
        model=GSJEMNetwork(config,variant=variant).to(device);model.load_state_dict(checkpoint['model']);model.eval()
        models[variant]=model;checkpoints[variant]=checkpoint;shas[variant]=sha_file(root/variant/'best.pt')
    rows={name:[] for name in ('B0','B2',*VARIANTS)};standardized={name:[] for name in VARIANTS}
    for split,dataset in datasets.items():
        paths={name:root/name/f'{split}_predictions.jsonl' for name in VARIANTS}
        temporaries={name:path.with_name(path.name+f'.{os.getpid()}.tmp') for name,path in paths.items()}
        try:
            with ExitStack() as stack:
                streams={name:stack.enter_context(path.open('w')) for name,path in temporaries.items()}
                old_loader=iter(make_loader(legacy_validation,config,collate=legacy_collate)) if split=='validation' else None
                for batch in tqdm(make_loader(dataset,config),desc=f'Continuous GS-JEM {split} export',unit='batch',dynamic_ncols=True):
                    inputs=to_device(batch['inputs'],device)
                    outputs={name:model(inputs) for name,model in models.items()}
                    if split=='validation':
                        old_batch=next(old_loader);check_paired_batch(batch,old_batch)
                        old_inputs=to_device(old_batch['inputs'],device)
                        rows['B0'].extend(prediction_rows(batch,baseline(inputs),'B0'))
                        rows['B2'].extend(prediction_rows(old_batch,old(old_inputs),'B2'))
                        for name,result in outputs.items():
                            rows[name].extend(prediction_rows(batch,result,name))
                            target=batch['labels']['target_depth'].to(device)
                            mask=batch['labels']['matched'].to(device).bool()&result['localization_valid']
                            z=(result['depth_mean_m']-target).abs()/result['depth_std_m'].clamp_min(1e-6)
                            standardized[name].extend(z[mask].cpu().tolist())
                    for name,result in outputs.items():
                        for i,meta in enumerate(batch['metadata']):
                            row=prediction_record(meta,result,i,inputs)
                            row.update(model='GS-JEM-'+name,checkpoint_sha256=shas[name],split=split,
                                       evaluation_scope='held-out validation episodes' if split=='validation' else 'in-sample TRAIN operational predictions')
                            streams[name].write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n')
                if old_loader is not None and next(old_loader,None) is not None:raise ValueError('B2 has extra validation frames')
            for name,path in paths.items():temporaries[name].replace(path)
        finally:
            for path in temporaries.values():path.unlink(missing_ok=True)
    comparisons=(('B0','Individual'),('B2','Individual'),('B0','Full'),('B2','Full'),('Individual','Full'))
    metrics=dict(models={name:evaluate_rows(value) for name,value in rows.items()},
        paired_comparisons={f'{new}_minus_{old_name}':paired_bootstrap(rows[old_name],rows[new],
            repeats=config['bootstrap_replicates'],seed=config['seed']) for old_name,new in comparisons},
        evaluation_split='validation development set, not a blind TEST',TEST_added=False,
        baseline_B2_checkpoint_sha256=binding['baseline_B2']['sha256'],checkpoint_sha256=shas,
        best_epoch={name:value['epoch'] for name,value in checkpoints.items()},
        trainable_parameters={name:value['trainable_parameters'] for name,value in checkpoints.items()},
        shared_budget=dict(epochs=config['epochs'],global_batch_size=config['batch_size'],seed=config['seed']))
    metrics['depth_uncertainty']={}
    for name,values in standardized.items():
        z=np.asarray(values,float);metrics['depth_uncertainty'][name]=dict(status='predicted marginal scale; no post-fusion calibration',
            matched_count=len(z),coverage_1sigma=float(np.mean(z<=1)) if len(z) else None,
            coverage_1_96sigma=float(np.mean(z<=1.96)) if len(z) else None,
            coverage_3sigma=float(np.mean(z<=3)) if len(z) else None)
    for name,value in rows.items():atomic_json(root/'evaluation'/f'{name}.json',value)
    atomic_json(root/'metrics.json',metrics);write_report(root,metrics,binding)
    return metrics


def write_report(root,metrics,binding):
    lines=['# GS-JEM 连续深度联合定位', '',
        '新模型直接读取冻结视觉/GSE/DMRG、观察机导航和原生 HDF5；D1/Phase E 只用于重新评价冻结 B2。',
        'Individual 和 Full 从相同视觉均值初始化连续深度，迭代后重新采样雷达场；没有固定五候选或候选 Softmax。',
        '数值射线采样不是深度类别；采样/插值不会提高雷达物理分辨率。全部 40 个 Doppler bin 保留，不使用未验证速度先验。',
        'Individual 不使用群特征、成员关系或由其他成员更新的共享状态；Full 使用不确定的 LOMO/DMRG 软关系和三方联合消息。',
        '观察机保持独立节点，不计入群中心或队形。TRAIN 是冻结视觉模型常规预测，非完整视觉流水线 OOF；没有 TEST。',
        'GT 只用于监督及评价，四模型采用同一批检测/GT 匹配；漏检 GT 计入成功率分母。', '',
        '| 模型 | Depth RMSE (m) | 3D RMSE (m) | MAE (m) | P95 (m) | 全 GT ≤1m | 全 GT ≤3m |',
        '|---|---:|---:|---:|---:|---:|---:|']
    def fmt(value,percentage=False):return '—' if value is None else f'{100*value:.2f}%' if percentage else f'{value:.4f}'
    for name,value in metrics['models'].items():
        m=value['overall'];lines.append('| '+name+' | '+' | '.join(fmt(m[key],key.startswith('success')) for key in
            ('depth_rmse_m','position_rmse_m','position_mae_m','position_p95_m','success_1m','success_3m'))+' |')
    lines+=['',f'最佳 epoch：{metrics["best_epoch"]}。按各模型 Validation 3D RMSE 选择；训练预算相同。',
        f'可训练参数：{metrics["trainable_parameters"]}。Individual 的跨成员分支禁用，不把额外参数本身当作协同证据。',
        'metrics.json 包括 Full−Individual、与 B0/B2 差值的 episode 配对重采样区间、群规模/可见率分组和 σ 覆盖率。',
        '逐帧结果保存深度迭代轨迹、搜索边界、数值采样位置/有效性及软关联；这些权重不是物理功率归属。',
        'LOMO 降低自身反馈，但不能消除所有成员共享的视觉偏差；群空间协方差不是独立定位测量。',
        '导航协方差缺失时保留掩码；输出 σ 未经过融合后校准，不能宣称校准后后验概率。',
        '当前实现是展开的连续点估计及边际尺度回归，不是已经归一化的完整联合深度后验密度。',
        f'输入与代码绑定 SHA：`{digest(binding)}`',f'冻结 B2 SHA：`{metrics["baseline_B2_checkpoint_sha256"]}`']
    (Path(root)/'GS_JEM_CONTINUOUS_REPORT_CN.md').write_text('\n'.join(lines)+'\n')


def cache_preflight(datasets, root):
    """Budget missing native-field CPU shards, allowing existing bound shards."""
    root=Path(root);required=0;total=0
    for split,dataset in datasets.items():
        # 40-channel float32 field + per-Doppler bool mask + generous compact
        # observations/evidence overhead. No copy is loaded wholesale to GPU.
        budget=len(dataset)*(40*128*16*16*5+1024*1024);total+=budget
        present=0;folder=root/split
        try:
            manifest=json.loads((folder/'manifest.json').read_text())
            if manifest.get('binding')==tensor_binding(dataset):present=sum(p.stat().st_size for p in folder.glob('episode_*.pt'))
        except (OSError,ValueError):pass
        required+=max(0,budget-present)
    required+=2*2**30  # Atomic replacement and bounded parallel shard headroom.
    free=shutil.disk_usage(root.parent).free
    print(f'[continuous cache] native fields + visual tensors budget ≈ {total/2**30:.2f} GiB; '
          f'additional reserve {required/2**30:.2f} GiB; free {free/2**30:.2f} GiB. CPU mmap, per-batch GPU transfer.',flush=True)
    if free<required:raise ValueError('Insufficient space for native continuous-field tensor cache; select another output/cache disk')


def run(args):
    root=Path(args.localization_output).resolve();old_root=Path(args.baseline_root).resolve()
    if args.max_episodes_per_split is not None and root==DEFAULT_OUTPUT.resolve():
        raise ValueError('Subset verification requires a separate output directory')
    for source in (args.output,args.shared_output,args.visual_root,args.data_root,args.radar_root):
        source=Path(source).resolve()
        if root.is_relative_to(source) or source.is_relative_to(root):raise ValueError('Continuous output must be separate from frozen inputs')
    if root==old_root or old_root.is_relative_to(root) or any(root.is_relative_to(old_root/name) for name in ('B0','B2','GS_JEM')):
        raise ValueError('Continuous GS-JEM cannot overwrite previous localization model/results')
    if args.check_only and not (root/'complete.json').exists():
        print('[continuous GS-JEM] Missing completion marker; training is required.',flush=True);return 1
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.gs_jem.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Continuous GS-JEM output is occupied') from None
        return run_locked(args)


def run_locked(args):
    root=Path(args.localization_output);config=legacy_config(args)
    if config['parallel_mode'] not in ('ddp','single'):raise ValueError('Expected DDP or explicit single mode')
    if config['loader_workers']!=0:raise ValueError('Packed native-field data requires loader_workers=0')
    if type(config.get('joint_rounds')) is not int or not 1<=config['joint_rounds']<=8:raise ValueError('joint_rounds must be in 1..8')
    splits=json.loads(Path(args.splits).read_text())['splits']
    expected={'train':[f'episode_{i:06d}' for i in range(1,801)],'validation':[f'episode_{i:06d}' for i in range(801,1001)]}
    if splits!=expected:raise ValueError('Expected TRAIN episodes1..800, Validation801..1000, no TEST')
    datasets={}
    for split in ('train','validation'):
        episodes=splits[split][:args.max_episodes_per_split] if args.max_episodes_per_split else splits[split]
        datasets[split]=GSJEMDataset(args.visual_root,args.data_root,args.splits,args.radar_root,args.sigma_calibration_file,
            split=split,window=args.window,episodes=episodes,evidence_nodes=config['evidence_nodes'])
        if not len(datasets[split]):raise ValueError('Empty continuous '+split+' dataset')
    legacy=FusionDataset(args.output,args.shared_output,args.visual_root,args.data_root,args.splits,
        split='validation',window=args.window,episodes=datasets['validation'].binding['episodes'])
    old_path,old_saved=baseline_checkpoint(args,legacy,datasets['validation'])
    sources=implementation_sources()
    binding=dict(schema=SCHEMA,config=config,source_files_sha256=sources,
        datasets={key:{k:v for k,v in dataset.binding.items() if k!='sources'} for key,dataset in datasets.items()},
        baseline_B2=dict(path=str(old_path),sha256=sha_file(old_path),published_complete_sha256=sha_file(Path(args.baseline_root)/'complete.json')),
        training_input_scope='frozen in-sample operational visual predictions; not full-chain OOF',
        models=list(VARIANTS),GT_in_forward=False,TEST_added=False,discrete_depth_candidates=False,
        coordinate_frame='base_local',doppler_search='all 40 native bins; no velocity-conditioned gate')
    if args.check_only:
        valid=complete(root,binding);print('[continuous GS-JEM] '+('Complete; skip.' if valid else 'Missing or stale outputs.'),flush=True);return 0 if valid else 1
    if complete(root,binding):print('[continuous GS-JEM] Both models and results complete; skip.',flush=True);return 0
    for variant in VARIANTS:
        for name in ('best.pt','last.pt'):
            path=root/variant/name
            if path.exists():load_checkpoint(path,{**binding,'variant':variant})
    if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable; CPU is suitable for small verification')
    if config['tensor_cache']:
        cache=root/'training_cache'/'tensors';cache.parent.mkdir(parents=True,exist_ok=True);cache_preflight(datasets,cache)
        datasets={key:prepare_tensor_cache(dataset,cache,workers=config['tensor_cache_workers']) for key,dataset in datasets.items()}
    if implementation_sources()!=sources:raise ValueError('Code changed during field preparation; restart with one consistent implementation')
    atomic_json(root/'run_config.json',dict(binding=binding,device=args.device,
        GPU_policy='all selected GPUs, no utilization threshold, free VRAM >20GiB',native_field_cache='CPU mmap; never entire dataset on GPU'))
    if not all(complete(root/name,{**binding,'variant':name},'training_complete.json') for name in VARIANTS):
        spec=dict(config=config,binding=binding,output=str(root),device=args.device,datasets={key:describe_dataset(value) for key,value in datasets.items()})
        workers=1 if config['parallel_mode']=='single' else None
        if not distributed.launch('multimodal_fusion.gs_jem.run','train_worker',(spec,),device=args.device,workers=workers):train_worker(spec)
    metrics=evaluate_export(args,datasets,config,binding,old_saved,legacy)
    from .visualize import write_visualizations
    files=write_visualizations(root,metrics)
    files+=['run_config.json','metrics.json','GS_JEM_CONTINUOUS_REPORT_CN.md']
    for variant in VARIANTS:
        files += [f'{variant}/{name}' for name in ('best.pt','last.pt','history.json','loss.png','training_complete.json','train_predictions.jsonl','validation_predictions.jsonl')]
    files += [f'evaluation/{name}.json' for name in ('B0','B2',*VARIANTS)]
    if implementation_sources()!=sources:raise ValueError('Implementation changed before continuous GS-JEM publication')
    atomic_json(root/'complete.json',dict(status='complete',binding=binding,artifacts_sha256={name:sha_file(root/name) for name in files}))
    print('[continuous GS-JEM] Complete: '+str(root/'GS_JEM_CONTINUOUS_REPORT_CN.md'),flush=True)
    print(json.dumps({key:value['overall'] for key,value in metrics['models'].items()},ensure_ascii=False),flush=True)
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--localization-config',default=str(MODULE/'configs/gs_jem.json'))
    parser.add_argument('--localization-output',default=str(DEFAULT_OUTPUT))
    parser.add_argument('--baseline-root',default=str(PROJECT/'results/joint_processing/localization'))
    parser.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'),help='Frozen B2 evaluation queries only')
    parser.add_argument('--shared-output',default=str(PROJECT/'results/joint_processing/shared_evidence'),help='Frozen B2 evaluation evidence only')
    parser.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    parser.add_argument('--data-root',default=str(PROJECT/'data'))
    parser.add_argument('--radar-root',default=str(PROJECT/'results/BS_echo/radar_spectra'))
    parser.add_argument('--splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    parser.add_argument('--sigma-calibration-file',default=str(PROJECT/'results/joint_processing/input_protocol/train_oof_calibration/sigma_calibration.json'))
    parser.add_argument('--frozen-input-manifest',help='Legacy option; the new model binds raw V2G/HDF5 and its TRAIN-only sigma certificate')
    parser.add_argument('--window',choices=('rectangular',),default='rectangular')
    for name in ('epochs','batch-size','loader-workers','tensor-cache-workers','log-every-batches','max-episodes-per-split'):
        parser.add_argument('--'+name,type=int)
    parser.add_argument('--learning-rate',type=float)
    parser.add_argument('--parallel-mode',choices=('ddp','single'))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--gpus',help='Resource wrapper identities; CUDA_VISIBLE_DEVICES controls DDP')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args(argv)
    if args.max_episodes_per_split is not None and args.max_episodes_per_split<1:parser.error('max-episodes-per-split must be positive')
    try:return run(args)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
        print('[continuous GS-JEM] Error: '+str(error),file=sys.stderr,flush=True);return 2


if __name__=='__main__':raise SystemExit(main())
