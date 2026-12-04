"""Phase 1.5: frozen DEV acceptance, conditional TRAIN OOF, deterministic group states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ...layout import source_name,phase_path,baseline_path
from ..features import atomic_json,digest
from ..partitions import validation_key
from ..progress import phase_source_sha
from .data import FeatureStore,load_head,predict,clean
from .calibration import partition,calibrate
from .oof import folds,fold_worker
from ..association import associate_episode,SpatialHistory
from .evaluation import Acceptance
from ...src.rvloc.group_joint.group.contracts import Members,localization_covariance,base_transform,physical_time
from ...src.rvloc.group_joint.group.group_state import group_state
from ...src.rvloc.group_joint.group.relation_graph import relation_graph
from uav_vision.scripts.dinov3_detector import sha256

PROJECT=Path(__file__).resolve().parents[4]
PACKAGE=Path(__file__).resolve().parents[2]


def source_hashes():
    paths=list((PACKAGE/'scripts/phase15').glob('*.py'))+list((PACKAGE/'src').rglob('*.py'))
    paths += [PACKAGE/'scripts/model.py',PACKAGE/'scripts/geometry.py',PACKAGE/'scripts/features.py',PACKAGE/'scripts/association.py',PACKAGE/'scripts/tracking.py',PACKAGE/'scripts/temporal_filter.py']
    return {source_name(p,PROJECT):phase_source_sha(p) for p in sorted(paths)}


def export_episode(store,name,model,device,calibration,checkpoint,output,audit,progress,mode):
    data,meta,frames=store.episode(name)
    # Only static station extrinsics are used, never IQ/RD/AE or echo targets.
    base_path=store.root/name/'echoes/metadata.json'
    station=json.loads(base_path.read_text());origin,basis=base_transform(station)
    identities=associate_episode(data,frames,name,meta)
    mu,sigma_raw=predict(model,{k:data[k] for k in ('roi','geometry')},device)
    sigma=sigma_raw*calibration['scale']
    p=(data['origins'].numpy()+mu[:,None]*data['directions'].numpy()-origin)@basis
    rays=data['directions'].numpy()@basis;origins=(data['origins'].numpy()-origin)@basis
    focal=meta['resolution'][0]/(2*np.tan(np.deg2rad(meta['reported_camera_fov_deg'])/2))
    covariance=localization_covariance(rays,mu,sigma,focal)
    grouped={f['frame_idx']:[] for f in frames}
    for index,row in enumerate(data['records']):grouped[row['frame_index']].append(index)
    spatial_history=SpatialHistory();folder=output/mode/name;folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/'coordinate_frame.json',dict(coordinate_frame='base_local',origin_ned=origin.tolist(),
        basis_columns_in_ned=basis.tolist(),transform='p_local = (p_ned - origin_ned) @ basis_columns_in_ned',
        basis_determinant=float(np.linalg.det(basis)),extrinsics_source=str(base_path),extrinsics_sha256=sha256(base_path),
        time_source='frame_idx * capture_metadata.frame_interval_s; not RPC timestamps'))
    path=folder/'frames.jsonl';temporary=folder/'frames.jsonl.tmp'
    with temporary.open('w') as stream:
        for frame in frames:
            fid=frame['frame_idx'];indices=np.array(grouped[fid],dtype=int)
            records=[data['records'][i] for i in indices]
            # Do not expose target_id, matched flags, rho or GT positions to prediction modules.
            boxes=np.array([r['bbox_xyxy'] for r in records],float).reshape(-1,4)
            scores=np.array([r['score'] for r in records]);appearance=data['roi'][indices].numpy()
            valid=(np.isfinite(p[indices]).all(axis=1)&np.isfinite(sigma[indices])&(mu[indices]>0)&(sigma[indices]>0)
                   &np.isfinite(covariance[indices]).all(axis=(1,2))&np.isfinite(scores)&(scores>=0)&(scores<=1))
            time=physical_time(fid,meta)
            identity_rows=[identities[i] for i in indices]
            ids=np.asarray([row['track_id'] for row in identity_rows],dtype=np.int64)
            association=np.asarray([row['association_confidence'] for row in identity_rows],float)
            previous_times=np.asarray([row['previous_observation_time_s'] if row['previous_observation_time_s'] is not None else np.nan for row in identity_rows])
            velocity,velocity_valid=spatial_history.update(identity_rows,p[indices],valid,time)
            centers=(boxes[:,:2]+boxes[:,2:])/2/np.asarray(meta['resolution'])
            members=Members(ids,p[indices],covariance[indices],scores,valid,centers,rays[indices],appearance,association,velocity,velocity_valid)
            state=group_state(members);graph=relation_graph(members)
            intervals=time-previous_times[members.velocity_valid]
            state['velocity_interval_s']=float(intervals[0]) if len(intervals) and np.allclose(intervals,intervals[0],rtol=0,atol=1e-8) else None
            state['velocity_interval_mixed']=bool(len(intervals) and state['velocity_interval_s'] is None)
            npz_name=f'frame_{fid:05d}.npz'
            npz_tmp=folder/(npz_name+'.tmp')
            with npz_tmp.open('wb') as file:
                np.savez_compressed(file,roi_features=appearance.astype(np.float32),track_ids=ids,
                    edge_features=graph['features'].astype(np.float32),edge_valid=graph['edge_valid'],
                    edge_velocity_valid=graph['relative_velocity_valid'],edge_appearance_valid=graph['appearance_valid'],
                    attention=graph['attention'].astype(np.float32),member_relation_context=graph['member_context'].astype(np.float32))
            npz_tmp.replace(folder/npz_name)
            observations=[]
            for j,i in enumerate(indices):
                observations.append(dict(episode_id=name,frame_idx=fid,physical_time_s=time,detection_id=records[j]['detection_id'],
                    track_id=int(ids[j]),track_uid=identity_rows[j]['track_uid'],track_label=identity_rows[j]['track_label'],
                    association_method=identity_rows[j]['association_method'],association_status=identity_rows[j]['association_status'],
                    association_cost=identity_rows[j]['association_cost'],association_cost_gap=identity_rows[j]['association_cost_gap'],bbox_xyxy=boxes[j].tolist(),roi_feature_ref=dict(file=npz_name,key='roi_features',row=j),
                    ray_origin=origins[i].tolist(),ray_direction=rays[i].tolist(),depth_mean_m=float(mu[i]),
                    depth_std_raw_m=float(sigma_raw[i]),depth_std_m=float(sigma[i]),position_3d=p[i].tolist(),
                    localization_covariance=covariance[i].tolist(),detection_confidence=float(scores[j]),localization_valid=bool(members.valid[j]),
                    coordinate_frame='base_local',checkpoint_sha=checkpoint,detector_checkpoint_sha=store.detector_sha,
                    association_confidence=float(members.association_confidence[j]),velocity=velocity[j].tolist(),velocity_valid=bool(members.velocity_valid[j]),
                    previous_observation_time_s=float(previous_times[j]) if np.isfinite(previous_times[j]) else None,
                    velocity_interval_s=float(time-previous_times[j]) if np.isfinite(previous_times[j]) else None,
                    uncertainty_transverse_model='2 pixel isotropic standard deviation, engineering assumption; not calibrated'))
            record=dict(episode_id=name,frame_idx=fid,physical_time_s=time,coordinate_frame='base_local',observations=observations,
                group=state,relations=dict(file=npz_name,feature_names=graph['feature_names'],attention_kind=graph['attention_kind'],
                    kernel_scales=graph['kernel_scales'],edge_count=int(graph['edge_valid'].sum()),context_valid=graph['context_valid']))
            stream.write(json.dumps(clean(record),allow_nan=False)+'\n')
            if audit is not None:audit.add(name,frame,meta,origin,basis,observations,state,graph)
            progress.update(1)
    temporary.replace(path)


def report(output,acceptance,calibration,manifest,tests):
    full=acceptance['dev_all'];held=acceptance['dev_diagnostic'];group=held['group']
    def fmt(value):return 'N/A' if value is None else f'{value:.4f}'
    lines=['# 视觉基线验收与群级状态输入报告','',
        '本轮为 Phase 1.5：复用现有冻结检测器和深度模型，未接入雷达、未训练群级网络。',
        'DEV 沿用原 val。模型已用整个 DEV 选择 checkpoint，因此以下诊断子集并非全新的盲测集；仅 σ 校准拟合与诊断按 episode 分离。TEST 未读取。','',
        '## 视觉基线验收','',
        '| 范围 | GT 数 | 匹配数 | 3D MAE m | 3D RMSE m | P95 m | P99 m | Depth RMSE m |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,row in [('全 DEV',full),('DEV 校准外诊断',held)]:
        m=row['position_3d_m'];lines.append(f'| {label} | {row["gt"]} | {row["matched"]} | {fmt(m["mae"])} | {fmt(m["rmse"])} | {fmt(m["p95"])} | {fmt(m["p99"])} | {fmt(row["depth_m"]["rmse"])} |')
    lines += ['', '定位误差为匹配且定位有效目标的条件指标；以下成功率以全部 GT 为分母，漏检和无效定位均计失败。二维匹配数 box_matched、定位有效数 matched、无效定位数 invalid_localization_count 分开保存在 acceptance.json。', '',
        '| 范围 | ≤1 m | ≤3 m | ≤5 m |','|---|---:|---:|---:|']
    for label,row in [('全 DEV',full),('DEV 校准外诊断',held)]:
        lines.append('| '+label+' | '+' | '.join(f'{100*row["all_gt_success_rate"][str(t)]:.2f}%' for t in (1,3,5))+' |')
    lines += ['', '### DEV 分组诊断', '', '按资产分组的结果如下。资产可能同时出现在 TRAIN，不能把该表解释为未见资产泛化。', '',
        '| UAV 资产 | GT 数 | 3D MAE m | P95 m | 全 GT ≤3m |', '|---|---:|---:|---:|---:|']
    for name,row in sorted(full['subgroups']['asset'].items()):
        lines.append(f'| {name} | {row["gt"]} | {fmt(row["position_3d_m"]["mae"])} | {fmt(row["position_3d_m"]["p95"])} | {100*row["all_gt_success_rate"]["3"]:.2f}% |')
    for key,title in [('distance_bin','相机到 GT 的距离 m'),('box_scale_bin','预测框短边 px'),('aspect_bin','目标机头与目标到相机方向夹角 deg')]:
        lines += ['', title, '', '| 分组 | GT 数 | 匹配数 | 3D MAE m | 全 GT ≤3m |', '|---|---:|---:|---:|---:|']
        for name,row in sorted(full['subgroups'][key].items()):
            lines.append(f'| {name} | {row["gt"]} | {row["matched"]} | {fmt(row["position_3d_m"]["mae"])} | {100*row["all_gt_success_rate"]["3"]:.2f}% |')
    lines += ['', '每帧全部成员都成功的比例另存于 acceptance.json 的 all_members_frame_success_rate，不能与逐目标成功率混淆。',
        '资产、距离、预测框短边尺度、目标相对朝向的分组统计见 acceptance.json/subgroups；只有一种资产时不能宣称跨资产泛化。','',
        '## σ 校准','',f'校准 episode 数：{len(calibration["fit_episode_ids"])}；缩放 s={calibration["scale"]:.6f}，σ_cal=sσ，μ 与位置保持不变。',
        f'校准外诊断的原始/校准后 95% 覆盖率：{fmt(held["uncertainty"]["raw"]["95"])} / {fmt(held["uncertainty"]["calibrated"]["95"])}。',
        '帧间相关、模型选取曾使用 DEV，不能把该覆盖率宣称为严格独立的概率保证。横向像素误差暂用 2 px 工程假设，完整三维协方差尚未校准。','',
        '## 冻结观测与 OOF','',
        '二维关联先生成唯一 Track ID，再进行单帧深度定位；身份匹配不使用深度、GT 或背景仿射补偿。每帧导出检测框、1024 维 ROI 引用、光心射线、μ、原始/校准 σ、base_local 位置与协方差、置信度、物理时间、track ID 和 SHA。GT 不写入观测字段，只用于验收。',
        f'运行模式：{manifest["mode"]}。',
        'TRAIN 的深度头按 episode 交叉拟合；每折训练和内部 σ 校准均排除该折目标 episode。折数/轮数固定，不读取 DEV/TEST 选择 OOF 参数。',
        '限制：现有固定检测器曾在 TRAIN 上训练，故 OOF 仅覆盖深度头与 σ 校准，不能称为完整视觉链路 OOF。',
        '若本次为 dev_only，TRAIN OOF 尚未执行；完整同入口命令可生成，绝不把现有训练集内预测冒充 OOF。','',
        '## 确定性群状态与关系图','',
        f'诊断集群中心误差 MAE：{fmt(group["center_error_m"]["mae"])} m；空间协方差 Frobenius 误差均值：{fmt(group["shape_covariance_frobenius_error_m2"]["mae"])} m²。',
        f'成员相对位置误差 MAE：{fmt(group["relative_position_error_m"]["mae"])} m；成员相对速度误差 MAE：{fmt(group["relative_velocity_error_m_s"]["mae"])} m/s。',
        '群中心使用 bounded-influence 鲁棒聚合；空间协方差描述观察到的群形状，中心测量协方差另存，后者假设成员误差独立。缺失成员不插值、不用 GT 补全。',
        '速度在二维 ID 固定后，仅用过去的有效三维观测和声明的物理时间，导出每个速度的起止时间/跨度；首帧、新轨迹及低置信关联速度无效。速度评价用同一跨度的 GT 差分，群体速度混合不同跨度时不计入该速度指标。主方向退化时标记无效，LOMO 对每个成员单独排除后重算位置与速度状态。',
        '关系图为动态全连接有向图（无自环），保存相对图像位置、射线夹角、外观余弦、相对位置/速度、协方差尺度与关联置信度，以及各项有效性。',
        'Attention 为固定边条件 softmax 核，不含随机或训练参数。输出关系上下文，不修改 μ/位置，因此本轮不能声称 P2/P3 改善了个体定位；P1、P3 训练与边打乱性能实验留待下一阶段。','',
        '## 测试与复现','',f'自动前向/契约测试：{tests}。',
        f'冻结深度 checkpoint SHA256：`{manifest["checkpoint_sha"]}`',f'冻结检测器 SHA256：`{manifest["detector_sha"]}`',
        f'特征缓存指纹：`{manifest["feature_fingerprint"]}`',f'运行指纹：`{manifest["run_fingerprint"]}`',
        '完整源码、输入外参 SHA、参数及产物 SHA 清单见 manifest.json / artifacts.json。','',
        '验收没有擅自设“合格”业务阈值，acceptance.json 提供实际精度与覆盖率；是否进入 Phase 2 由所需定位精度决定。',
        '',f'结果目录：`{output}`']
    path=output/'VISION_TO_GROUP_STATE_REPORT_CN.md';path.write_text('\n'.join(lines)+'\n')
    doc=PACKAGE/'docs/VISION_TO_GROUP_STATE_REPORT_CN.md'
    doc.write_text(path.read_text())  # Requested current report; immutable run reports stay in results.
    return path


def execution_plan(store,baseline,dev_only=False,oof_folds=5,oof_epochs=50):
    """Read-only plan shared with the automatic entrypoint before GPU allocation."""
    baseline=Path(baseline)
    train_names=store.splits['train'];dev_names=store.splits[validation_key(store.splits)]
    calibration_names,diagnostic_names=partition(dev_names)
    fold_names=folds(train_names,oof_folds)
    selected=dev_names if dev_only else train_names+dev_names
    extrinsics={name:sha256(store.root/name/'echoes/metadata.json') for name in selected}
    manifest=dict(schema='vision_to_group_phase15_v1',mode='dev_only' if dev_only else 'dev_and_train_oof',
        checkpoint_sha=sha256(baseline/'best.pt'),detector_sha=store.detector_sha,feature_fingerprint=store.run['feature_fingerprint'],
        baseline_run_config_sha=sha256(baseline/'run_config.json'),oof_training_config=store.config,
        source=source_hashes(),extrinsics_sha=extrinsics,calibration_episodes=calibration_names,diagnostic_episodes=diagnostic_names,
        oof_folds=fold_names if not dev_only else None,oof_epochs=oof_epochs,TEST_read=False,
        detector_oof=False,depth_head_oof=not dev_only,frame='base_local',physical_time='frame_idx * frame_interval_s')
    fingerprint=digest(manifest);manifest['run_fingerprint']=fingerprint
    return manifest,phase_path(PROJECT,fingerprint)


def verify_complete(output,fingerprint):
    """Completed marker plus manifest and all artifact checksums must agree."""
    output=Path(output)
    if not (output/'complete.json').exists():return False
    completed=json.loads((output/'complete.json').read_text())
    if completed.get('run_fingerprint')!=fingerprint:raise ValueError('Completed run fingerprint differs')
    if completed['artifacts_sha']!=sha256(output/'artifacts.json'):raise ValueError('Artifact manifest changed')
    artifacts=json.loads((output/'artifacts.json').read_text())
    for name,checksum in artifacts.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe artifact path')
        if not (output/relative).is_file() or sha256(output/relative)!=checksum:raise ValueError('Completed artifact changed')
    return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase15',action='store_true')
    parser.add_argument('--baseline',type=Path,default=baseline_path(PROJECT))
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--gpus')
    parser.add_argument('--dev-only',action='store_true',help='DEV acceptance/export only; no OOF model training')
    parser.add_argument('--oof-folds',type=int,default=5)
    parser.add_argument('--oof-epochs',type=int,default=50)
    args=parser.parse_args(argv)
    if args.oof_epochs<1:parser.error('OOF epochs must be positive')
    if args.gpus and args.gpus!=os.environ.get('CUDA_VISIBLE_DEVICES'):parser.error('GPU allocation mismatch')
    if args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable')
    with (args.baseline/'.training.lock').open('a+') as baseline_lock:
        try:fcntl.flock(baseline_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Baseline training is active; wait for its checkpoint to finish before Phase 1.5')
        device=torch.device('cpu' if args.device=='cpu' else 'cuda:0');torch.set_num_threads(2)
        store=FeatureStore(args.baseline);checkpoint=args.baseline/'best.pt';model,saved=load_head(checkpoint,device)
        if saved['feature_fingerprint']!=store.run['feature_fingerprint'] or saved['detector_weights_sha256']!=store.detector_sha:
            raise ValueError('Baseline checkpoint/feature binding mismatch')
        manifest,output=execution_plan(store,args.baseline,args.dev_only,args.oof_folds,args.oof_epochs)
        fingerprint=manifest['run_fingerprint']
        train_names=store.splits['train'];dev_names=store.splits[validation_key(store.splits)]
        calibration_names=manifest['calibration_episodes'];diagnostic_names=manifest['diagnostic_episodes']
        fold_names=manifest['oof_folds']
        output.mkdir(parents=True,exist_ok=True)
        with (output/'.phase15.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit('This Phase 1.5 run is already active')
            if verify_complete(output,fingerprint):
                print(f'Phase 1.5 already complete: {output}');return 0
            atomic_json(output/'manifest.json',manifest)
            # Small deterministic contract checks, never train a group model.
            from .selfcheck import run_checks
            tests=run_checks()
            calibration_data=store.tensors(calibration_names);m,s=predict(model,calibration_data,device)
            calibration=calibrate(m,s,calibration_data['rho'].numpy(),calibration_names);del calibration_data
            atomic_json(output/'sigma_calibration.json',calibration)
            audit=Acceptance()
            total=sum(store.protocol['episodes'][name]['frames'] for name in dev_names)
            with tqdm(total=total,desc='DEV frozen observations + group state',unit='frame',dynamic_ncols=True) as progress:
                for name in dev_names:export_episode(store,name,model,device,calibration,manifest['checkpoint_sha'],output,audit,progress,'dev')
            acceptance=dict(dev_all=audit.summarize(),dev_calibration_fit=audit.summarize(calibration_names),dev_diagnostic=audit.summarize(diagnostic_names))
            atomic_json(output/'acceptance.json',clean(acceptance))
            if not args.dev_only:
                jobs=[(str(output/'oof'/f'fold_{i}.pt'),names) for i,names in enumerate(fold_names)]
                devices=['cpu'] if args.device=='cpu' else [f'cuda:{i}' for i in range(min(torch.cuda.device_count(),len(jobs)))]
                if len(devices)==1:fold_worker(str(args.baseline),jobs,train_names,args.oof_epochs,devices[0])
                else:
                    with ProcessPoolExecutor(max_workers=len(devices),mp_context=multiprocessing.get_context('spawn')) as pool:
                        futures=[pool.submit(fold_worker,str(args.baseline),jobs[i::len(devices)],train_names,args.oof_epochs,d) for i,d in enumerate(devices)]
                        for future in futures:future.result()
                del model
                total=sum(store.protocol['episodes'][name]['frames'] for name in train_names)
                with tqdm(total=total,desc='TRAIN OOF observations + group state',unit='frame',dynamic_ncols=True) as progress:
                    for path,names in jobs:
                        head,fold=load_head(path,device)
                        if set(names)&(set(fold['fit_episodes'])|set(fold['calibration']['fit_episode_ids'])):raise ValueError('OOF leakage')
                        for name in names:export_episode(store,name,head,device,fold['calibration'],sha256(path),output,None,progress,'train_oof')
            report_path=report(output,acceptance,calibration,manifest,tests)
            artifacts={str(p.relative_to(output)):sha256(p) for p in output.rglob('*') if p.is_file() and p.name not in ('.phase15.lock','artifacts.json','complete.json')}
            atomic_json(output/'artifacts.json',artifacts)
            atomic_json(output/'complete.json',dict(status='complete',run_fingerprint=fingerprint,artifacts_sha=sha256(output/'artifacts.json')))
            print(f'Phase 1.5 complete: {report_path}',flush=True)
        return 0


if __name__=='__main__':raise SystemExit(main())
