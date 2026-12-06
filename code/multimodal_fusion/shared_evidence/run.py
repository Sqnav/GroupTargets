"""Phase E: organize mixed radar evidence without changing visual estimates."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import json
import multiprocessing
from pathlib import Path
import re
import sys
import numpy as np
from tqdm import tqdm
from ..artifacts import atomic_npz
from ..scripts.common import atomic_json,clean,digest,sha_file
from ..scripts.query_radar import PROJECT,MODULE,episode_name
from ..scripts.radar import RadarVolume
from ..scripts.geometry import verify_same_base
from .regions import extract_regions,validate_config
from .graph import build_shared_evidence,ABLATIONS

SCHEMA='multi_member_shared_radar_evidence_v1'
DIRECTORY=Path(__file__).resolve().parent


def implementation_sha():
    sources={str(p.relative_to(MODULE)):sha_file(p) for p in sorted(DIRECTORY.glob('*.py'))}
    sources.update({name:sha_file(MODULE/name) for name in ('scripts/radar.py','scripts/geometry.py','scripts/common.py','artifacts.py','protocol/calibration.py')})
    return digest(sources)


def read_artifact(path,schema=None):
    path=Path(path);record=json.loads(path.with_suffix('.json').read_text());signature=record.pop('content_sha256')
    if digest(record)!=signature or sha_file(path)!=record['npz_sha256']:
        raise ValueError('Changed upstream query artifact: '+str(path))
    if schema is not None and record.get('schema')!=schema:raise ValueError('Unexpected query schema: '+str(path))
    if record.get('coordinate_frame')!='base_local':raise ValueError('Only base_local queries are supported')
    with np.load(path,allow_pickle=False) as stream:arrays={k:stream[k] for k in stream.files}
    if schema=='visual_ray_radar_queries_v1':
        n=len(arrays['track_ids']);k=len(arrays['depth_offsets_sigma'])
        if len(record['members'])!=n or arrays['features'].shape!=(n,k,24):raise ValueError('Invalid D1 member/feature dimensions')
        for i,row in enumerate(record['members']):
            if row['track_id']!=int(arrays['track_ids'][i]) or row['detection_uid']!=str(arrays['detection_uids'][i]) or len(row['candidates'])!=k:
                raise ValueError('D1 member/array identity mismatch')
    return record,arrays


def _file_receipt(path):
    p=Path(path);stat=p.stat()
    return dict(file=str(p),sha256=sha_file(p),size_bytes=stat.st_size)


def _source_binding(paths,observer_directory,expected_query_binding=None):
    result={}
    for source in paths:
        q=Path(source);record=json.loads(q.with_suffix('.json').read_text())
        for key,value in (expected_query_binding or {}).items():
            if record.get('binding',{}).get(key)!=value:
                raise ValueError('Mixed/stale D1 '+key+'; rerun run_queries.sh to rebuild the selected D1 scope')
        obs=Path(observer_directory)/q.name
        h=Path(record['radar_source']['file']);stat=h.stat()
        result[q.name]=dict(query=_file_receipt(q),query_receipt=_file_receipt(q.with_suffix('.json')),
            observer=_file_receipt(obs),observer_receipt=_file_receipt(obs.with_suffix('.json')),
            radar_expected_sha256=record['radar_source']['sha256'],
            radar_file=str(h),radar_size_bytes=stat.st_size,radar_mtime_ns=stat.st_mtime_ns,
            radar_receipt=_file_receipt(h.with_suffix('.json')))
    return result


def reusable(directory,binding):
    try:
        saved=json.loads((directory/'complete.json').read_text())
        return saved.get('status')=='complete' and saved.get('binding')==clean(binding) and all(
            sha_file(directory/name)==sha for name,sha in saved['artifacts_sha256'].items())
    except (OSError,ValueError,KeyError,TypeError):return False


def process_frame(query,observer,config):
    record,arrays=read_artifact(query,'visual_ray_radar_queries_v1')
    obs_record,obs_arrays=read_artifact(observer,'observer_conditioned_4d_query_v1')
    if (obs_record['episode_id'],obs_record['frame_idx'])!=(record['episode_id'],record['frame_idx']):
        raise ValueError('Member and observer identities differ')
    if obs_record['binding']['radar_source']!=record['radar_source']:
        raise ValueError('Member and observer queries use different radar data')
    if obs_record['binding']['config']!=record['config']:raise ValueError('Observer and member query configurations differ')
    nav=obs_record['navigation']
    if not np.isclose(nav['physical_time_s'],record['physical_time_s'],atol=1e-9,rtol=0):
        raise ValueError('Observer and member physical times differ')
    if len(record['members']) and not np.allclose(arrays['ray_origin'],nav['position_base_local'],atol=1e-5,rtol=0):
        raise ValueError('Observer navigation and visual camera origin differ')
    h=Path(record['radar_source']['file'])
    if sha_file(h)!=record['radar_source']['sha256']:raise ValueError('Radar HDF5 SHA mismatch')
    with RadarVolume(h,record['config']) as volume:
        verify_same_base(record['coordinate_transform'],volume.attrs)
        for key,axis in zip(('range_axis','doppler_axis','u_axis','v_axis'),volume.axes):
            if not np.array_equal(arrays[key],axis):raise ValueError('Query/HDF5 physical axes differ')
        if not np.array_equal(arrays['ae_valid'],volume.ae) or not np.array_equal(arrays['rd_valid'],volume.rd):
            raise ValueError('Query/HDF5 physical masks differ')
        # One native CPU frame is 5 MiB, with worker count bounding memory.
        power=np.asarray(volume.joint[...],np.float32)
        regions=extract_regions(power,volume.axes,volume.rd,volume.ae,config)
    graph=build_shared_evidence(record,arrays,regions,obs_arrays,config)
    stats={**regions.pop('extraction_statistics'),**graph.pop('statistics')}
    ablations=graph.pop('ablation_statistics')
    # Phase F consumes one full representation; no separate context ablations.
    for key in ('candidate_evidence_attention','candidate_null_weight','candidate_evidence_context',
                'member_evidence_context','candidate_auxiliary_attention','ablation_names'):
        graph[key]=graph[key][-1:]
    ablations={'with_background':ablations['with_background']}
    access=graph['member_evidence_access'].astype(np.int32)
    graph['member_shared_evidence_count']=access@access.T
    np.fill_diagonal(graph['member_shared_evidence_count'],0)
    graph['member_shared_evidence_valid']=graph['member_shared_evidence_count']>0
    result={**regions,**graph,
        'candidate_track_ids':arrays['track_ids'],'candidate_detection_uids':arrays['detection_uids'],
        'candidate_indices':np.arange(len(arrays['depth_offsets_sigma']),dtype=np.int32),
        'candidate_depth_m':arrays['candidate_depth_m'],'candidate_position_3d':arrays['candidate_position_3d'],
        'candidate_local_features':arrays['features'],'candidate_local_feature_valid':arrays['feature_valid'],
        'member_ray_origin':arrays['ray_origin'],'member_ray_direction':arrays['ray_direction'],
        'member_depth_mean_m':arrays['depth_mean_m'],'member_depth_std_m':arrays['depth_std_m'],
        'member_relation_context':arrays['relation_context'],'member_relation_context_valid':arrays['relation_context_valid'],
        'candidate_evidence_edge_feature_valid':np.isfinite(graph['candidate_evidence_edges']),
        'candidate_evidence_coordinate_valid':np.isfinite(graph['candidate_evidence_edges'][...,:4]),
        'range_axis':arrays['range_axis'],'doppler_axis':arrays['doppler_axis'],
        'u_axis':arrays['u_axis'],'v_axis':arrays['v_axis'],
        'evidence_token_feature_valid':np.isfinite(regions['evidence_tokens'])}
    metadata=dict(schema=SCHEMA,episode_id=record['episode_id'],frame_idx=record['frame_idx'],
        physical_time_s=record['physical_time_s'],coordinate_frame='base_local',
        statistics=stats,ablation_statistics=ablations,
        observer_support=dict(cpi_valid=obs_record['support'].get('cpi_valid',False),
            support_certified=obs_record['support'].get('support_certified',False),
            source='causal camera optical-center navigation; no independent observer power'),
        input_status=dict(sigma=record['uncertainty'],
            physical_velocity_axis_verified=record['radar_processing'].get('physical_velocity_axis_verified',False),
            exploratory=record['uncertainty'].get('status')!='calibrated' or not record['radar_processing'].get('physical_velocity_axis_verified',False)),
        semantics=dict(GT_used=False,trained_network=False,predictions_modified=False,
            token='mixed-response local region; never a uniquely identified UAV or independent target echo',
            graph='all intersecting candidate-region edges retained; many-to-many, no Hungarian assignment',
            attention='fixed descriptive kernels with explicit null; not calibrated source ownership probabilities',
            candidate_context='token statistics aggregated by fixed weights; no depth selection or position correction',
            member_context='uniform average of valid candidate contexts; no GT-based candidate selection',
            observer='potential geometric support prior, no power subtraction',
            background='retained response-region bins with no candidate/observer coverage, not a measured noise component',
            evidence_limit='global local-peak threshold and region cap; unresolved/discarded power remains accounted for in extraction statistics',
            doppler='unverified axis stores FFT frequency only; candidate Doppler distances masked unless verified AND prior used',
            ablations='one full shared evidence representation; no separate context ablation exports'))
    return result,metadata


def process_episode(job):
    directory=Path(job['destination']);sources=_source_binding(job['queries'],job['observer'],job['expected_query_binding'])
    binding=dict(schema=SCHEMA,implementation_sha256=job['implementation'],config_sha256=digest(job['config']),
        split=job['split'],split_manifest_sha256=job['split_sha256'],sources=sources,
        input_protocol=job['input_protocol'])
    if reusable(directory,binding):
        if job['check_only'] and any(sha_file(source['radar_file'])!=source['radar_expected_sha256'] for source in sources.values()):
            return dict(directory=str(directory),frames=len(job['queries']),missing=len(job['queries']),split=job['split'],window=job['window'])
        return dict(directory=str(directory),frames=len(job['queries']),reused=len(job['queries']),split=job['split'],window=job['window'])
    if job['check_only']:return dict(directory=str(directory),frames=len(job['queries']),missing=len(job['queries']),split=job['split'],window=job['window'])
    directory.mkdir(parents=True,exist_ok=True);artifacts={};rows=[]
    for query in job['queries']:
        q=Path(query);arrays,record=process_frame(q,Path(job['observer'])/q.name,job['config'])
        record.update(split=job['split'],window=job['window'],binding=sources[q.name],
            implementation_sha256=job['implementation'],config_sha256=digest(job['config']))
        target=directory/q.name;atomic_npz(target,arrays);record['npz_sha256']=sha_file(target)
        record['content_sha256']=digest(record);atomic_json(target.with_suffix('.json'),record)
        artifacts[q.name]=record['npz_sha256'];artifacts[target.with_suffix('.json').name]=sha_file(target.with_suffix('.json'))
        rows.append(dict(frame_idx=record['frame_idx'],statistics=record['statistics'],ablation_statistics=record['ablation_statistics'],
            input_status=record['input_status'],file=q.name))
    atomic_json(directory/'frame_metrics.json',dict(frames=rows))
    artifacts['frame_metrics.json']=sha_file(directory/'frame_metrics.json')
    if _source_binding(job['queries'],job['observer'],job['expected_query_binding'])!=sources:raise ValueError('Shared-evidence sources changed during execution')
    atomic_json(directory/'complete.json',dict(status='complete',binding=binding,artifacts_sha256=artifacts))
    return dict(directory=str(directory),frames=len(job['queries']),written=len(job['queries']),split=job['split'],window=job['window'])


def add_arguments(parser):
    parser.add_argument('--shared-output',default=str(PROJECT/'results/joint_processing/shared_evidence'))
    parser.add_argument('--shared-config',default=str(MODULE/'configs/shared_evidence.json'))
    parser.add_argument('--shared-workers',type=int,default=8)
    parser.add_argument('--shared-splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    parser.add_argument('--shared-input-protocol',help='Optional frozen input protocol JSON bound by SHA')
    parser.add_argument('--frozen-input-manifest',help='Verified frozen Phase D input protocol; upstream acceptance stays explicit')
    parser.add_argument('--no-shared-plots',action='store_true')
    return parser


def build_plan(args,config):
    root=Path(args.output).resolve();output=Path(args.shared_output).resolve();observer=Path(args.observer_output).resolve()
    for source in (root,observer):
        if source.is_relative_to(output) or output.is_relative_to(source):raise ValueError('Shared output must be separate from query sources')
    summary=json.loads((root/'summary.json').read_text())
    if summary.get('status')!='complete':raise ValueError('Finish D1 queries before Phase E')
    split_path=Path(args.shared_splits);splits=json.loads(split_path.read_text());split_of={}
    for split,episodes in splits['splits'].items():
        if split not in ('train','validation','dev'):continue
        for episode in episodes:
            if episode in split_of:raise ValueError('Episode assigned to multiple splits')
            split_of[episode]=split
    windows=['rectangular','hann'] if args.window=='both' else [args.window]
    registered=defaultdict(list)
    for relative in summary.get('artifacts',[]):
        match=re.fullmatch(r'(rectangular|hann)/(episode_\d{6})/frame_(\d{5,})\.npz',relative)
        if match and match[1] in windows and match[2] in split_of:
            registered[(match[1],match[2])].append((int(match[3]),str(root/relative)))
    available=sorted({episode for window,episode in registered})
    selected=args.episode or [e for e in available if int(e.split('_')[1])>=args.start]
    if args.count is not None:selected=selected[:args.count]
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(available):raise ValueError('Missing or duplicated selected Phase E episodes')
    protocol_path=args.frozen_input_manifest or args.shared_input_protocol
    code=implementation_sha();protocol=_file_receipt(protocol_path) if protocol_path else None
    if protocol_path:
        manifest=json.loads(Path(protocol_path).read_text());signature=manifest.pop('content_sha256',None)
        if not signature or digest(manifest)!=signature:raise ValueError('Frozen input manifest checksum mismatch')
        frozen_binding=manifest.get('binding',{})
        from ..protocol.calibration import validate_sigma_binding
        validate_sigma_binding(summary,manifest)
        if 'episodes' in frozen_binding and not set(selected)<=set(frozen_binding['episodes']):
            raise ValueError('Frozen input manifest does not cover selected Phase E episodes; rerun the default workflow')
        if frozen_binding.get('split_sha256',sha_file(split_path))!=sha_file(split_path):
            raise ValueError('Frozen input split manifest mismatch')
        if 'd1_implementation_sha256' in frozen_binding and frozen_binding['d1_implementation_sha256']!=summary.get('implementation_sha256'):
            raise ValueError('D1 implementation is stale relative to frozen inputs; rerun run_queries.sh to rebuild D1')
        if 'visual_profile' in frozen_binding and summary.get('visual_profile')!=frozen_binding['visual_profile']:
            raise ValueError('D1/frozen input visual profile mismatch')
        for key in ('query_config_sha256','queries_config_sha256','queryconfig_sha256'):
            base_config={k:v for k,v in summary.get('config',{}).items() if k!='sigma_calibration'}
            if key in frozen_binding and digest(base_config)!=frozen_binding[key]:
                raise ValueError('D1/frozen input query config mismatch')
        protocol['acceptance']=manifest.get('acceptance',{})
    expected_query_binding={}
    if 'implementation_sha256' in summary:expected_query_binding['implementation_sha256']=summary['implementation_sha256']
    if 'config' in summary:expected_query_binding['config_sha256']=digest(summary['config'])
    if 'visual_profile' in summary:expected_query_binding['visual_profile']=summary['visual_profile']
    jobs=[]
    for episode in selected:
        for window in windows:
            if (window,episode) not in registered:raise ValueError('Selected window/episode missing from D1')
            paths=sorted(registered[(window,episode)])
            if args.frame is not None:
                paths=[p for p in paths if p[0] in args.frame]
                if {p[0] for p in paths}!=set(args.frame):raise ValueError('Selected frame missing from D1')
            if not paths:raise ValueError('No selected Phase E frames')
            jobs.append(dict(episode=episode,queries=[p[1] for p in paths],observer=str(observer/window/episode),
                destination=str(output/window/episode),split=split_of[episode],window=window,config=config,
                check_only=args.check_only,implementation=code,split_sha256=sha_file(split_path),input_protocol=protocol,
                expected_query_binding=expected_query_binding))
    scope=dict(episodes=selected,windows=windows,frame_filter=args.frame,
        selected_frame_window_tasks=sum(len(j['queries']) for j in jobs),split_counts={s:sum(split_of[e]==s for e in selected) for s in sorted(set(split_of.values()))})
    binding=dict(implementation_sha256=code,config_sha256=digest(config),query_summary_sha256=sha_file(root/'summary.json'),
        split_manifest_sha256=sha_file(split_path),input_protocol=protocol)
    return jobs,scope,binding


def aggregate(results):
    buckets=defaultdict(list);ablation=defaultdict(lambda:defaultdict(list));exploratory=False
    for result in sorted(results,key=lambda x:x['directory']):
        rows=json.loads((Path(result['directory'])/'frame_metrics.json').read_text())['frames']
        for row in rows:
            for split in ('all',result['split']):
                key=(result['window'],split);buckets[key].append(row['statistics'])
                for name,statistics in row['ablation_statistics'].items():ablation[key][name].append(statistics)
            exploratory|=row['input_status']['exploratory']
    def means(rows):
        keys=sorted({key for row in rows for key in row})
        return {key:float(np.mean([r[key] for r in rows if isinstance(r.get(key),(int,float)) and not isinstance(r.get(key),bool) and np.isfinite(r[key])]))
            if any(isinstance(r.get(key),(int,float)) and not isinstance(r.get(key),bool) and np.isfinite(r[key]) for r in rows) else None for key in keys}
    return dict(schema=SCHEMA,aggregation='frame means within each window/split; window variants are not independent frames',
        exploratory=exploratory,by_window_split={window:{split:dict(frame_count=len(rows),mean=means(rows),
            ablations={name:means(data) for name,data in ablation[(window,split)].items()})
            for (w,split),rows in buckets.items() if w==window} for window in sorted({k[0] for k in buckets})})


def write_report(output,metrics,scope):
    lines=['# Phase E：多成员共享雷达证据建模','',
        f"范围：{len(scope['episodes'])} 段，{scope['selected_frame_window_tasks']} 个帧/窗任务；TRAIN/Validation 沿用现有划分。",'',
        '输入只包括冻结的视觉候选、预测群状态/关系、因果观察机支持和既有 HDF5。未读取 D2 GT 标签；没有训练网络或修改深度、位置、速度。','',
        '本轮属于探索性共享证据表示。σ 未校准或 Doppler 物理轴未通过时会记录限制；未通过的 Doppler 候选距离明确无效。','',
        '|窗|划分|帧数|平均证据节点|候选平均连接数|证据平均成员度|观察机区域交集比例|未解释节点比例|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    def fmt(value):return '—' if value is None else f'{value:.4f}'
    for window,splits in metrics['by_window_split'].items():
        for split,data in splits.items():
            m=data['mean'];lines.append('|'+ '|'.join([window,split,str(data['frame_count']),
                *(fmt(m.get(key)) for key in ('evidence_node_count','candidate_evidence_connectivity','multi_member_evidence_degree','observer_evidence_overlap','unexplained_evidence_ratio'))])+'|')
    lines+=['','节点来自物理有效区域内的局部峰及其原生网格邻域；一个节点可能受到多个成员和相干交叉项共同影响，不代表一架 UAV。',
        '全部有交集的 Candidate–Evidence 边保留。群状态/关系仅调节固定核的上下文权重；不进行一对一分配，不选择最终深度。',
        'Observer 是几何支持先验；没有从混合功率中减去观察机功率。Background 是候选和观察机区域之外的未解释保留响应，不是独立噪声真值。',
        '只导出一套完整共享证据表示，包含成员节点、候选节点及跨成员共享连接；不额外保存上下文对照。Phase F 仅训练 B1/B2。',
        '阈值以下响应及节点上限导致的丢弃范围，在 extraction_statistics 中单独记录。未解释节点比例仅以保留证据节点为分母，不等同于整幅功率的未解释能量比例。',
        '频率/空间 FFT 维度采用周期边界；距离轴不跨边界。均值、能量、局部协方差为混合响应统计，能量按原生 bin 离散求和。',
        '', '输出：每帧 .npz 保存 evidence_tokens、candidate_evidence_edges、member_evidence_context、observer_support_bin_ids、background_evidence、ambiguity_scores 和有效性掩码；同名 .json 保存来源 SHA、输入状态与五项统计。',
        'metrics.json 分 TRAIN/Validation、窗分别汇总；可视化只抽取少量航迹/帧。所有 attention 都是固定描述性权重，不能解读为已校准的目标归属概率。','']
    (output/'SHARED_EVIDENCE_REPORT_CN.md').write_text('\n'.join(lines))


def run(args):
    config=validate_config(json.loads(Path(args.shared_config).read_text()))
    jobs,scope,binding=build_plan(args,config);output=Path(args.shared_output).resolve();lock=None;readers=[];started=False
    if not args.check_only:output.mkdir(parents=True,exist_ok=True)
    try:
        for source in (Path(args.output)/'.queries.lock',Path(args.observer_output)/'.observer.lock'):
            if source.exists():
                handle=source.open('rb');fcntl.flock(handle,fcntl.LOCK_SH|fcntl.LOCK_NB);readers.append(handle)
        if not args.check_only or (output/'.shared.lock').exists():
            lock=(output/'.shared.lock').open('rb' if args.check_only else 'a+b')
            fcntl.flock(lock,(fcntl.LOCK_SH if args.check_only else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        if not args.check_only:atomic_json(output/'summary.json',dict(schema=SCHEMA,status='running',scope=scope));started=True
        print(f"[shared evidence] {len(scope['episodes'])} episodes, {scope['selected_frame_window_tasks']} frame/window tasks; fixed many-to-many graph; no GT or training.",flush=True)
        results=[];reused=missing=0
        with tqdm(total=scope['selected_frame_window_tasks'],desc='Shared radar evidence',unit='frame') as progress:
            if args.shared_workers==1:iterator=map(process_episode,jobs)
            else:
                pool=ProcessPoolExecutor(max_workers=min(args.shared_workers,len(jobs)),mp_context=multiprocessing.get_context('spawn'))
                futures=[pool.submit(process_episode,job) for job in jobs];iterator=(f.result() for f in as_completed(futures))
            try:
                for result in iterator:
                    results.append(result);reused+=result.get('reused',0);missing+=result.get('missing',0)
                    progress.update(result['frames']);progress.set_postfix(reused=reused,missing=missing)
            finally:
                if args.shared_workers!=1:pool.shutdown(wait=True,cancel_futures=True)
        if missing:print(f'[shared evidence] Missing/stale frames: {missing}',flush=True);return 1
        if args.check_only:
            try:
                saved=json.loads((output/'summary.json').read_text())
                okay=saved.get('status')=='complete' and saved.get('scope')==scope and saved.get('binding')==binding
                okay=okay and all(sha_file(output/p)==sha for p,sha in saved['artifacts_sha256'].items())
            except (OSError,ValueError,KeyError,TypeError):okay=False
            print('[shared evidence] '+('Cache verified' if okay else 'Aggregate missing or stale'),flush=True)
            return 0 if okay else 1
        metrics=aggregate(results);atomic_json(output/'metrics.json',metrics);write_report(output,metrics,scope)
        artifacts={name:sha_file(output/name) for name in ('metrics.json','SHARED_EVIDENCE_REPORT_CN.md')}
        if not args.no_shared_plots:
            from .plotting import plot_samples
            for path in plot_samples(output,results,config):artifacts[str(path.relative_to(output))]=sha_file(path)
        if binding['implementation_sha256']!=implementation_sha():raise ValueError('Phase E implementation changed during execution')
        atomic_json(output/'summary.json',dict(schema=SCHEMA,status='complete',scope=scope,binding=binding,config=config,
            artifacts_sha256=artifacts,reused_frames=reused,GT_used=False,trained_network=False,predictions_modified=False,
            exploratory=metrics['exploratory'],physical_independent_frames='rectangular and Hann are two views of the same IQ'))
        print('[shared evidence] Complete: '+str(output/'SHARED_EVIDENCE_REPORT_CN.md'),flush=True);return 0
    except BaseException as error:
        if started:atomic_json(output/'summary.json',dict(schema=SCHEMA,status='failed',scope=scope,error=str(error)))
        raise
    finally:
        if lock is not None:lock.close()
        for reader in readers:reader.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);add_arguments(parser)
    parser.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'))
    parser.add_argument('--observer-output',default=str(PROJECT/'results/joint_processing/observer_queries'))
    parser.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    parser.add_argument('--window',choices=('rectangular','hann','both'),default='both')
    parser.add_argument('--episode',action='append',type=episode_name);parser.add_argument('--frame',action='append',type=int)
    parser.add_argument('--start',type=int,default=1);parser.add_argument('--count',type=int);parser.add_argument('--check-only',action='store_true')
    args,unused=parser.parse_known_args(argv)
    if args.shared_workers<1 or args.start<1 or (args.count is not None and args.count<1):parser.error('workers/start/count must be positive')
    if args.frame is not None and (min(args.frame)<0 or len(set(args.frame))!=len(args.frame)):parser.error('frames must be nonnegative and distinct')
    if any(arg.startswith('--shared-') for arg in unused):parser.error('Unknown shared-evidence argument')
    return run(args)


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError) as error:
        print('[shared evidence] Error: '+str(error),file=sys.stderr,flush=True);raise SystemExit(2)
