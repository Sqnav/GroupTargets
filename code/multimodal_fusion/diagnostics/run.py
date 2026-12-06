"""D2 offline acceptance: consume immutable D1, label, analyze, report."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys

import numpy as np
from tqdm import tqdm
from .vision_geometry import match_boxes
from ..scripts.common import atomic_json,clean,digest,sha_file
from ..scripts.query_radar import PROJECT,episode_name
from ..artifacts import atomic_npz
from .inputs import episode_inputs,label_frame,read_query
from .metrics import Accumulator,analyze_frame,FEATURE_DIRECTIONS,ABSOLUTE_FEATURES
from ..observer.query import navigation_state,ensure_observer_query

SCHEMA='radar_query_diagnostics_v1'
DIRECTORY=Path(__file__).resolve().parent


def config_read(path):
    c=json.loads(Path(path).read_text())
    if not 0<c['match_iou']<=1:raise ValueError('Invalid GT matching IoU')
    for key in ('feature_positive_depth_tolerance_m','depth_tie_atol_m','feature_tie_rtol'):
        if not np.isfinite(c[key]) or c[key]<=0:raise ValueError('Invalid '+key)
    tolerances=c['depth_tolerances_m']
    if not tolerances or any(not np.isfinite(x) or x<=0 for x in tolerances):raise ValueError('Invalid depth tolerances')
    c.setdefault('bootstrap_replicates',1000);c.setdefault('bootstrap_seed',1729);c.setdefault('bootstrap_confidence',.95)
    if type(c['bootstrap_replicates']) is not int or not 1<=c['bootstrap_replicates']<=100000:raise ValueError('Invalid bootstrap replicate count')
    if type(c['bootstrap_seed']) is not int or c['bootstrap_seed']<0:raise ValueError('Invalid bootstrap seed')
    if not 0<c['bootstrap_confidence']<1:raise ValueError('Invalid bootstrap confidence')
    c.setdefault('feature_directions',dict(FEATURE_DIRECTIONS))
    c.setdefault('absolute_value_features',sorted(ABSOLUTE_FEATURES))
    directions=c['feature_directions']
    if not isinstance(directions,dict) or any(name not in FEATURE_DIRECTIONS or type(v) is not int or v not in (-1,0,1) for name,v in directions.items()):raise ValueError('Invalid predeclared feature directions')
    if not isinstance(c['absolute_value_features'],list) or any(name not in FEATURE_DIRECTIONS for name in c['absolute_value_features']):raise ValueError('Invalid fixed feature transforms')
    if not c['ranking_features'] or any(name not in FEATURE_DIRECTIONS for name in c['ranking_features']):raise ValueError('Invalid ranking features')
    return c


def implementation_sha():
    # Report wording and plot styling do not invalidate numerical episode caches.
    sources={name:sha_file(DIRECTORY/name) for name in ('inputs.py','metrics.py','windows.py','vision_geometry.py')}
    sources['episode_worker']=digest(inspect.getsource(process_episode))
    return digest(sources)


def reusable(directory,binding):
    try:
        state=json.loads((directory/'complete.json').read_text())
        if state.get('binding')!=binding:return False
        return all(sha_file(directory/name)==sha for name,sha in state['artifacts_sha256'].items()) and all(
            sha_file(path)==sha for path,sha in state.get('observer_artifacts_sha256',{}).items())
    except (OSError,ValueError,KeyError,TypeError):return False


def process_episode(job):
    try:
        inputs=episode_inputs(job['data'],job['visual'],job['episode'],job['protocol'])
        sources={str(path):sha_file(path) for pair in job['queries'] for path in (Path(pair),Path(pair).with_suffix('.json'))}
        binding=dict(schema=SCHEMA,global_inputs=job['global_inputs'],episode_sources=inputs['sources'],
            query_sources=sources,config=job['config'],radar_summary_sha256=job['radar_summary']['sha256'],
            observer_destination=job['observer_destination'])
        directory=Path(job['destination']);complete=reusable(directory,binding)
        if complete:return dict(frames=len(job['queries']),reused_frames=len(job['queries']),directory=str(directory),split=job['split'],window=job['window'])
        if job['check_only']:return dict(frames=len(job['queries']),missing_frames=len(job['queries']),directory=str(directory),split=job['split'],window=job['window'])
        directory.mkdir(parents=True,exist_ok=True);temporary=directory/f'frames.jsonl.{os.getpid()}.tmp';artifacts={};observer_artifacts={};observer_written=0
        try:
            with temporary.open('w') as stream:
                for query in job['queries']:
                    record,arrays=read_query(query)
                    if record['binding']['radar_summary_sha256']!=job['radar_summary']['sha256']:raise ValueError('D1 radar summary binding differs')
                    if record['episode_id']!=job['episode'] or record['radar_processing']['window']!=job['window']:raise ValueError('D1 episode/window differs')
                    nav=navigation_state(inputs['truth'],record['frame_idx'],inputs['metadata']['frame_interval_s'],record['coordinate_transform'])
                    if len(record['members']) and not np.allclose(arrays['ray_origin'],nav['position_base_local'],atol=1e-5,rtol=0):raise ValueError('Self navigation and D1 camera ray origins differ')
                    observer_record,observer_arrays,observer_reused=ensure_observer_query(record,arrays,nav,job['observer_destination'])
                    observer_written+=int(not observer_reused)
                    observer_file=Path(job['observer_destination'])/f"frame_{record['frame_idx']:05d}.npz"
                    for file in (observer_file,observer_file.with_suffix('.json')):observer_artifacts[str(file)]=sha_file(file)
                    gt,ids,matching,observer=label_frame(record,arrays,inputs,job['radar_summary'],job['config'])
                    frame,matrices=analyze_frame(record,arrays,gt,ids,matching,observer,job['config'],(observer_record,observer_arrays))
                    frame.update(split=job['split'],window=job['window'],query_source=query,
                        query_npz_sha256=record['npz_sha256'],GT_used_for_diagnostics_only=True)
                    filename=f"frame_{record['frame_idx']:05d}.npz";atomic_npz(directory/filename,matrices)
                    artifacts[filename]=sha_file(directory/filename)
                    stream.write(json.dumps(clean(frame),ensure_ascii=False,allow_nan=False)+'\n')
            temporary.replace(directory/'frames.jsonl');artifacts['frames.jsonl']=sha_file(directory/'frames.jsonl')
        finally:temporary.unlink(missing_ok=True)
        atomic_json(directory/'complete.json',dict(status='complete',binding=binding,artifacts_sha256=artifacts,observer_artifacts_sha256=observer_artifacts))
        return dict(frames=len(job['queries']),written_frames=len(job['queries']),observer_written_frames=observer_written,
            directory=str(directory),split=job['split'],window=job['window'])
    except Exception as error:raise ValueError(f"{job['episode']} / {job['window']}: {error}") from error


def build_plan(args,config):
    query_root=Path(args.output).resolve();destination=Path(args.diagnostics_output).resolve()
    data=Path(args.diagnostics_data_root).resolve();visual=Path(args.visual_root).resolve()
    observer_output=Path(args.observer_output).resolve()
    for source in (query_root,data,visual):
        if destination.is_relative_to(source) or source.is_relative_to(destination):raise ValueError('D2 output must be separate from its sources')
        if observer_output.is_relative_to(source) or source.is_relative_to(observer_output):raise ValueError('Observer output must be separate from its sources')
    if destination.is_relative_to(observer_output) or observer_output.is_relative_to(destination):raise ValueError('D2 and observer outputs must be separate')
    protocol=json.loads((data/'protocol.json').read_text());splits=json.loads(Path(args.diagnostics_splits).read_text())
    if splits.get('capture_protocol_sha256')!=sha_file(data/'protocol.json'):raise ValueError('Split manifest belongs to another dataset')
    split_of={}
    for split,episodes in splits['splits'].items():
        for episode in episodes:
            if episode in split_of:raise ValueError('Episode appears in multiple splits')
            split_of[episode]=split
    allowed={name for name,split in split_of.items() if split in ('train','validation','dev')}
    windows=['rectangular','hann'] if args.window=='both' else [args.window]
    summary=json.loads((query_root/'summary.json').read_text())
    if summary.get('status')!='complete':raise ValueError('Finish D1 queries before D2')
    registered=defaultdict(set)
    for relative in summary.get('artifacts',[]):
        match=re.fullmatch(r'(rectangular|hann)/(episode_\d{6})/frame_(\d{5,})\.npz',relative)
        if match:
            window,name,fid=match.groups();registered[(window,name)].add(int(fid))
    available=sorted({name for window,name in registered if window in windows}&allowed)
    episodes=args.episode or [name for name in available if int(name.split('_')[1])>=args.start]
    if args.count is not None:episodes=episodes[:args.count]
    if not episodes or len(set(episodes))!=len(episodes) or not set(episodes)<=set(available):raise ValueError('Missing, duplicate or TEST episodes selected')
    global_inputs=dict(code_sha256=implementation_sha(),protocol_sha256=sha_file(data/'protocol.json'),
        splits_sha256=sha_file(args.diagnostics_splits),gt_matcher_sha256=digest(inspect.getsource(match_boxes)),
        observer_query_sha256=sha_file(DIRECTORY.parent/'observer/query.py'))
    jobs=[];total=0
    for window in windows:
        radar_root=Path(args.radar_rectangular if window=='rectangular' else args.radar_hann)
        radar=json.loads((radar_root/'summary.json').read_text());radar_sha=sha_file(radar_root/'summary.json')
        for name in episodes:
            ids=registered.get((window,name),set());selected=sorted(ids) if args.frame is None else sorted(args.frame)
            if not selected or len(set(selected))!=len(selected) or not set(selected)<=ids:raise ValueError('Missing D1 frames: '+name)
            paths=[str(query_root/window/name/f'frame_{fid:05d}.npz') for fid in selected]
            if any(not Path(path).is_file() or not Path(path).with_suffix('.json').is_file() for path in paths):raise ValueError('Missing D1 artifact: '+name)
            thin_radar=dict(sha256=radar_sha,sources={name:radar['sources'][name]})
            declared=dict(episodes={name:dict(files=protocol['episodes'][name]['files'])})
            jobs.append(dict(episode=name,split=split_of[name],window=window,queries=paths,
                data=str(data),visual=str(visual),destination=str(destination/window/name),protocol=declared,
                observer_destination=str(Path(args.observer_output).resolve()/window/name),
                config=config,global_inputs=global_inputs,radar_summary=thin_radar,check_only=args.check_only))
            total+=len(paths)
    return jobs,dict(episodes=episodes,windows=windows,frame_filter=args.frame,frame_window_tasks=total,
        split_counts={split:sum(split_of[e]==split for e in episodes) for split in sorted({split_of[e] for e in episodes})}),global_inputs


def aggregate(results,config=None):
    accumulators=defaultdict(lambda:Accumulator(config));unique_frames=set();flags=set();calibration=set()
    for result in results:
        with (Path(result['directory'])/'frames.jsonl').open() as source:
            for line in source:
                frame=json.loads(line);key=result['window'];split=result['split']
                accumulators[(key,'all')].add(frame);accumulators[(key,split)].add(frame)
                unique_frames.add((frame['episode_id'],frame['frame_idx']))
                flags.add(frame['physical_velocity_axis_verified']);calibration.add(frame['uncertainty'].get('status','unknown'))
    output={}
    for (window,split),acc in accumulators.items():output.setdefault(window,{})[split]=acc.result()
    return dict(by_window_and_split=output,unique_physical_frames=len(unique_frames),
        uncertainty_status=sorted(calibration),physical_velocity_axis_verified=sorted(flags))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'),help='D1 query directory')
    p.add_argument('--diagnostics-output',default=str(PROJECT/'results/joint_processing/query_diagnostics'))
    p.add_argument('--observer-output',default=str(PROJECT/'results/joint_processing/observer_queries'))
    p.add_argument('--diagnostics-config',default=str(DIRECTORY.parent/'configs/diagnostics.json'))
    p.add_argument('--diagnostics-data-root',default=str(PROJECT/'data'))
    p.add_argument('--diagnostics-splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--radar-rectangular',default=str(PROJECT/'results/BS_echo/radar_spectra'))
    p.add_argument('--radar-hann',default=str(PROJECT/'results/BS_echo/radar_spectra_hann'))
    p.add_argument('--diagnostics-workers',type=int,default=8)
    p.add_argument('--window',choices=('rectangular','hann','both'),default='both')
    p.add_argument('--episode',action='append',type=episode_name);p.add_argument('--frame',action='append',type=int)
    p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int)
    p.add_argument('--check-only',action='store_true');p.add_argument('--no-plots',action='store_true')
    for ignored in ('config','workers','sigma-calibration-file'):p.add_argument('--'+ignored)
    args=p.parse_args(argv)
    if args.diagnostics_workers<1 or args.start<1 or (args.count is not None and args.count<1):p.error('Positive worker/start/count required')
    config=config_read(args.diagnostics_config);jobs,scope,global_inputs=build_plan(args,config)
    destination=Path(args.diagnostics_output);lock=None;reader=None;started=False
    if not args.check_only:destination.mkdir(parents=True,exist_ok=True)
    try:
        source_lock=Path(args.output)/'.queries.lock'
        if source_lock.exists():reader=source_lock.open('rb');fcntl.flock(reader,fcntl.LOCK_SH|fcntl.LOCK_NB)
        if not args.check_only or (destination/'.diagnostics.lock').exists():
            lock=(destination/'.diagnostics.lock').open('rb' if args.check_only else 'a+b')
            fcntl.flock(lock,(fcntl.LOCK_SH if args.check_only else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        if not args.check_only:
            atomic_json(destination/'summary.json',dict(schema=SCHEMA,status='running',scope=scope));started=True
        print(f"[D2] {len(scope['episodes'])} episodes, {scope['frame_window_tasks']} frame/window diagnostics; GT is evaluation-only; observer queries use bounded HDF5 reads; no FFT or training.",flush=True)
        results=[];reused=missing=0
        with tqdm(total=scope['frame_window_tasks'],desc='D2 query diagnostics',unit='frame') as progress:
            if args.diagnostics_workers==1:
                iterator=map(process_episode,jobs)
                for result in iterator:
                    results.append(result);reused+=result.get('reused_frames',0);missing+=result.get('missing_frames',0)
                    progress.update(result['frames']);progress.set_postfix(reused=reused,missing=missing)
            else:
                with ProcessPoolExecutor(max_workers=min(len(jobs),args.diagnostics_workers),mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures=[pool.submit(process_episode,job) for job in jobs]
                    try:
                        for future in as_completed(futures):
                            result=future.result();results.append(result);reused+=result.get('reused_frames',0);missing+=result.get('missing_frames',0)
                            progress.update(result['frames']);progress.set_postfix(reused=reused,missing=missing)
                    except BaseException:
                        for future in futures:future.cancel()
                        raise
        if missing:
            print(f'[D2] {missing} frames missing or stale',flush=True);return 1
        if args.check_only:
            try:
                root_state=json.loads((destination/'summary.json').read_text())
                valid=root_state['status']=='complete' and root_state['scope']==scope and root_state['global_inputs']==global_inputs
                valid=valid and root_state.get('report_implementation_sha256')==sha_file(DIRECTORY/'report.py')
                valid=valid and all(sha_file(destination/name)==sha for name,sha in root_state['artifacts_sha256'].items())
            except (OSError,ValueError,KeyError):valid=False
            if not valid:print('[D2] Aggregate report missing or stale',flush=True);return 1
            print(f'[D2] Verified {reused} frame/window diagnostics',flush=True);return 0
        metrics=aggregate(results,config)
        from .report import write_report
        write_report(destination,metrics,scope,config,results,plots=not args.no_plots)
        if global_inputs['code_sha256']!=implementation_sha():raise ValueError('D2 implementation changed during execution')
        if global_inputs['observer_query_sha256']!=sha_file(DIRECTORY.parent/'observer/query.py'):raise ValueError('Observer implementation changed during execution')
        artifacts={p.name:sha_file(p) for p in destination.iterdir() if p.is_file() and p.name not in ('summary.json','.diagnostics.lock')}
        artifacts.update({str(p.relative_to(destination)):sha_file(p) for p in (destination/'samples').glob('*.png')})
        atomic_json(destination/'summary.json',dict(schema=SCHEMA,status='complete',scope=scope,
            global_inputs=global_inputs,config=config,unique_physical_frames=metrics['unique_physical_frames'],
            report_implementation_sha256=sha_file(DIRECTORY/'report.py'),
            reused_frames=reused,artifacts_sha256=artifacts,GT_used_for_diagnostics_only=True,
            trained_network=False,predictions_modified=False,
            observer_queries_written=sum(r.get('observer_written_frames',0) for r in results)))
        print('[D2] Complete: '+str(destination/'D2_QUERY_DIAGNOSTICS_CN.md'),flush=True)
        return 0
    except BaseException as error:
        if started:atomic_json(destination/'summary.json',dict(schema=SCHEMA,status='failed',scope=scope,error=str(error)))
        raise
    finally:
        if lock is not None:lock.close()
        if reader is not None:reader.close()


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError) as error:
        print('[D2] Error: '+str(error),file=sys.stderr,flush=True);raise SystemExit(2)
