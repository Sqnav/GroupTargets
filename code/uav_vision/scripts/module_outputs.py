"""Four independent result contracts over the existing, frozen visual pipeline.

Export only: never fit a model, read TEST, run a detector, or change predictions.
Historical phase outputs and shared ROI files remain immutable dependencies.
"""
from collections import Counter
from contextlib import ExitStack, nullcontext
import fcntl
from itertools import groupby
import json
from pathlib import Path
import shutil

import numpy as np
from tqdm import tqdm

from uav_vision.scripts.dinov3_detector import sha256
from ..layout import RESULTS,detection_input,source_sha256,result_path,result_references,ID_MAPPING_ROOT,export_source_sha
from .features import atomic_json,digest
from . import observation_links
from .frozen_inference import episode_paths,is_all_episodes

DEFAULT_OUTPUT=RESULTS
MODULES=('detection','localization','association','group_state')
LOCAL_FIELDS=('ray_origin','ray_direction','depth_mean_m','depth_std_raw_m','depth_std_m',
    'position_3d','localization_covariance','localization_valid','coordinate_frame','checkpoint_sha',
    'detector_checkpoint_sha','uncertainty_transverse_model')
ASSOCIATION_FIELDS=('association_confidence','velocity','velocity_valid','previous_observation_time_s','velocity_interval_s')
GRAPH_FIELDS=('track_ids','edge_features','edge_valid','edge_velocity_valid','edge_appearance_valid','attention','member_relation_context')


def reusable_links(phase_output,detection_output=None,links_root=None):
    """Validate the last sidecar against current receipts, without reimporting ROIs."""
    phase_output=result_path(phase_output)
    latest=(Path(links_root) if links_root is not None else ID_MAPPING_ROOT)/phase_output.name/'latest.json'
    if not latest.is_file():return None
    pointer=json.loads(latest.read_text());path=result_path(pointer['file'])
    if not path.is_file() or sha256(path)!=pointer['sha256']:raise ValueError('Identity sidecar checksum mismatch')
    meta=json.loads(path.with_suffix('.json').read_text())
    if meta['sha256']!=pointer['sha256']:raise ValueError('Identity sidecar metadata mismatch')
    if meta['implementation_sha256']!=source_sha256(observation_links.__file__):return None
    if meta['phase_complete_sha256']!=sha256(phase_output/'complete.json'):return None
    from uav_vision.scripts import shared_observations
    if meta['shared_binding']['implementation']!=source_sha256(shared_observations.__file__):return None
    for name,checksum in meta['phase_frame_sha256'].items():
        if not result_path(name).is_file() or sha256(result_path(name))!=checksum:return None
    detection_output=result_path(detection_output) if detection_output else detection_input()
    receipts={}
    with path.open() as stream:
        for line in stream:
            row=json.loads(line)
            expected=detection_output/row['episode_id']/f'frame_{row["frame_idx"]:05d}.json'
            if result_path(row['detection_receipt'])!=expected:return None
            old=receipts.setdefault(str(expected),row['detection_receipt_sha256'])
            if old!=row['detection_receipt_sha256']:raise ValueError('Inconsistent receipt provenance')
    for name,checksum in receipts.items():
        p=Path(name)
        if (sha256(p) if p.is_file() else None)!=checksum:return None
    meta['file']=str(path)
    return meta


def plan(baseline,phase_output,links=None,results_root=DEFAULT_OUTPUT):
    baseline=result_path(baseline);phase_output=result_path(phase_output)
    loss=baseline/'loss_curves.png'
    binding=dict(schema='visual_all_episodes_v3' if is_all_episodes(phase_output) else 'visual_four_modules_v1' if links is not None else 'visual_single_identity_v2',phase_output=str(phase_output),
        phase_complete_sha256=sha256(phase_output/'complete.json'),links_sha256=links['sha256'] if links is not None else None,
        implementation_sha256=export_source_sha(__file__),baseline=str(baseline),
        loss_curves_sha256=sha256(loss) if loss.is_file() else None,
        modules=list(MODULES),radar_input=False,GT_in_predictions=False)
    # A pure directory migration must not create a second copy of the export.
    root=Path(results_root).resolve()/'.workflow'
    for manifest in (root/'current/manifest.json',root/'.pending/manifest.json'):
        if not manifest.is_file():continue
        previous=json.loads(manifest.read_text())
        normalized=dict(previous)
        for key in ('phase_output','baseline'):
            if key in normalized:normalized[key]=str(result_path(normalized[key]))
        if normalized==binding:
            return previous,manifest.parent
    return binding,root/'.pending'


def module_folder(output,module):
    return Path(output).parents[1]/module/'prediction_results'/Path(output).name


def finish_publication(output):
    """Roll forward a journalled publication; safe to retry after any rename."""
    root=output.parent
    journal=root/'.publication.json'
    current=root/'current'
    if output.name!='.pending' and not journal.exists():return output
    if not journal.exists():
        if not all(module_complete(module_folder(output,m)) for m in MODULES):
            raise ValueError('Cannot publish incomplete module results')
        atomic_json(journal,dict(status='publishing'))
    pairs=[(module_folder(root/'.pending',m),module_folder(current,m)) for m in MODULES]
    pairs.append((root/'.pending',current))
    for pending,target in pairs:
        previous=target.with_name('.previous')
        if pending.exists():
            if target.exists():target.rename(previous)
            pending.rename(target)
    for _,target in pairs:
        previous=target.with_name('.previous')
        if previous.exists():shutil.rmtree(previous)
    journal.unlink()
    return current


def episode_complete(folder,key):
    receipt=folder/'.episode_complete.json'
    if not receipt.is_file():return False
    saved=json.loads(receipt.read_text())
    if saved.get('key')!=key:return False
    for name,checksum in saved['files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe episode artifact path')
        path=folder/relative
        if not path.is_file() or sha256(path)!=checksum:return False
    return bool(saved['files']) and 'frames.jsonl' in saved['files']


def check_export_inputs(phase_output,paths):
    """Validate referenced graph/coordinate files, not only files in the manifest."""
    artifacts=json.loads((phase_output/'artifacts.json').read_text())
    if not paths:raise ValueError('Source has no episode predictions')
    for path in paths:
        coordinate=path.parent/'coordinate_frame.json'
        if not coordinate.is_file() or str(coordinate.relative_to(phase_output)) not in artifacts:
            raise ValueError(f'Missing/unregistered coordinate artifact: {coordinate}')
        for line in path.read_text().splitlines():
            frame=json.loads(line);relative=Path(frame['relations']['file'])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe graph reference')
            graph=path.parent/relative
            if not graph.is_file() or str(graph.relative_to(phase_output)) not in artifacts:
                raise ValueError(f'Missing/unregistered graph artifact: {graph}')


def module_complete(folder):
    marker=folder/'complete.json'
    if not marker.is_file():return False
    completed=json.loads(marker.read_text())
    for name,checksum in completed['artifacts_sha256'].items():
        p=Path(name)
        if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe module artifact path')
        if not (folder/p).is_file():return False
        if sha256(folder/p)!=checksum:raise ValueError(f'Module artifact changed: {folder/p}')
    return True


def output_status(baseline,phase_output,detection_output=None,results_root=DEFAULT_OUTPUT):
    if (Path(results_root)/'.workflow/.publication.json').exists():
        return dict(status='pending',reason='publication_needs_recovery',root=str(results_root))
    _,output=plan(baseline,phase_output,None,results_root)
    states={m:'complete' if module_complete(module_folder(output,m)) else 'pending' for m in MODULES}
    return dict(status='complete' if all(s=='complete' for s in states.values()) else 'pending',output=str(output),modules=states)


def direct_observations(frame,source,store):
    """Reference the frozen ROI row directly; no second tracker or ID mapping."""
    from .shared_observations import rows_for
    observation=store.get(source,allow_compute=False)
    if observation is None:raise ValueError('Missing validated ROI cache: '+str(source))
    rows=rows_for(observation);result={};used=set()
    for obs in frame['observations']:
        matches=[r for r in rows if np.allclose(r['bbox_xyxy'],obs['bbox_xyxy'],rtol=0,atol=1e-5)
                 and abs(r['detection_score']-obs['detection_confidence'])<=1e-6]
        if len(matches)!=1 or matches[0]['detection_uid'] in used:raise ValueError('Non-unique shared observation')
        row=matches[0];used.add(row['detection_uid'])
        result[obs['detection_id']]=dict(row,unified_identity=True,track_3d_id=obs['track_id'],
            track_3d_uid=f"{frame['episode_id']}/UAV{obs['track_id']:03d}",track_2d_uid=None,
            association_status='unified',detection_receipt=None,detection_receipt_sha256=None)
    return result


def split_frame(frame,links,coordinate_ref):
    """Explicit field allowlists prevent GT and upstream/downstream state leakage."""
    common={key:frame[key] for key in ('episode_id','frame_idx','physical_time_s')}
    detection=[];localization=[];association=[];uids=[];ids=[]
    expected={r['detection_id'] for r in frame['observations']}
    if set(links)!=expected:raise ValueError('Observation/link row set differs')
    for obs in frame['observations']:
        link=result_references(links[obs['detection_id']])
        if link['track_3d_id']!=obs['track_id']:raise ValueError('Identity sidecar belongs to another track export')
        uid=link['detection_uid'];uids.append(uid);ids.append(obs['track_id'])
        key=dict(detection_uid=uid,detection_id=obs['detection_id'])
        detection.append(dict(key,bbox_xyxy=obs['bbox_xyxy'],detection_confidence=obs['detection_confidence'],roi_feature_ref=link['roi_feature_ref']))
        localization.append(dict(key,**{k:obs[k] for k in LOCAL_FIELDS}))
        association.append(dict(key,track_id=obs['track_id'],track_3d_uid=link['track_3d_uid'],
            track_2d_uid=link['track_2d_uid'],mapping_status=link['association_status'],
            detection_receipt=link['detection_receipt'],detection_receipt_sha256=link['detection_receipt_sha256'],
            **{k:obs[k] for k in ASSOCIATION_FIELDS}))
    for obs,row,local in zip(frame['observations'],association,localization):
        if 'association_method' in obs:
            row.update({k:obs[k] for k in ('association_method','association_status','association_cost','association_cost_gap')})
            local.update(track_id=obs['track_id'],track_uid=obs['track_uid'],track_label=obs['track_label'])
    if all(link.get('unified_identity') for link in links.values()):
        for row in association:
            row['track_uid']=row.pop('track_3d_uid')
            row['track_label']=f"UAV{row['track_id']:03d}"
            for field in ('track_2d_uid','mapping_status','detection_receipt','detection_receipt_sha256'):row.pop(field,None)
    return dict(detection=dict(common,detections=detection),
        localization=dict(common,coordinate_frame_ref=coordinate_ref,observations=localization),
        association=dict(common,coordinate_frame=frame['coordinate_frame'],members=association),
        group_state=dict(common,coordinate_frame=frame['coordinate_frame'],coordinate_frame_ref=coordinate_ref,
            member_detection_uids=uids,member_track_ids=ids,group=frame['group'],relations=dict(frame['relations'])))


def metrics_for(module,acceptance,counts):
    result=dict(counts=dict(counts),evaluation_scope='DEV only; TRAIN OOF export counts are not held-out evaluation scores')
    sections={}
    for split,values in acceptance.items():
        if module=='detection':
            selected={k:values[k] for k in ('gt','box_matched','false_positive_detections','unmatched_gt','frames')}
            selected['precision']=selected['box_matched']/max(selected['box_matched']+selected['false_positive_detections'],1)
            selected['recall']=selected['box_matched']/max(selected['gt'],1)
            selected['scope']='single-frame observations before 2-D temporal filtering'
        elif module=='localization':selected={k:v for k,v in values.items() if k!='group'}
        elif module=='group_state':selected=values['group']
        else:continue
        sections[split]=selected
    result['evaluation']=sections
    if module=='association':result.update(gt_identity_accuracy=None,note='Observation counts are not tracking accuracy; post-hoc identity evaluation is saved in association/visualizations/manifest.json.')
    return result


def export_modules(baseline,phase_output,links=None,results_root=DEFAULT_OUTPUT):
    from .result_integrity import phase_read_lock
    root=Path(results_root).resolve()/'.workflow'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.export.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Four-module export is already running')
        if (root/'.publication.json').exists():finish_publication(root/'.pending')
        with phase_read_lock(phase_output) as source:
            return _export_modules_locked(baseline,source,links,results_root)


def _export_modules_locked(baseline,phase_output,links,results_root):
    from .phase15.pipeline import verify_complete
    phase_output=result_path(phase_output);baseline=result_path(baseline)
    phase_complete=json.loads((phase_output/'complete.json').read_text())
    if not verify_complete(phase_output,phase_complete['run_fingerprint']):raise ValueError('Incomplete source phase')
    paths=episode_paths(phase_output);flat=is_all_episodes(phase_output)
    check_export_inputs(phase_output,paths)
    link_path=result_path(links['file']) if links is not None else None
    if link_path is not None and sha256(link_path)!=links['sha256']:raise ValueError('Identity sidecar changed')
    store=None
    if links is None:
        from .shared_observations import ObservationStore
        config=json.loads((baseline/'run_config.json').read_text())['config']
        store=ObservationStore(config['detector_weights'],confidence=config['confidence'],baseline=baseline)
        data_root=Path(config['data_root'])
    binding,output=plan(baseline,phase_output,links,results_root)
    manifest=output/'manifest.json'
    if output.name=='.pending' and manifest.is_file() and json.loads(manifest.read_text())!=binding:
        for m in MODULES:
            folder=module_folder(output,m)
            if folder.exists():shutil.rmtree(folder)
        shutil.rmtree(output)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.export.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Four-module export is already running')
        needed=[m for m in MODULES if not module_complete(module_folder(output,m))]
        if not needed:
            print(f'[modules] 四个模块的结果已完整，校验后复用：{output}',flush=True)
            output=finish_publication(output)
            return output
        atomic_json(output/'manifest.json',binding)
        for m in needed:
            (module_folder(output,m)/'predictions').mkdir(parents=True,exist_ok=True)
        acceptance=json.loads((phase_output/'acceptance.json').read_text())
        counters={m:Counter() for m in MODULES}
        # Streaming episode join keeps memory bounded even for all TRAIN OOF frames.
        with (link_path.open() if link_path is not None else nullcontext([])) as source:
            groups=iter(groupby((json.loads(line) for line in source),key=lambda r:r['episode_id']))
            current=next(groups,None)
            for path in tqdm(paths,desc='Export detection / localization / association / group',unit='episode',dynamic_ncols=True):
                split=path.parent.parent.name;episode=path.parent.name
                by_frame={}
                if store is not None:
                    source_frames={f['frame_idx']:data_root/episode/f['rgb_path'] for f in
                        (json.loads(line) for line in (data_root/episode/'frames.jsonl').read_text().splitlines())}
                if current is not None and current[0]==episode:
                    for row in current[1]:
                        dest=by_frame.setdefault(row['frame_idx'],{})
                        if row['detection_id'] in dest:raise ValueError('Duplicate identity row')
                        dest[row['detection_id']]=row
                    current=next(groups,None)
                folders={m:module_folder(output,m)/'predictions'/Path(episode if flat else split+'/'+episode) for m in MODULES}
                coord=folders['localization']/'coordinate_frame.json'
                episode_key=digest(dict(binding=binding,source_sha256=sha256(path)))
                pending=[m for m in needed if not episode_complete(folders[m],episode_key)]
                with ExitStack() as stack:
                    streams={}
                    for m in pending:
                        folders[m].mkdir(parents=True,exist_ok=True)
                        streams[m]=stack.enter_context((folders[m]/'frames.jsonl.tmp').open('w'))
                    if 'localization' in pending:shutil.copyfile(path.parent/'coordinate_frame.json',coord)
                    for line in path.read_text().splitlines():
                        frame=json.loads(line);fid=frame['frame_idx'];frame_links=by_frame.pop(fid,{})
                        if store is not None:frame_links=direct_observations(frame,source_frames[fid],store)
                        coordinate_ref=module_folder(output.parent/'current','localization')/'predictions'/Path(episode if flat else split+'/'+episode)/'coordinate_frame.json'
                        pieces=split_frame(frame,frame_links,str(coordinate_ref))
                        n=len(frame['observations'])
                        for m in MODULES:counters[m].update(frames=1,observations=n);counters[m][split+'_frames']+=1
                        for row in pieces['association']['members']:
                            counters['association'][row.get('mapping_status','unified_observations')]+=1
                            counters['association']['velocity_valid']+=int(row['velocity_valid'])
                        counters['group_state']['valid_group_frames']+=int(frame['group']['valid'])
                        counters['group_state']['edges']+=frame['relations']['edge_count']
                        if 'detection' in pending:
                            refs=[o['roi_feature_ref'] for o in pieces['detection']['detections']]
                            if refs:
                                files={r['file'] for r in refs}
                                if len(files)!=1:raise ValueError('A frame references multiple ROI caches')
                                file=Path(next(iter(files)));receipt=json.loads(file.with_suffix('.json').read_text())
                                if sha256(file)!=receipt['sha256']:raise ValueError('Shared ROI cache checksum mismatch')
                                pieces['detection']['source_rgb']=receipt['identity']['source_rgb']
                                with np.load(file,allow_pickle=False) as arrays:
                                    for row in pieces['detection']['detections']:
                                        i=row['roi_feature_ref']['row']
                                        if not np.allclose(arrays['boxes'][i],row['bbox_xyxy'],atol=1e-5,rtol=0):raise ValueError('ROI/box row mismatch')
                            else:pieces['detection']['source_rgb']=None
                        if 'group_state' in pending:
                            filename=f'frame_{fid:05d}.npz';src=path.parent/frame['relations']['file']
                            with np.load(src,allow_pickle=False) as arrays:
                                graph={k:arrays[k] for k in GRAPH_FIELDS}
                                if graph['track_ids'].tolist()!=pieces['group_state']['member_track_ids']:raise ValueError('Graph/member order mismatch')
                            tmp=folders['group_state']/(filename+'.tmp')
                            with tmp.open('wb') as target:np.savez_compressed(target,**graph)
                            tmp.replace(folders['group_state']/filename)
                            pieces['group_state']['relations']['file']=filename
                        for m,stream in streams.items():stream.write(json.dumps(pieces[m],allow_nan=False)+'\n')
                if by_frame:raise ValueError('Unconsumed frame identity rows')
                for m in pending:
                    (folders[m]/'frames.jsonl.tmp').replace(folders[m]/'frames.jsonl')
                    files={p.name:sha256(p) for p in folders[m].iterdir()
                        if p.is_file() and p.name!='.episode_complete.json' and not p.name.endswith('.tmp')}
                    atomic_json(folders[m]/'.episode_complete.json',dict(key=episode_key,files=files))
            if current is not None:raise ValueError('Unconsumed episode identity rows')
        for m in needed:
            folder=module_folder(output,m)
            metrics=metrics_for(m,acceptance,counters[m])
            if flat:metrics['evaluation_scope']='All episodes; operational frozen inference, including training data. Historical held-out evaluation remains in localization/training/metrics.json.'
            atomic_json(folder/'metrics.json',metrics)
            atomic_json(folder/'manifest.json',dict(binding,module=m,counts=dict(counters[m]),
                prediction_layout='predictions/episode_XXXXXX/frames.jsonl' if flat else 'predictions/{dev,train_oof}/episode_XXXXXX/frames.jsonl',
                upstream_modules={'detection':[],'localization':['detection','association'],'association':['detection'],
                    'group_state':['localization','association']}[m]))
            if m=='localization' and binding['loss_curves_sha256']:
                (folder/'visualizations').mkdir(exist_ok=True)
                shutil.copyfile(baseline/'loss_curves.png',folder/'visualizations/loss_curves.png')
            artifacts={str(p.relative_to(folder)):sha256(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='complete.json'}
            atomic_json(folder/'complete.json',dict(status='complete',artifacts_sha256=artifacts))
        atomic_json(output/'complete.json',dict(status='complete',modules={m:sha256(module_folder(output,m)/'complete.json') for m in MODULES}))
        output=finish_publication(output)
        print('[modules] 分模块结果已保存：'+str(output),flush=True)
        for m in MODULES:print('  '+m+': '+str(module_folder(output,m)),flush=True)
        return output
