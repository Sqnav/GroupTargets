"""Join public V2G modules by detection UID, never by GT or incidental row order."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .common import sha_file


@lru_cache(maxsize=12)
def _index(directory,marker_sha):
    directory=Path(directory)
    if sha_file(directory/'complete.json')!=marker_sha:raise ValueError('V2G changed during query')
    index=json.loads((directory/'complete.json').read_text())
    if index.get('status')!='complete':raise ValueError('V2G module is incomplete')
    return index['artifacts_sha256']


def checked_index(directory):
    directory=Path(directory)
    return _index(str(directory),sha_file(directory/'complete.json'))


def verify_artifact(directory,relative,index):
    path=Path(directory)/relative
    if relative not in index or sha_file(path)!=index[relative]:raise ValueError('Changed V2G artifact: '+str(path))


def profile(root):
    root=Path(root);signatures={};phase=None;localization=None
    for module in ('localization','association','group_state'):
        directory=root/module/'prediction_results/current';manifest=json.loads((directory/'manifest.json').read_text())
        verify_artifact(directory,'manifest.json',checked_index(directory))
        binding=manifest.get('binding',manifest);current=binding['phase_complete_sha256']
        if binding.get('GT_in_predictions') is not False:raise ValueError('V2G must declare GT-free predictions')
        if phase is not None and current!=phase:raise ValueError('V2G modules come from different frozen predictions')
        phase=current;signatures[module]=sha_file(directory/'complete.json')
        if module=='localization':localization=binding
    uncertainty=dict(status='unknown',scale=None)
    source=Path(localization['phase_output'])
    if (source/'manifest.json').is_file() and (source/'complete.json').is_file():
        if sha_file(source/'complete.json')!=phase:raise ValueError('V2G uncertainty provenance differs from public modules')
        uncertainty=json.loads((source/'manifest.json').read_text()).get('calibration',uncertainty)
    return dict(module_complete_sha256=signatures,frozen_predictions_sha256=phase,uncertainty=uncertainty,
        uncertainty_manifest_sha256=sha_file(source/'manifest.json') if (source/'manifest.json').is_file() else None)


def read_episode(root,name):
    root=Path(root);rows={};files={};indices={}
    for module in ('localization','association','group_state'):
        directory=root/module/'prediction_results/current';folder=directory/'predictions'/name;path=folder/'frames.jsonl'
        index=checked_index(directory);verify_artifact(directory,f'predictions/{name}/.episode_complete.json',index)
        receipt=json.loads((folder/'.episode_complete.json').read_text())
        for filename in ('frames.jsonl','coordinate_frame.json'):
            p=folder/filename
            if not p.is_file() and module=='association' and filename=='coordinate_frame.json':continue
            if not p.is_file() and filename=='coordinate_frame.json' and module=='group_state':continue
            if filename not in receipt['files'] or sha_file(p)!=receipt['files'][filename]:raise ValueError('Changed V2G episode artifact: '+str(p))
        lines=list(map(json.loads,path.read_text().splitlines()));rows[module]={r['frame_idx']:r for r in lines}
        if len(rows[module])!=len(lines):raise ValueError('Duplicate V2G frame')
        files[module]=dict(file=str(path),sha256=sha_file(path));indices[module]=receipt
    if not (set(rows['localization'])==set(rows['association'])==set(rows['group_state'])):raise ValueError('V2G frame coverage differs')
    frames=[];coordinate=None
    for fid,loc in sorted(rows['localization'].items()):
        association=rows['association'][fid];group=rows['group_state'][fid]
        for row in (loc,association,group):
            if row['episode_id']!=name or not np.isclose(row['physical_time_s'],loc['physical_time_s'],rtol=0,atol=1e-8):raise ValueError('V2G episode/time mismatch')
        if group['coordinate_frame']!='base_local' or association['coordinate_frame']!='base_local':raise ValueError('Expected base_local V2G')
        coord=Path(loc['coordinate_frame_ref']);current=json.loads(coord.read_text())
        expected_coord=root/'localization/prediction_results/current/predictions'/name/'coordinate_frame.json'
        if coord.resolve()!=expected_coord.resolve():raise ValueError('Coordinate reference points outside the validated V2G episode')
        if current.get('coordinate_frame','base_local')!='base_local':raise ValueError('Unexpected ray coordinate frame')
        if coordinate is None:coordinate=current;files['coordinate']=dict(file=str(coord),sha256=sha_file(coord))
        elif current!=coordinate:raise ValueError('Episode base_local frame changed')
        observations=loc['observations'];associated={r['detection_uid']:r for r in association['members']}
        if len(associated)!=len(association['members']):raise ValueError('Duplicate association detection UID')
        uids=[r['detection_uid'] for r in observations]
        if len(set(uids))!=len(uids) or set(uids)!=set(associated):raise ValueError('V2G member UID mismatch')
        if group['member_detection_uids']!=uids:raise ValueError('Graph/member UID order differs')
        graph_name=group['relations']['file']
        if Path(graph_name).name!=graph_name:raise ValueError('Invalid V2G graph path')
        graph_path=root/'group_state/prediction_results/current/predictions'/name/graph_name
        expected=indices['group_state']['files'].get(graph_path.name)
        if expected is None or sha_file(graph_path)!=expected:raise ValueError('Changed V2G relation artifact')
        with np.load(graph_path,allow_pickle=False) as arrays:
            ids=arrays['track_ids'].tolist();context=arrays['member_relation_context'];valid=arrays['edge_valid'].any(axis=1)
        if ids!=group['member_track_ids'] or len(set(ids))!=len(ids) or context.shape!=(len(uids),14) or not np.isfinite(context).all():raise ValueError('Invalid 14-D relationship contract')
        lomo={r['excluded_track_id']:r for r in group['group']['leave_one_out']}
        if len(lomo)!=len(uids):raise ValueError('Invalid LOMO coverage')
        members=[]
        for i,observation in enumerate(observations):
            a=associated[observation['detection_uid']];tid=observation['track_id']
            if a['track_id']!=tid or ids[i]!=tid or observation['track_uid']!=a['track_uid']:raise ValueError('Track identity mismatch')
            if observation['coordinate_frame']!='base_local':raise ValueError('Expected base_local observation')
            if observation['localization_valid']:
                predicted=np.asarray(observation['ray_origin'])+observation['depth_mean_m']*np.asarray(observation['ray_direction'])
                if not np.allclose(predicted,observation['position_3d'],rtol=0,atol=1e-5):raise ValueError('V2G position does not follow p=o+mu*d')
            if a['velocity_valid']:
                dt=a['velocity_interval_s'];previous=a['previous_observation_time_s']
                if dt is None or previous is None or not np.isfinite(dt) or dt<=0 or not np.isclose(loc['physical_time_s']-previous,dt,rtol=1e-6,atol=1e-8):raise ValueError('Velocity must come from a positive physical history interval')
            peer=lomo[tid]
            if peer['peer_count']>max(len(uids)-1,0):raise ValueError('LOMO includes the queried member')
            members.append(dict(track_id=tid,track_uid=observation['track_uid'],detection_uid=observation['detection_uid'],
                ray_origin=observation['ray_origin'],ray_direction=observation['ray_direction'],
                depth_mean_m=observation['depth_mean_m'],depth_std_m=observation['depth_std_m'],
                localization_valid=observation['localization_valid'],checkpoint_sha=observation['checkpoint_sha'],
                velocity=a['velocity'],velocity_valid=a['velocity_valid'],association_confidence=a['association_confidence'],
                velocity_interval_s=a['velocity_interval_s'],lomo_state=peer,
                relation_context=context[i],relation_context_valid=bool(valid[i])))
        frames.append(dict(episode_id=name,frame_idx=fid,physical_time_s=loc['physical_time_s'],members=members,
            graph_file=str(graph_path),graph_sha256=expected,relation_feature_names=group['relations']['feature_names']))
    return frames,coordinate,files
