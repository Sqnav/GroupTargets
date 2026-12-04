"""Recoverable centre correction and explicitly authorized selective recollection.

The original image-preserving path never launches AirSim. A separately frozen
two-episode authorization may replace only those captures; all other image and
RF receipts remain protected before the regular full-batch IQ/FFT stages.
"""
from runtime_layout import directory as _directory
import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

import numpy as np

VERSION='preserve_images_reference_center_batch_v1'
RECOLLECTION_VERSION='selective_reference_center_recollection_v1'
RECOLLECTION_EPISODES=('episode_000065','episode_000669')


def read(path):
    return json.loads(Path(path).read_text())


def write(path,value):
    from generate_echoes import write_json
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    write_json(path,value)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_rows(path,rows):
    from generate_echoes import atomic_text
    atomic_text(Path(path),''.join(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n' for row in rows))


def rows_at(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def link_images(source,destination,rows):
    """Hard links preserve bytes and avoid a second copy of immutable images."""
    from plan_preview_paths import check_real_path
    checked=set()
    for row in rows:
        for key in ('rgb_path','depth_path'):
            relative=Path(row[key])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Image path escapes episode')
            if relative in checked:raise ValueError('Duplicate image path in capture')
            checked.add(relative)
            original=source/relative;target=destination/relative
            check_real_path(original);check_real_path(target)
            if not original.is_file():raise ValueError('Missing captured image: '+str(original))
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():os.link(original,target)
            a,b=original.stat(),target.stat()
            if (a.st_dev,a.st_ino,a.st_size)!=(b.st_dev,b.st_ino,b.st_size):
                raise ValueError('Image reuse is not byte-identical: '+str(target))
    return len(checked)


def _selective_request(job,transaction):
    """Authenticate the explicit exception and every retained success receipt."""
    value=transaction.get('selective_recollection')
    if value is None:return None
    from build_dataset_parallel import batch_digest
    from plan_preview_paths import check_real_path
    required={'version','authorization','authorized_episodes','preserved_ready',
              'transition_path','transition_sha256','devices'}
    if (not isinstance(value,dict) or set(value)!=required or value.get('version')!=RECOLLECTION_VERSION
            or value.get('authorized_episodes')!=list(RECOLLECTION_EPISODES)
            or not isinstance(value.get('authorization'),str) or not value['authorization'].strip()):
        raise ValueError('Invalid selective recollection authorization')
    names=set(transaction['sources'])-set(RECOLLECTION_EPISODES)
    if len(names)!=998 or set(value['preserved_ready'])!=names or set(value['devices'])!=set(RECOLLECTION_EPISODES):
        raise ValueError('Selective recollection must protect exactly the other 998 episodes')
    transition=Path(value['transition_path']);check_real_path(transition)
    if (transition!=job/'source_transitions/selective_recollection_v1/transaction.json'
            or digest(transition)!=value['transition_sha256']):
        raise ValueError('Selective recollection baseline changed')
    baseline=read(transition)
    if (baseline.get('authorized_episodes')!=list(RECOLLECTION_EPISODES)
            or baseline.get('authorization')!=value['authorization']
            or baseline.get('preserved_ready')!=value['preserved_ready']):
        raise ValueError('Selective recollection differs from its frozen baseline')
    for name,sha in value['preserved_ready'].items():
        path=job/name/'rf_ready.json';check_real_path(path)
        if not path.is_file() or digest(path)!=sha:
            raise ValueError('Retained RF receipt changed: '+name)
    for name,device in value['devices'].items():
        if (not isinstance(device,dict) or set(device)!={'index','uuid','pci','adapter'}
                or device['index']!=({'episode_000065':4,'episode_000669':2}[name])
                or type(device['adapter']) is not int or device['adapter']<0
                or not isinstance(device['uuid'],str) or not device['uuid'].startswith('GPU-')):
            raise ValueError('Invalid original selective recollection device: '+name)
        frozen={d['index']:d['uuid'] for d in transaction.get('qualification_devices',[])}
        if frozen.get(device['index'])!=device['uuid']:
            raise ValueError('Selective recollection changed the frozen RF GPU UUID: '+name)
    return dict(value,request_sha256=batch_digest(value))


def _recollection_state(job,name):
    path=job/name/'selective_recollection/state.json'
    return path,read(path) if path.exists() else None


def _recollection_ready(job,name):
    path,state=_recollection_state(job,name)
    if state is None or state.get('status')!='complete':return False
    if (state.get('version')!=RECOLLECTION_VERSION or state.get('episode')!=name
            or not rf_ready(job,name) or digest(job/name/'rf_ready.json')!=state.get('installed_ready_sha256')):
        raise ValueError('Selective recollection installed artifacts changed: '+name)
    return True


def _recollection_command(root,command,environment,log,progress,**status):
    """Run only this child and retain program/RPC errors as errors."""
    from build_dataset import stop_child
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab') as output:
        child=subprocess.Popen(command,cwd=root,env=environment,stdin=subprocess.DEVNULL,
            stdout=output,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+dict(plan=7200,capture=1200,validate=600,actual_rf=7200)[status['phase']]
            while child.poll() is None:
                if time.monotonic()>=deadline:
                    raise subprocess.TimeoutExpired(command,dict(plan=7200,capture=1200,validate=600,actual_rf=7200)[status['phase']])
                progress(stage='reference_center_selective_recollection',
                    selective_recollection_progress=dict(status,child_pid=child.pid))
                time.sleep(1.)
            output.write((json.dumps(dict(stage=status['phase'],returncode=child.returncode,
                finished_unix=time.time()))+'\n').encode());output.flush()
            return child.returncode
        except BaseException as error:
            output.write((json.dumps(dict(stage=status['phase'],error_type=type(error).__name__,
                error=str(error),finished_unix=time.time()))+'\n').encode());output.flush()
            raise
        finally:stop_child(child)


def _recollection_environment(root,device):
    worker='gpu'+str(device['index']);settings=root/'configs/workers'/worker/'airsim_settings.json'
    expected=read(root/'configs/airsim_settings.json');expected['ApiServerPort']=42120+device['index']
    if settings.exists():
        if read(settings)!=expected:raise ValueError('Original isolated capture settings changed: '+worker)
    else:write(settings,expected)
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTHONDONTWRITEBYTECODE='1',CGT_WORKER_ID=worker,CGT_GPU=str(device['index']),
        CGT_GPU_UUID=device['uuid'],CGT_GPU_PCI=device['pci'],CGT_GRAPHICS_ADAPTER=str(device['adapter']),
        CUDA_VISIBLE_DEVICES=device['uuid'],CGT_COMPUTE_DEVICE='cuda:0')
    return environment


def _recollection_install(job,name,state_path,state):
    """Journal each rename; the native ready receipt is published last."""
    from plan_preview_paths import check_real_path
    generation=Path(state.get('installation_root',state['generation_root']));record=generation/'record';archive=state_path.parent/'archive'
    if 'install_moves' not in state:
        pairs=[(job/'staging/plans'/(name+'.json'),archive/'preserved_plan.json'),
               (job/'staging/data'/name,archive/'preserved_data'),
               (job/name/'staging_ready.json',archive/'staging_ready.json'),
               (generation/'plans'/(name+'.json'),job/'staging/plans'/(name+'.json')),
               (generation/'data'/name,job/'staging/data'/name),
               (record/'echo_config.json',job/name/'echo_config.json'),
               (record/'rf_acceptance.json',job/name/'rf_acceptance.json')]
        moves=[];earlier_sources=set()
        for source,destination in pairs:
            check_real_path(source);check_real_path(destination)
            if destination.exists() and destination not in earlier_sources:
                raise ValueError('Unjournaled selective recollection destination: '+str(destination))
            st=source.stat();moves.append(dict(source=str(source),destination=str(destination),device=st.st_dev,inode=st.st_ino,committed=False))
            earlier_sources.add(source)
        state.update(status='installing',install_moves=moves,ready=read(record/'rf_ready.json'));write(state_path,state)
    for move in state['install_moves']:
        source=Path(move['source']);destination=Path(move['destination']);check_real_path(source);check_real_path(destination)
        if move['committed']:
            st=destination.stat()
            if (st.st_dev,st.st_ino)!=(move['device'],move['inode']):raise ValueError('Committed selective archive changed')
            continue
        if source.exists() and destination.exists():raise ValueError('Ambiguous selective recollection rename')
        current=source if source.exists() else destination
        st=current.stat()
        if (st.st_dev,st.st_ino)!=(move['device'],move['inode']):raise ValueError('Selective recollection rename identity changed')
        if source.exists():destination.parent.mkdir(parents=True,exist_ok=True);source.rename(destination)
        move['committed']=True;write(state_path,state)
    receipt=job/name/'rf_ready.json'
    if receipt.exists() and read(receipt)!=state['ready']:raise ValueError('Selective ready receipt changed during install')
    if not receipt.exists():write(receipt,state['ready'])
    if not rf_ready(job,name):raise ValueError('Incomplete selective recollection installation')
    state.update(status='complete',installed_ready_sha256=digest(receipt),finished_unix=time.time());write(state_path,state)


def _recollection_native_metadata(root,job,name,generation,state):
    """Mark a genuinely new capture, preserving the exact plan used at capture."""
    from uav_assets import correction_from_metadata,reference_from_metadata,validate_reference_frame
    plan_path=generation/'plans'/(name+'.json');folder=generation/'data'/name
    current_plan=read(plan_path);current_meta=read(folder/'metadata.json');rows=rows_at(folder/'frames.jsonl')
    evidence=generation/'record/original_capture_plan.json'
    raw_metadata=generation/'record/original_capture_metadata.json'
    raw_frames=generation/'record/original_capture_frames.jsonl'
    identity_path=generation/'record/native_capture_identity.json'
    identity=read(identity_path) if identity_path.exists() else None
    if identity is not None:
        expected=dict(version=RECOLLECTION_VERSION,episode=name,generation=state['generation'],
            request_sha256=state['request_sha256'],plan_sha256=digest(evidence),
            metadata_sha256=digest(raw_metadata),frames_sha256=digest(raw_frames))
        if identity!=expected or digest(folder/'frames.jsonl')!=identity['frames_sha256']:
            raise ValueError('Native capture evidence changed during metadata recovery')
        plan=read(evidence);meta=read(raw_metadata)
    else:
        plan=copy.deepcopy(current_plan);meta=copy.deepcopy(current_meta)
    if (plan['metadata'].get('seed')!=state['scenario']['seed']
            or plan['metadata'].get('scenario_spec')!=state['scenario']['scenario_spec']
            or meta.get('planner_metadata')!=plan['metadata'] or meta.get('status')!='complete'
            or len(rows)!=len(plan['frames'])):
        raise ValueError('Native recollection differs from its frozen plan: '+name)
    if correction_from_metadata(meta) is not None or correction_from_metadata(plan['metadata']) is not None:
        raise ValueError('A newly captured episode cannot claim preserved images')
    for document in (meta,plan['metadata']):
        if document.get('reference_center_legacy_evidence') is not None:
            raise ValueError('Native recollection inherited legacy correction evidence')
        if (document.get('target_orientation_source')=='frozen_plan_command_not_measured'
                or document.get('motion_reference')=='legacy_actor_origin'):
            raise ValueError('Native recollection inherited an unmeasured legacy reference')
    if reference_from_metadata(meta)!=state['scenario']['scenario_spec']['target_reference']:
        raise ValueError('Native recollection reference changed')
    for row in rows:
        validate_reference_frame(meta,row)
        if row['group'].get('orientation_source')=='frozen_plan_command_not_measured':
            raise ValueError('Native recollection must use measured target orientations')
    if identity is None:
        if plan['metadata'].get('reference_center_recollection') is not None or meta.get('reference_center_recollection') is not None:
            raise ValueError('Native metadata enrichment has no authenticated original capture identity')
        for source,target in ((plan_path,evidence),(folder/'metadata.json',raw_metadata),(folder/'frames.jsonl',raw_frames)):
            if target.exists():
                if digest(source)!=digest(target):raise ValueError('Partial native capture evidence changed')
            else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        identity=dict(version=RECOLLECTION_VERSION,episode=name,generation=state['generation'],
            request_sha256=state['request_sha256'],plan_sha256=digest(evidence),
            metadata_sha256=digest(raw_metadata),frames_sha256=digest(raw_frames))
        write(identity_path,identity)
    marker=dict(version=RECOLLECTION_VERSION,generation=state['generation'],episode=name,
        authorization_request_sha256=state['request_sha256'],image_policy='new_rgb_and_depth',
        motion_reference='geometric_center',original_capture_plan_path=str(plan_path),
        original_capture_plan_sha256=digest(evidence),original_capture_plan_evidence_path=str(evidence))
    plan['metadata']['reference_center_recollection']=copy.deepcopy(marker)
    meta.update(reference_center_recollection=copy.deepcopy(marker),plan_file=str(_directory(root,'plans')/(name+'.json')),
        original_capture_plan_path=str(plan_path),original_capture_plan_sha256=digest(evidence),
        original_capture_plan_evidence_path=str(evidence),planner_metadata=copy.deepcopy(plan['metadata']))
    # Only the exact raw pair or this exact deterministic enrichment is legal.
    # This closes the plan-write/metadata-write interruption without accepting
    # unrelated planner/capture disagreements.
    if (current_plan not in (read(evidence),plan) or current_meta not in (read(raw_metadata),meta)):
        raise ValueError('Native metadata recovery found an unexpected plan/capture change')
    write(plan_path,plan);write(folder/'metadata.json',meta)
    return plan,meta,rows


def _recollection_rebuild_context(name,state,generation,config):
    """Use genuine accepted-plan/actual-capture failures, never fake receipts."""
    from group_planner import (rebuild_context_digest,rebuild_geometry_digest,rebuild_station_digest,
        rebuild_pose_policy,rebuild_rf_instrument_identity,load_rebuild_context)
    from echo_config_compat import config_identity
    rejected=[]
    for old in state.get('failed_generations',[]):
        previous=Path(old['root']);plan_path=previous/'record/original_capture_plan.json'
        plan=read(plan_path);data=previous/'data'/name;failure=previous/'record/actual_rf_failure.json'
        accepted=previous/'record/accepted_planning_report.json'
        if digest(failure)!=old['failure_sha256'] or any(digest(path)!=sha for path,sha in old['artifacts_sha256'].items()):
            raise ValueError('Failed native capture evidence changed')
        rejected.append(dict(plan_path=str(plan_path),plan_sha256=digest(plan_path),
            geometry_sha256=rebuild_geometry_digest(plan),station_sha256=rebuild_station_digest(plan['metadata']['radar_station']),
            actual_frames_path=str(data/'frames.jsonl'),actual_frames_sha256=digest(data/'frames.jsonl'),
            actual_metadata_path=str(data/'metadata.json'),actual_metadata_sha256=digest(data/'metadata.json'),
            previous_checkpoint_report_path=str(accepted),previous_checkpoint_report_sha256=digest(accepted),
            failure_evidence=[dict(stage='echo',kind='new_actual_capture_rf_preflight',path=str(failure),
                sha256=digest(failure),failed_frames=read(failure)['failed_frames'])]))
    if not rejected:return None
    context=dict(version='failed_episode_rebuild_v1',episode=name,generation_id=state['generation'],
        parent_generation_id=state['generation']-1,seed=state['scenario']['seed'],scenario_spec=state['scenario']['scenario_spec'],
        compute_gpu_uuid=state['device']['uuid'],capture_gpu_uuid=state['device']['uuid'],repair_policy=rebuild_pose_policy(),
        search_config_identity=config_identity(config,name),rf_instrument_identity=rebuild_rf_instrument_identity(config),
        rejected_candidates=rejected,evidence_origin='selective_recollection_actual_rf_preflight; no Builder echo receipt asserted')
    context['context_sha256']=rebuild_context_digest(context);path=generation/'record/rebuild_context.json'
    if path.exists() and read(path)!=context:raise ValueError('Selective rebuild context changed')
    if not path.exists():write(path,context)
    load_rebuild_context(path,episode=name,seed=state['scenario']['seed'])
    return path


def _recollection_scenario(root,name,transaction):
    """Derive the native frozen spec independently of mutable retry state."""
    from uav_assets import _asset_reference,required_radius
    path=_directory(root,'plans')/(name+'.json');source=transaction['sources'][name]
    if digest(path)!=source['files']['plan']['sha256']:raise ValueError('Original selective scenario source changed')
    metadata=read(path)['metadata'];spec=copy.deepcopy(metadata['scenario_spec'])
    if metadata['seed']!=source['seed'] or spec.get('target_reference') is not None:
        raise ValueError('Selective source is not the original legacy frozen scenario')
    reference=_asset_reference(spec['group_asset_id'],spec['target_scale_multiplier'])
    if required_radius(spec['member_asset_ids'],spec['target_scale_multiplier'],reference=reference)+.10>spec['target_bounding_radius_m']+1e-12:
        raise ValueError('Selective reference exceeds the original frozen envelope')
    spec['target_reference']=reference
    return dict(episode=name,seed=source['seed'],scenario_spec=spec)


def _recollection_qualification_copy(generation,name,state_path,state):
    """Keep native capture input immutable across interrupted RF enrichment."""
    qualified=generation/'qualified'
    if state.get('partial_qualification_move'):
        move=state['partial_qualification_move'];source=Path(move['source']);destination=Path(move['destination'])
        if source.exists() and destination.exists():raise ValueError('Ambiguous partial qualification archive')
        current=source if source.exists() else destination;st=current.stat()
        if (st.st_dev,st.st_ino)!=(move['device'],move['inode']):raise ValueError('Partial qualification identity changed')
        if source.exists():source.rename(destination)
        state.setdefault('qualification_archives',[]).append(move);state.pop('partial_qualification_move');write(state_path,state)
    if qualified.exists():
        destination=generation/'record'/('interrupted_qualification_'+str(time.time_ns()));st=qualified.stat()
        state['partial_qualification_move']=dict(source=str(qualified),destination=str(destination),device=st.st_dev,inode=st.st_ino)
        write(state_path,state)
        return _recollection_qualification_copy(generation,name,state_path,state)
    native=generation/'data'/name;destination=qualified/'data'/name
    for source,target in ((generation/'plans'/(name+'.json'),qualified/'plans'/(name+'.json')),
            (native/'metadata.json',destination/'metadata.json'),(native/'frames.jsonl',destination/'frames.jsonl'),
            (generation/'record/echo_config.json',qualified/'record/echo_config.json')):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    link_images(native,destination,rows_at(native/'frames.jsonl'))
    state['installation_root']=str(qualified);write(state_path,state)
    return qualified


def _recollection_plan(root,job,name,state_path,state,generation,args,environment,progress):
    from group_planner import rebuild_rf_instrument_identity
    from planning_guidance import load_attempt_checkpoint
    from plan_validation import validate_plan
    plan_path=generation/'plans'/(name+'.json');config_path=generation/'record/echo_config.json'
    source=read(job/name/'source_echo_config.json');source['stations']={}
    original=read(job/name/'source_echo_config.json')['stations'][name]
    source['station_defaults']=dict(position_ned_m=None,heading_deg=0.,auto_margin_m=original['auto_margin_m'],auto_height_m=original['auto_height_m'])
    if not config_path.exists():write(config_path,source)
    if rebuild_rf_instrument_identity(read(config_path))!=rebuild_rf_instrument_identity(source):
        raise ValueError('Selective planning changed frozen RF/noise settings')
    frozen=generation/'record/frozen_scenario.json'
    if frozen.exists() and read(frozen)!=state['scenario']:raise ValueError('Selective frozen scenario changed')
    if not frozen.exists():write(frozen,state['scenario'])
    context=_recollection_rebuild_context(name,state,generation,source)
    while not plan_path.exists():
        previous=None;checkpoint=None
        for candidate in (state.get('planning_report'),state.get('previous_planning_report')):
            if candidate and Path(candidate).exists() and read(candidate).get('planning_checkpoint') is not None:
                previous=Path(candidate);checkpoint=load_attempt_checkpoint(previous);break
        offset=checkpoint['candidate_offset'] if checkpoint else 0
        attempts=max(10000,(checkpoint['next_attempt'] if checkpoint else 0)+10000)
        round_number=state.get('planning_round',0)+1;report_path=generation/'record'/f'joint_round_{round_number:04d}.json'
        command=[sys.executable,'-u',str(root/'scripts/group_planner.py'),'--start',str(int(name[8:])),
            '--count','1','--seed',str(state['scenario']['seed']-int(name[8:])+1),'--output-dir',str(generation/'plans'),
            '--echo-config',str(config_path),'--frozen-scenario',str(frozen),'--joint-report',str(report_path),
            '--attempts',str(attempts),'--radar-candidates','8','--station-candidates',str(args.station_candidates),
            '--station-refinements',str(args.station_refinements),'--no-plots','--no-progress']
        if checkpoint:command.extend(['--resume-attempts',str(previous),'--radar-candidate-offset',str(offset)])
        if context is not None:command.extend(['--rebuild-context',str(context)])
        state.update(status='planning',planning_round=round_number,planning_report=str(report_path),
            previous_planning_report=str(previous) if previous is not None else None,command=command)
        write(state_path,state)
        code=_recollection_command(root,command,environment,generation/'record/planning.log',progress,
            episode=name,generation=state['generation'],phase='plan',round=round_number)
        result=read(report_path) if report_path.exists() else {}
        if code:
            if result.get('status') not in ('geometry_exhausted','budget_exhausted'):
                raise RuntimeError('Selective planner program failure: '+str(report_path))
            if result.get('planning_checkpoint') is None:
                raise ValueError('Bounded selective planner failure has no compatible checkpoint')
            continue
        if not plan_path.exists() or result.get('status')!='accepted':
            raise RuntimeError('Selective planner returned without an accepted frozen plan')
    plan=read(plan_path);validate_plan(plan)
    if plan['metadata']['seed']!=state['scenario']['seed'] or plan['metadata']['scenario_spec']!=state['scenario']['scenario_spec']:
        raise ValueError('Selective planner changed frozen seed/scenario')
    accepted=generation/'record/accepted_planning_report.json'
    if not accepted.exists():
        if not state.get('planning_report') or read(state['planning_report']).get('status')!='accepted':
            raise ValueError('Selective accepted plan has no original planning report')
        shutil.copyfile(state['planning_report'],accepted)
    return config_path


def _prepare_selective_recollection(root,job,transaction,args,progress):
    """Complete authorized native captures before the fixed-capture RF workers."""
    request=_selective_request(job,transaction)
    if request is None:return
    _verify_sources(root,Path(transaction['source_job']),transaction)
    from build_dataset_parallel import discover_gpus
    from plan_preview_paths import check_real_path
    from observer_detectability import trajectory_from_frames
    from joint_station_search import _qualify_reference_prior
    from plan_validation import observer_detectability_policy
    available={d['index']:d for d in discover_gpus([2,4])}
    for name,device in request['devices'].items():
        if any(available[device['index']].get(k)!=v for k,v in device.items()):
            raise ValueError('Original selective recollection GPU mapping changed: '+name)
    # Authenticate all retained artifact chains and both original staged specs
    # before launching any new planner or scene.
    for name in request['preserved_ready']:
        if not rf_ready(job,name):raise ValueError('Retained RF artifacts changed: '+name)
    for name in RECOLLECTION_EPISODES:
        state_path,state=_recollection_state(job,name)
        scenario=_recollection_scenario(root,name,transaction)
        if state is None:
            if not _stage_ready(job,name) or (job/name/'rf_ready.json').exists():
                raise ValueError('Selective recollection requires its original unqualified staging: '+name)
            plan=read(job/'staging/plans'/(name+'.json'))
            if plan['metadata']['seed']!=scenario['seed'] or plan['metadata']['scenario_spec']!=scenario['scenario_spec']:
                raise ValueError('Selective staged scenario differs from the original frozen source')
            state=dict(version=RECOLLECTION_VERSION,episode=name,request_sha256=request['request_sha256'],
                device=request['devices'][name],scenario=scenario,generation=1,status='initialized',failed_generations=[])
            write(state_path,state)
        elif state.get('version')!=RECOLLECTION_VERSION or state.get('request_sha256')!=request['request_sha256'] or state.get('device')!=request['devices'][name]:
            raise ValueError('Selective recollection state differs from its authorization')
        if state['scenario']!=scenario:raise ValueError('Selective retry state changed the original frozen scenario')
    for name in RECOLLECTION_EPISODES:
        state_path,state=_recollection_state(job,name)
        if state['status']=='complete':
            if not _recollection_ready(job,name):raise ValueError('Missing selective completion')
            continue
        with (state_path.parent/'process.lock').open('a+') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            environment=_recollection_environment(root,state['device'])
            while state['status']!='complete':
                _selective_request(job,transaction)
                if state['status'] in ('qualified','installing'):
                    _recollection_install(job,name,state_path,state);continue
                generation=state_path.parent/'generations'/f"generation_{state['generation']:04d}"
                check_real_path(generation);generation.mkdir(parents=True,exist_ok=True)
                state['generation_root']=str(generation);write(state_path,state)
                config_path=_recollection_plan(root,job,name,state_path,state,generation,args,environment,progress)
                data=generation/'data'/name
                if state.get('partial_capture_move'):
                    move=state['partial_capture_move'];source=Path(move['source']);destination=Path(move['destination'])
                    if source.exists() and destination.exists():raise ValueError('Ambiguous interrupted native capture archive')
                    current=source if source.exists() else destination;st=current.stat()
                    if (st.st_dev,st.st_ino)!=(move['device'],move['inode']):raise ValueError('Interrupted native capture archive changed')
                    if source.exists():source.rename(destination)
                    state.pop('partial_capture_move');write(state_path,state)
                if not (data/'metadata.json').exists() or read(data/'metadata.json').get('status')!='complete':
                    if data.exists():
                        # Only this generation's own interrupted capture is moved.
                        archive=generation/'record'/('interrupted_capture_'+str(time.time_ns()))
                        st=data.stat();state['partial_capture_move']=dict(source=str(data),destination=str(archive),device=st.st_dev,inode=st.st_ino);write(state_path,state)
                        data.rename(archive);state.pop('partial_capture_move');write(state_path,state)
                    capture_environment=dict(environment,CGT_COMPUTE_DEVICE='cpu')
                    command=[sys.executable,'-u',str(root/'scripts/run_batch.py'),'--root',str(root),
                        '--start',str(int(name[8:])),'--count','1','--plan-dir',str(generation/'plans'),
                        '--data-dir',str(generation/'data'),'--launch-scene','--port',str(42120+state['device']['index']),
                        '--image-rpc-mode',getattr(args,'image_rpc_mode','paired'),
                        '--render-max-fps',str(getattr(args,'render_max_fps',120.)),'--no-progress']
                    state.update(status='capturing',capture_command=command);write(state_path,state)
                    code=_recollection_command(root,command,capture_environment,generation/'record/capture.log',progress,
                        episode=name,generation=state['generation'],phase='capture')
                    if code:raise RuntimeError('Selective capture/RPC process failed; evidence retained: '+str(generation))
                plan,meta,rows=_recollection_native_metadata(root,job,name,generation,state)
                trajectory=trajectory_from_frames(rows,name=name,source='actual');trajectory['target_reference']=meta['target_reference']
                config=read(config_path);site=plan['metadata']['radar_station']
                # A subprocess is required: RF contexts mutate module state and
                # environment, and must retain the original physical GPU UUID.
                rf_request=generation/'record/actual_rf_request.json'
                snapshots={}
                for key,path in dict(config=config_path,metadata=data/'metadata.json',frames=data/'frames.jsonl').items():
                    snapshot=generation/'record'/('actual_rf_input_'+key+('.jsonl' if key=='frames' else '.json'))
                    # Requalification after an interrupted apply uses the same
                    # frozen pose input, even if output metadata was enriched.
                    if not snapshot.exists():shutil.copyfile(path,snapshot)
                    snapshots[key]=str(snapshot)
                write(rf_request,dict(snapshots,episode=name,station=site,expected_gpu_uuid=state['device']['uuid'],
                    output=str(generation/'record/actual_rf_result.json')))
                command=[sys.executable,'-u',str(Path(__file__).resolve()),'--selective-actual-rf',str(rf_request)]
                state.update(status='actual_rf',actual_rf_command=command);write(state_path,state)
                code=_recollection_command(root,command,environment,generation/'record/actual_rf.log',progress,
                    episode=name,generation=state['generation'],phase='actual_rf')
                if code:raise RuntimeError('Selective actual RF program failure: '+str(generation))
                result=read(generation/'record/actual_rf_result.json')
                if not result['passed']:
                    failure=generation/'record/actual_rf_failure.json';write(failure,result)
                    if not result['failed_frames']:
                        raise RuntimeError('Whole-trajectory RF rejection has no exact failed frame; '
                            'the existing rebuild evidence contract cannot represent it: '+str(failure))
                    protected=[generation/'record/original_capture_plan.json',data/'metadata.json',data/'frames.jsonl',
                        generation/'record/accepted_planning_report.json',*map(Path,result['input_snapshots'].values())]
                    state.setdefault('failed_generations',[]).append(dict(root=str(generation),failure_sha256=digest(failure),
                        artifacts_sha256={str(path):digest(path) for path in protected}))
                    state.update(generation=state['generation']+1,status='initialized')
                    for key in ('planning_round','planning_report','previous_planning_report'):state.pop(key,None)
                    write(state_path,state);continue
                qualified=_recollection_qualification_copy(generation,name,state_path,state)
                _apply_rf(qualified/'data'/name,job,name,read(config_path),result,output_root=qualified,record_dir=qualified/'record')
                command=[sys.executable,'-u',str(root/'scripts/validate_dataset.py'),'--data-dir',str(qualified/'data'),
                    '--episode',name,'--report-dir',str(qualified/'record/validation'),'--no-progress','--no-preview']
                code=_recollection_command(root,command,environment,generation/'record/validate.log',progress,
                    episode=name,generation=state['generation'],phase='validate')
                validation=qualified/'record/validation/dataset_validation.json'
                if code or not validation.is_file() or not read(validation).get('passed'):
                    raise RuntimeError('Native capture image/label validation failed: '+str(generation))
                state.update(status='qualified',validation_sha256=digest(validation));write(state_path,state)
                _selective_request(job,transaction)
                _recollection_install(job,name,state_path,state)


def _selective_actual_rf(request_path):
    from observer_detectability import trajectory_from_frames
    from plan_validation import observer_detectability_policy
    from joint_station_search import _qualify_reference_prior
    request=read(request_path);meta=read(request['metadata']);rows=rows_at(request['frames']);config=read(request['config'])
    from echo_acceleration import compute_device_manifest
    backend=compute_device_manifest()
    if str(backend.get('gpu_uuid','')).removeprefix('GPU-')!=request['expected_gpu_uuid'].removeprefix('GPU-'):
        raise ValueError('Selective actual RF requires its original physical GPU UUID')
    trajectory=trajectory_from_frames(rows,name=request['episode'],source='actual');trajectory['target_reference']=meta['target_reference']
    resolved,trial=_qualify_reference_prior(config,trajectory,request['station'],observer_detectability_policy(config))
    quality=trial.get('observer_detectability');failed=(quality or {}).get('failed_frames') or trial.get('failed_frames')
    if not failed and not trial['passed']:
        match=re.search(r'frames \[([0-9, ]+)\]',trial.get('error',''))
        failed=[int(v.strip()) for v in match.group(1).split(',')] if match else []
    passed=bool(resolved is not None and trial['passed'] and trial.get('group_noisy_gate_complete')
        and quality and quality.get('all_frames_checked') and quality.get('frames_checked')==len(rows)
        and quality.get('detection_backend')=='numpy_cpu_fft_bartlett')
    if passed and resolved!=config:raise ValueError('Selective actual qualification changed the frozen RF configuration')
    result=dict(version='selective_recollection_actual_rf_v1',episode=request['episode'],passed=passed,
        trajectory_scope='new_actual_capture',station=copy.deepcopy(request['station']),station_reselected=False,
        observer_detectability=quality,group_noisy_gate_complete=trial.get('group_noisy_gate_complete',False),
        failed_frames=[] if passed else failed,failure_reason=trial.get('failure_reason'),trial=trial,
        failure_scope=None if passed else ('reported_frames' if failed else 'trajectory_physics'),
        input_snapshots={key:request[key] for key in ('config','metadata','frames')},
        positions_sha256=hashlib.sha256(np.ascontiguousarray(trajectory['positions'],dtype='<f8').tobytes()).hexdigest(),
        observer_positions_sha256=hashlib.sha256(np.ascontiguousarray(trajectory['observer_positions'],dtype='<f8').tobytes()).hexdigest(),
        source_sha256={key:digest(request[key]) for key in ('config','metadata','frames')})
    write(request['output'],result)


def _source_paths(root,source_job,name):
    return dict(plan=_directory(root,'plans')/(name+'.json'),metadata=_directory(root,'data')/name/'metadata.json',
        frames=_directory(root,'data')/name/'frames.jsonl',echo_metadata=_directory(root,'data')/name/'echoes/metadata.json',
        echo_frames=_directory(root,'data')/name/'echoes/frames.jsonl',receipts=source_job/name/'phase_state.json')


def _verify_sources(root,source_job,transaction):
    """Caller holds all output locks across this check and publication."""
    from build_dataset_parallel import small_file_identity
    if digest(source_job/'status.json')!=transaction['source_status_sha256']:
        raise ValueError('Original batch status changed during centre correction')
    for name,record in transaction['sources'].items():
        for key,path in _source_paths(root,source_job,name).items():
            if small_file_identity(path)!=record['files'][key]:
                raise ValueError('Original source changed before publication: '+name+'/'+key)
    if digest(root/'configs/echo_config.json')!=transaction['configuration_sha256']:
        raise ValueError('Original master RF configuration changed during centre correction')


def _verify_archive(root,job,source_job,transaction):
    from build_dataset_parallel import small_file_identity
    if digest(source_job/'status.json')!=transaction['source_status_sha256']:
        raise ValueError('Preserved original batch status changed')
    for name,record in transaction['sources'].items():
        for key,path in _source_paths(job/'archive',source_job,name).items():
            if small_file_identity(path)!=record['files'][key]:
                raise ValueError('Archived original source changed: '+name+'/'+key)


def _stage_ready(job,name):
    state_path,state=_recollection_state(job,name)
    if state is not None:
        # Never overwrite a new or interrupted native install with old images.
        if state.get('status')=='complete':return _recollection_ready(job,name)
        if state.get('status') in ('qualified','installing'):
            raise ValueError('Selective installation must resume before ordinary staging: '+name)
    receipt=job/name/'staging_ready.json'
    if not receipt.exists():return False
    record=read(receipt)
    if record.get('version')!=VERSION:raise ValueError('Unknown centre-staging receipt: '+name)
    paths=dict(plan=job/'staging/plans'/(name+'.json'),metadata=job/'staging/data'/name/'metadata.json',
        frames=job/'staging/data'/name/'frames.jsonl',source_config=job/name/'source_echo_config.json',
        summary=job/name/'correction_summary.json')
    return all(path.is_file() and digest(path)==record.get(key+'_sha256') for key,path in paths.items())


def _stage_capture(root,job,name,source):
    """Rebuild an interrupted manifest set from immutable source evidence."""
    from reference_center_correction import correct_capture
    folder=job/'staging/data'/name;plan_path=job/'staging/plans'/(name+'.json')
    paths=_source_paths(root,Path(read(job/'reference_center_transaction.json')['source_job']),name)
    for key,path in paths.items():
        if digest(path)!=source['files'][key]['sha256']:
            raise ValueError('Original changed during correction: '+name+'/'+key)
    rows=rows_at(paths['frames'])
    plan,meta,new_rows,summary=correct_capture(read(paths['plan']),read(paths['metadata']),rows,
        source_plan_path=str(job/'archive/plans'/(name+'.json')),source_plan_sha256=source['files']['plan']['sha256'],
        source_metadata_sha256=source['files']['metadata']['sha256'],source_frames_sha256=source['files']['frames']['sha256'])
    folder.mkdir(parents=True,exist_ok=True)
    count=link_images(_directory(root,'data')/name,folder,rows)
    write(plan_path,plan);write_rows(folder/'frames.jsonl',new_rows)
    old_per=copy.deepcopy(read(paths['echo_metadata'])['provenance']['config'])
    station=old_per.pop('station');old_per.update(stations={name:station},station_defaults={})
    write(job/name/'source_echo_config.json',old_per)
    write(job/name/'correction_summary.json',dict(summary,image_files_reused=count))
    write(folder/'metadata.json',meta)
    outputs=dict(plan=plan_path,metadata=folder/'metadata.json',frames=folder/'frames.jsonl',
        source_config=job/name/'source_echo_config.json',summary=job/name/'correction_summary.json')
    write(job/name/'staging_ready.json',dict(version=VERSION,
        **{key+'_sha256':digest(path) for key,path in outputs.items()}))


def _apply_rf(folder,job,name,resolved,report,*,output_root=None,record_dir=None):
    from plan_validation import validate_plan,validate_observer_detectability_geometry
    output_root=job/'staging' if output_root is None else Path(output_root)
    record_dir=job/name if record_dir is None else Path(record_dir)
    plan_path=output_root/'plans'/(name+'.json')
    plan=read(plan_path);meta=read(folder/'metadata.json');rows=rows_at(folder/'frames.jsonl')
    station=resolved['stations'][name]
    quality=report['observer_detectability']
    native=meta.get('reference_center_recollection') is not None
    if native:
        for key,path in report['input_snapshots'].items():
            if digest(path)!=report['source_sha256'][key]:raise ValueError('Native actual RF input snapshot changed')
        for key,values in (('positions_sha256',[row['group']['positions_ned'] for row in rows]),
                           ('observer_positions_sha256',[row['observer']['position_ned'] for row in rows])):
            if hashlib.sha256(np.ascontiguousarray(values,dtype='<f8').tobytes()).hexdigest()!=report[key]:
                raise ValueError('Native capture poses differ from the actual RF certificate')
    trajectory_source='new_actual_capture' if native else 'corrected_actual_capture'
    plan['metadata'].update(radar_station=copy.deepcopy(station),
        observer_detectability_acceptance=copy.deepcopy(quality),
        reference_center_rf_qualification=dict(status='passed',trajectory_source=trajectory_source,
            station_reselected=report['station_reselected'],report=str(job/name/'rf_acceptance.json')))
    plan['metadata']['joint_planning']=dict(status='accepted',method='native_actual_capture_reference_center' if native else 'fixed_actual_trajectory_reference_correction',
        episode=name,seed=plan['metadata']['seed'],scenario_spec=copy.deepcopy(plan['metadata']['scenario_spec']),
        observer_detectability=copy.deepcopy(quality),station_search=copy.deepcopy(report))
    meta['planner_metadata']=copy.deepcopy(plan['metadata'])
    meta['reference_center_rf_qualification']=copy.deepcopy(plan['metadata']['reference_center_rf_qualification'])
    groups=[row['group']['positions_ned'] for row in rows]
    observers=[row['observer']['position_ned'] for row in rows]
    meta['observer_detectability_geometry']=validate_observer_detectability_geometry(groups,observers,meta)
    for row,group,observer in zip(rows,groups,observers):
        row['observer_detectability_geometry']=validate_observer_detectability_geometry([group],[observer],meta,check_cpi=False)
    validate_plan(plan)
    write(plan_path,plan);write(folder/'metadata.json',meta);write_rows(folder/'frames.jsonl',rows)
    write(record_dir/'echo_config.json',resolved)
    write(record_dir/'rf_acceptance.json',report)
    from plot_trajectories import save_plan_preview
    save_plan_preview(plan_path,root=output_root)
    write(record_dir/'rf_ready.json',dict(version=VERSION,frames=len(rows),
        plan_sha256=digest(plan_path),metadata_sha256=digest(folder/'metadata.json'),
        frames_sha256=digest(folder/'frames.jsonl'),config_sha256=digest(record_dir/'echo_config.json'),
        report_sha256=digest(record_dir/'rf_acceptance.json'),preview_sha256=digest(folder/'trajectory_plan.png'),
        station_reselected=report['station_reselected'],**(dict(capture_kind='recollected',
            selective_recollection_version=RECOLLECTION_VERSION) if native else {})))


def rf_ready(job,name):
    receipt=job/name/'rf_ready.json'
    if not receipt.exists():return False
    record=read(receipt)
    paths=dict(plan=job/'staging/plans'/(name+'.json'),metadata=job/'staging/data'/name/'metadata.json',
        frames=job/'staging/data'/name/'frames.jsonl',config=job/name/'echo_config.json',report=job/name/'rf_acceptance.json',
        preview=job/'staging/data'/name/'trajectory_plan.png')
    if record.get('version')!=VERSION or any(digest(path)!=record.get(key+'_sha256') for key,path in paths.items()):
        raise ValueError('Corrected RF receipt changed: '+name)
    return True


def _reference_prior_request(rows,metadata,folder,config_path):
    """Carry the measured constant offset with exact immutable input identities."""
    from uav_assets import validate_reference_frame
    positions=np.asarray([row['group']['positions_ned'] for row in rows])
    origins=np.asarray([row['group']['actor_origins_ned'] for row in rows])
    if (positions.ndim!=3 or positions.shape[0]<2 or positions.shape[2]!=3 or origins.shape!=positions.shape
            or positions.dtype.kind not in 'fiu' or origins.dtype.kind not in 'fiu'
            or not np.isfinite(positions).all() or not np.isfinite(origins).all()):
        raise ValueError('Reference priors require complete finite numeric centre and actor-origin trajectories')
    for row in rows:validate_reference_frame(metadata,row)
    difference=positions.astype(float)-origins.astype(float);delta=difference[0,0]
    if np.max(np.abs(difference-delta))>1e-8:
        raise ValueError('Reference-prior actor-to-centre offset is not constant across all frames and members')
    source=dict(config=digest(config_path),metadata=digest(folder/'metadata.json'),frames=digest(folder/'frames.jsonl'))
    return delta.tolist(),source


def _load_reference_prior_done(record_dir,source):
    from joint_station_search import REFERENCE_PRIOR_REVISION
    path=record_dir/'reference_prior_done.json'
    if not path.exists():return None
    receipt=read(path);report_path=Path(receipt.get('report_path',''))
    if (receipt.get('revision')!=REFERENCE_PRIOR_REVISION or receipt.get('completed') is not True
            or receipt.get('source_sha256')!=source or report_path.parent!=record_dir
            or not report_path.name.startswith('reference_prior_report_') or not report_path.is_file()
            or digest(report_path)!=receipt.get('report_sha256')):
        raise ValueError('Completed reference-prior source/report identity changed')
    prior=read(report_path).get('reference_prior',{})
    if (prior.get('completed') is not True or prior.get('revision')!=REFERENCE_PRIOR_REVISION
            or prior.get('input_sha256')!=receipt.get('input_sha256') or prior.get('source_sha256')!=source):
        raise ValueError('Completed reference-prior receipt differs from its full report')
    # A successful prior followed by interrupted publication is requalified;
    # failed priors may be skipped without repeating identical mixed tests.
    return None if prior.get('passed') else copy.deepcopy(receipt)


def _save_reference_prior_done(record_dir,report_path,report):
    prior=report.get('reference_prior')
    if not isinstance(prior,dict) or prior.get('completed') is not True or prior.get('reused'):return
    raw=Path(report_path).read_bytes();saved=json.loads(raw).get('reference_prior',{})
    if saved!=prior:raise ValueError('Reference-prior report changed before its completion receipt')
    sha=hashlib.sha256(raw).hexdigest();snapshot=record_dir/('reference_prior_report_'+sha+'.json')
    if snapshot.exists():
        if digest(snapshot)!=sha:raise ValueError('Reference-prior evidence snapshot changed')
    else:
        temporary=snapshot.with_name(snapshot.name+'.tmp');temporary.write_bytes(raw)
        with temporary.open('rb') as handle:os.fsync(handle.fileno())
        temporary.replace(snapshot)
    write(record_dir/'reference_prior_done.json',dict(revision=prior['revision'],completed=True,
        input_sha256=prior['input_sha256'],source_sha256=prior['source_sha256'],
        report_path=str(snapshot),report_sha256=sha,passed=prior.get('passed',False)))


def _recover_reference_prior_done(record_dir,report_path,trajectory,original_station,seed,retry):
    """Commit completed evidence before propagating a global-stage error."""
    from joint_station_search import _reference_prior_context
    if not Path(report_path).is_file():return False
    saved=read(report_path);prior=saved.get('reference_prior')
    if not isinstance(prior,dict) or prior.get('completed') is not True:return False
    positions=np.ascontiguousarray(trajectory['positions'],dtype='<f8')
    observers=np.ascontiguousarray(trajectory['observer_positions'],dtype='<f8')
    if (saved.get('episode')!=trajectory['name'] or saved.get('retry_index')!=retry
            or saved.get('frozen_scenario_seed')!=seed or saved.get('original_station')!=original_station
            or saved.get('target_reference')!=trajectory.get('target_reference')
            or saved.get('positions_sha256')!=hashlib.sha256(positions.tobytes()).hexdigest()
            or saved.get('observer_positions_sha256')!=hashlib.sha256(observers.tobytes()).hexdigest()
            or prior.get('source_sha256')!=trajectory.get('reference_prior_source_sha256')):return False
    expected=_reference_prior_context(trajectory,original_station,saved)
    if expected is None or expected['input_sha256']!=prior.get('input_sha256'):return False
    _save_reference_prior_done(record_dir,report_path,saved)
    return True


def rf_worker(job,index,workers,owner_pid=None):
    from observer_detectability import trajectory_from_frames
    from joint_station_search import resolve_reference_corrected_station,StationSearchExhausted
    transaction=read(job/'reference_center_transaction.json')
    from build_dataset import ROOT
    from build_dataset_parallel import implementation_identity
    def guard():
        if owner_pid is not None and os.getppid()!=owner_pid:
            raise KeyboardInterrupt('Centre RF supervisor exited; original capture remains preserved')
        if implementation_identity(ROOT)!=transaction['implementation_identity']:
            raise ValueError('Centre RF worker implementation changed during the frozen batch')
    guard()
    names=sorted(transaction['sources'])[index::workers]
    pending=queue.SimpleQueue()
    for name in names:
        if transaction.get('selective_recollection') is not None and name in RECOLLECTION_EPISODES:
            if not _recollection_ready(job,name):
                raise ValueError('Native recollection must finish before preserved-trajectory RF workers: '+name)
        if not rf_ready(job,name):pending.put(name)
    state_path=job/'workers'/f'center_rf_{index}'/'status.json'
    while not pending.empty():
        guard()
        name=pending.get();folder=job/'staging/data'/name;record_dir=job/name
        rows=rows_at(folder/'frames.jsonl');meta=read(folder/'metadata.json')
        trajectory=trajectory_from_frames(rows,name=name,source='actual')
        trajectory['target_reference']=meta['target_reference']
        trajectory['tracking_start_frame']=meta['tracking_start_frame']
        config_path=record_dir/'source_echo_config.json'
        delta,source=_reference_prior_request(rows,meta,folder,config_path)
        trajectory['reference_center_offset_ned']=delta
        trajectory['reference_prior_source_sha256']=source
        completed=_load_reference_prior_done(record_dir,source)
        retry_path=record_dir/'station_retry.json'
        retry=read(retry_path)['next_retry'] if retry_path.exists() else 0
        report_path=record_dir/f'station_round_{retry:04d}.json'
        if completed is None:
            _recover_reference_prior_done(record_dir,report_path,trajectory,
                transaction['sources'][name]['station'],meta['seed'],retry)
            completed=_load_reference_prior_done(record_dir,source)
        if completed is not None:trajectory['reference_prior_completed']=completed
        write(state_path,dict(status='running',episode=name,retry_index=retry,pid=os.getpid(),updated_unix=time.time()))
        try:
            resolved,report=resolve_reference_corrected_station(read(record_dir/'source_echo_config.json'),trajectory,
                transaction['sources'][name]['station'],meta['seed'],retry_index=retry,report_path=report_path,
                reference_prior_complete=lambda report:_save_reference_prior_done(record_dir,report_path,report))
        except StationSearchExhausted as exc:
            _save_reference_prior_done(record_dir,report_path,exc.report)
            write(retry_path,dict(next_retry=retry+1,last_failure=str(report_path)))
            pending.put(name)
            continue
        except BaseException:
            try:
                _recover_reference_prior_done(record_dir,report_path,trajectory,
                    transaction['sources'][name]['station'],meta['seed'],retry)
            except Exception as recovery_error:
                print('Completed reference-prior recovery was not committed: '+str(recovery_error),flush=True)
            raise
        _save_reference_prior_done(record_dir,report_path,report)
        _apply_rf(folder,job,name,resolved,report)
        write(state_path,dict(status='running',last_passed=name,pid=os.getpid(),updated_unix=time.time()))
    write(state_path,dict(status='complete',pid=os.getpid(),updated_unix=time.time()))


def _qualify_stations(root,job,args,progress):
    from build_dataset_parallel import discover_gpus
    devices=discover_gpus([int(value) for value in args.gpus.split(',')]) if args.compute_backend=='cuda' else [None]
    transaction=read(job/'reference_center_transaction.json')
    if _selective_request(job,transaction) is not None:
        for name in RECOLLECTION_EPISODES:
            if not _recollection_ready(job,name):raise ValueError('Selective recollection is not RF-ready: '+name)
    identities=[dict(uuid=device['uuid'],index=device['index']) if device else dict(uuid=None,index=None) for device in devices]
    if transaction.get('qualification_devices') is None:
        transaction['qualification_devices']=identities;write(job/'reference_center_transaction.json',transaction)
    elif transaction['qualification_devices']!=identities:
        raise ValueError('Frozen centre-qualification GPU assignment changed')
    children=[]
    try:
        for index,device in enumerate(devices):
            environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1',CGT_COMPUTE_DEVICE='cuda:0' if device else 'cpu',
                CUDA_VISIBLE_DEVICES=device['uuid'] if device else '')
            for key in ('CGT_WORKER_ID','CGT_GPU','CGT_GRAPHICS_ADAPTER','CGT_GPU_UUID','CGT_GPU_PCI'):
                environment.pop(key,None)
            if device:environment.update(CGT_GPU=str(device['index']),CGT_GPU_UUID=device['uuid'],CGT_GPU_PCI=device['pci'])
            log=job/'workers'/f'center_rf_{index}'/'worker.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('ab') as output:
                child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--rf-worker',str(index),
                    '--workers',str(len(devices)),'--job',str(job),'--owner-pid',str(os.getpid())],cwd=root,env=environment,
                    stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
            children.append(child)
        while True:
            codes=[child.poll() for child in children]
            failures=[code for code in codes if code not in (None,0)]
            if failures:raise RuntimeError('Centre RF worker failed; inspect '+str(job/'workers'))
            ready=list(job.glob('episode_*/rf_ready.json'))
            workers={str(i):read(path) for i in range(len(devices))
                if (path:=job/'workers'/f'center_rf_{i}'/'status.json').exists()}
            progress(stage='reference_center_rf_preflight',reference_center_progress=dict(
                rf_qualified=len(ready),total=1000,workers=workers,
                recaptured_episodes=2 if transaction.get('selective_recollection') else 0))
            if all(code==0 for code in codes):break
            time.sleep(2.)
    finally:
        from build_dataset import stop_child
        for child in children:stop_child(child)


def _validated_capture_receipt(root,job,name,*,bind_legacy=False):
    """Reuse only a successful full decode bound to these exact capture files."""
    from build_dataset_parallel import capture_validation_identity
    from plan_preview_paths import check_real_path
    receipt=job/name/'reference_center_validation.json';report=job/name/'validation/dataset_validation.json'
    try:
        for path in (receipt,report,job/name/'rf_ready.json',root/'scripts/validate_dataset.py'):check_real_path(path)
        previous=read(receipt);ready=read(job/name/'rf_ready.json');proof=read(report)
        stat=report.stat();report_signature=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]
        identity=capture_validation_identity(root,name);validator=digest(root/'scripts/validate_dataset.py')
        inputs={key:ready[key+'_sha256'] for key in ('plan','metadata','frames')}
        if (previous.get('version')!=VERSION or previous.get('inputs')!=inputs or identity['inputs']!=inputs
                or digest(report)!=previous.get('report_sha256') or proof.get('passed') is not True
                or proof.get('episode_count')!=1 or proof.get('frame_count')!=ready['frames']
                or len(proof.get('episodes',[]))!=1 or proof['episodes'][0].get('episode')!=name
                or Path(proof.get('data_dir','')).resolve()!=(_directory(root,'data')).resolve()
                or Path(proof['episodes'][0].get('path','')).resolve()!=(_directory(root,'data')/name).resolve()
                or previous.get('image_validation')!='all RGB and metric-depth files decoded by production validator'):
            return None
        if 'capture_signature' in previous or 'capture_signature_version' in previous:
            return previous if (previous.get('capture_signature_version')==identity['version']
                and previous.get('capture_signature')==identity['signature'] and previous.get('validator_sha256')==validator
                and previous.get('report_signature')==report_signature) else None
        finished=previous.get('finished_unix')
        if not bind_legacy or type(finished) not in (int,float) or not np.isfinite(finished) or not 0<finished<=time.time():return None
        latest=max(identity['latest_change_ns'],stat.st_mtime_ns,stat.st_ctime_ns)
        if (identity['latest_change_ns']>int(finished*1e9)-2_000_000_000
                or latest>int(finished*1e9) or capture_validation_identity(root,name)!=identity):return None
        previous.update(capture_signature_version=identity['version'],capture_signature=identity['signature'],validator_sha256=validator,report_signature=report_signature,
            full_decode_seconds=previous.get('full_decode_seconds'),signature_binding=dict(bound_unix=time.time(),
                basis='capture mtime/ctime at least 2s before original finished_unix; report no later than finished; small-file/report SHA verified',
                latest_change_ns=latest,original_finished_unix=finished))
        write(receipt,previous)
        return previous
    except (OSError,ValueError,KeyError,TypeError):return None


def _validate_published_captures(root,job,transaction,args,progress):
    """Decode the original image bytes and check every corrected label."""
    from build_dataset import stop_child
    from build_dataset_parallel import capture_validation_identity
    children={};mutex=threading.Lock();stopped=threading.Event()
    def validate(name):
        if stopped.is_set():raise InterruptedError('Centre image validation stopped')
        ready=read(job/name/'rf_ready.json')
        inputs={key:ready[key+'_sha256'] for key in ('plan','metadata','frames')}
        report_path=job/name/'validation/dataset_validation.json'
        receipt_path=job/name/'reference_center_validation.json'
        if _validated_capture_receipt(root,job,name,bind_legacy=True) is not None:return name
        identity=capture_validation_identity(root,name);started=time.time()
        if identity['inputs']!=inputs:raise ValueError('Corrected capture changed before full validation: '+name)
        report_path.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-u',str(root/'scripts/validate_dataset.py'),'--data-dir',str(_directory(root,'data')),
            '--episode',name,'--report-dir',str(report_path.parent),'--no-progress','--no-preview']
        environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1')
        with (job/name/'validate_corrected_capture.log').open('ab') as output:
            with mutex:
                if stopped.is_set():raise InterruptedError('Centre image validation stopped')
                child=subprocess.Popen(command,cwd=root,env=environment,stdin=subprocess.DEVNULL,
                    stdout=output,stderr=subprocess.STDOUT);children[name]=child
            try:code=child.wait(timeout=1200)
            finally:
                stop_child(child)
                with mutex:children.pop(name,None)
        if code or not report_path.is_file() or not read(report_path).get('passed'):
            raise RuntimeError('Corrected image/label validation failed: '+name+'; see '+str(report_path.parent))
        if capture_validation_identity(root,name)!=identity:
            raise ValueError('Corrected capture changed while validating: '+name)
        stat=report_path.stat()
        write(receipt_path,dict(version=VERSION,inputs=inputs,report_sha256=digest(report_path),
            image_validation='all RGB and metric-depth files decoded by production validator',finished_unix=time.time(),
            full_decode_seconds=time.time()-started,validator_sha256=digest(root/'scripts/validate_dataset.py'),
            capture_signature_version=identity['version'],capture_signature=identity['signature'],
            report_signature=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]))
        return name
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=min(16,args.processing_workers))
    futures=set()
    done_count=0
    try:
        for name in transaction['sources']:futures.add(pool.submit(validate,name))
        while futures:
            finished,futures=concurrent.futures.wait(futures,timeout=1.,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in finished:future.result();done_count+=1
            progress(stage='reference_center_image_validation',reference_center_progress=dict(
                images_validated=done_count,total=len(transaction['sources']),
                recaptured_episodes=len(RECOLLECTION_EPISODES) if transaction.get('selective_recollection') else 0,
                preserved_episodes=len(transaction['sources'])-(len(RECOLLECTION_EPISODES) if transaction.get('selective_recollection') else 0)))
    finally:
        stopped.set()
        for future in futures:future.cancel()
        with mutex:running=list(children.values())
        for child in running:stop_child(child)
        pool.shutdown(wait=True,cancel_futures=True)


def _source_preflight(root,source_job):
    """Authenticate complete original manifests using their frozen receipts."""
    from build_dataset_parallel import small_file_identity,owned_builder_alive
    from echo_config_compat import config_identity
    old=read(source_job/'status.json')
    names={f'episode_{number:06d}' for number in range(1,1001)}
    if old.get('status')!='complete' or set(old.get('episodes',{}))!=names or any(
            value.get('status')!='complete' for value in old['episodes'].values()):
        raise ValueError('Centre correction requires the original complete 1000 groups')
    if owned_builder_alive(old.get('pid'),root):raise ValueError('Original builder is still active')
    if {p.stem for p in (_directory(root,'plans')).glob('episode_*.json')}!=names or {p.name for p in (_directory(root,'data')).glob('episode_*')}!=names:
        raise ValueError('Original canonical range differs')
    result={}
    for name in sorted(names):
        paths=_source_paths(root,source_job,name)
        files={key:small_file_identity(path) for key,path in paths.items()}
        plan=read(paths['plan']);meta=read(paths['metadata']);echo=read(paths['echo_metadata']);receipts=read(paths['receipts'])
        if (meta.get('status')!='complete' or echo.get('status')!='complete' or meta.get('planner_metadata')!=plan['metadata']
                or meta.get('frame_count')!=len(plan['frames']) or echo.get('frame_count')!=len(plan['frames'])
                or echo['provenance'].get('source_sha256')!=files['frames']['sha256']
                or echo['provenance'].get('metadata_sha256')!=files['metadata']['sha256']):
            raise ValueError('Original capture/echo provenance mismatch: '+name)
        config=copy.deepcopy(echo['provenance']['config']);station=config.pop('station')
        config.update(stations={name:station},station_defaults={})
        identity=config_identity(config,name)
        for phase in ('plan','capture','echo'):
            recorded=receipts.get(phase,{})
            expected=dict(plan=files['plan']['sha256'],radar_config=identity)
            if phase!='plan':expected.update(metadata=files['metadata']['sha256'],frames=files['frames']['sha256'])
            if recorded.get('status')!='passed' or any(recorded.get('inputs',{}).get(key)!=value for key,value in expected.items()):
                raise ValueError('Original phase receipt mismatch: '+name+'/'+phase)
        result[name]=dict(files=files,station=station,frames=len(plan['frames']),seed=plan['metadata']['seed'])
    return result


def _commit(root,job,transaction):
    """Journalled inode-preserving rename; interrupted publication resumes."""
    from plan_preview_paths import check_real_path
    if 'moves' not in transaction:
        pairs=[(_directory(root,'plans'),job/'archive/plans'),(_directory(root,'data'),job/'archive/data')]
        processing=root.parent/'echo_processing'
        pairs.extend((processing/name,job/'archive'/name) for name in ('results','results_with_observer') if (processing/name).exists())
        pairs.extend([(job/'staging/plans',_directory(root,'plans')),(job/'staging/data',_directory(root,'data'))])
        transaction['moves']=[]
        for source,destination in pairs:
            check_real_path(source);check_real_path(destination);stat=source.stat()
            transaction['moves'].append(dict(source=str(source),destination=str(destination),
                device=stat.st_dev,inode=stat.st_ino,status='pending'))
        transaction['status']='publishing';write(job/'reference_center_transaction.json',transaction)
    for item in transaction['moves']:
        source,destination=Path(item['source']),Path(item['destination'])
        check_real_path(source);check_real_path(destination)
        if item['status']=='moved':
            current=destination
        else:
            if source.exists() and destination.exists():raise ValueError('Ambiguous centre publication')
            current=source if source.exists() else destination
        stat=current.stat()
        if (stat.st_dev,stat.st_ino)!=(item['device'],item['inode']):raise ValueError('Centre publication identity changed')
        if item['status']!='moved' and current==source:
            destination.parent.mkdir(parents=True,exist_ok=True);source.rename(destination)
        item['status']='moved';write(job/'reference_center_transaction.json',transaction)


def prepare_correction_batch(root,job,args,progress):
    from build_dataset import Builder
    from build_dataset_parallel import implementation_identity,batch_digest
    from uav_assets import REFERENCE_TABLE
    root=Path(root);job=Path(job);source_job=_directory(root,'reports/build_000001_1000')
    path=job/'reference_center_transaction.json'
    implementation=implementation_identity(root)
    transaction=read(path) if path.exists() else None
    if transaction is None:
        if shutil.disk_usage(root).free<(args.reserve_gib+650)*1024**3:
            raise OSError('Insufficient space to preserve old IQ and regenerate the full batch')
        progress(stage='reference_center_source_preflight',reference_center_progress=dict(total=1000,images_recaptured=0))
        sources=_source_preflight(root,source_job)
        transaction=dict(version=VERSION,status='staging',created_unix=time.time(),sources=sources,
            sources_sha256=batch_digest(sources),source_status_sha256=digest(source_job/'status.json'),
            source_job=str(source_job),reference_table_sha256=digest(REFERENCE_TABLE),
            implementation_identity=implementation,source_configuration=read(root/'configs/echo_config.json'),
            configuration_sha256=digest(root/'configs/echo_config.json'),image_policy='immutable hard links; preserve every RGB/depth byte',
            orientation_limitation='Old target quaternions were not recorded; rotations derive from frozen requested yaw')
        write(path,transaction)
    if (transaction.get('version')!=VERSION or transaction['reference_table_sha256']!=digest(REFERENCE_TABLE)
            or transaction['implementation_identity']!=implementation
            or transaction.get('sources_sha256')!=batch_digest(transaction.get('sources'))
            or transaction.get('source_job')!=str(source_job)):
        raise ValueError('Frozen centre-correction implementation/table changed')
    for source,destination,expected in (
            (source_job/'status.json',job/'source_status.json',transaction['source_status_sha256']),
            (root/'configs/echo_config.json',job/'source_configuration.json',transaction['configuration_sha256'])):
        if destination.exists():
            if digest(destination)!=expected:raise ValueError('Centre source snapshot changed: '+str(destination))
        else:
            if digest(source)!=expected:raise ValueError('Centre source snapshot no longer available: '+str(source))
            temporary=destination.with_name(destination.name+'.tmp')
            shutil.copyfile(source,temporary)
            if digest(temporary)!=expected:raise ValueError('Centre source snapshot changed while copying')
            with temporary.open('rb') as handle:os.fsync(handle.fileno())
            temporary.replace(destination)
    if transaction['status']=='staging':
        _prepare_selective_recollection(root,job,transaction,args,progress)
        with (_directory(root,'data/.generate.lock')).open('a+') as source_lock:
            fcntl.flock(source_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for number,(name,source) in enumerate(sorted(transaction['sources'].items()),1):
                if not rf_ready(job,name) and not _stage_ready(job,name):
                    _stage_capture(root,job,name,source)
                if number%10==0:progress(stage='reference_center_labels',reference_center_progress=dict(labels_ready=number,total=1000,
                    recaptured_episodes=len(RECOLLECTION_EPISODES) if transaction.get('selective_recollection') else 0))
        _qualify_stations(root,job,args,progress)
        # The qualification supervisor durably records its exact device order.
        # Reload it before advancing the same transaction state.
        transaction=read(path)
        for name in transaction['sources']:
            if not rf_ready(job,name):raise ValueError('Cannot publish an incomplete RF qualification')
        transaction['status']='qualified';write(path,transaction)
    if transaction['status'] in ('qualified','publishing'):
        with ExitStack() as locks:
            for lock_path in (_directory(root,'data/.generate.lock'),root.parent/'echo_processing/results/.processing.lock',root.parent/'echo_processing/results_with_observer/.processing.lock'):
                if lock_path.parent.exists():
                    handle=locks.enter_context(lock_path.open('a+'));fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if transaction['status']=='qualified':_verify_sources(root,source_job,transaction)
            _commit(root,job,transaction)
            _verify_archive(root,job,source_job,transaction)
            master=copy.deepcopy(transaction['source_configuration']);master['stations']={
                name:read(job/name/'echo_config.json')['stations'][name] for name in transaction['sources']}
            write(root/'configs/echo_config.json',master)
            transaction.update(status='published',published_unix=time.time(),published_configuration_sha256=digest(root/'configs/echo_config.json'))
            write(path,transaction)
    if transaction['status']!='published':raise ValueError('Invalid centre transaction status')
    if digest(root/'configs/echo_config.json')!=transaction['published_configuration_sha256']:
        raise ValueError('Published centre-correction RF config changed')
    _verify_archive(root,job,source_job,transaction)
    _validate_published_captures(root,job,transaction,args,progress)
    builder=Builder(args)
    for name in transaction['sources']:
        ready=read(job/name/'rf_ready.json')
        for key,target in (('plan',_directory(root,'plans')/(name+'.json')),('metadata',_directory(root,'data')/name/'metadata.json'),('frames',_directory(root,'data')/name/'frames.jsonl')):
            if digest(target)!=ready[key+'_sha256']:raise ValueError('Published corrected labels changed: '+name)
        recollected=ready.get('capture_kind')=='recollected'
        detail=dict(reference_center_recollection=RECOLLECTION_VERSION) if recollected else dict(reference_center_correction=VERSION)
        builder.record_phase(name,'plan',frames=ready['frames'],**detail)
        builder.record_phase(name,'capture',frames=ready['frames'],**detail,
            images_preserved=not recollected,image_files_recaptured=2*ready['frames'] if recollected else 0,
            validation='production validator decoded all RGB/depth files and checked actual centre labels')
    progress(stage='reference_center_prepared',reference_center_progress=dict(total=1000,rf_qualified=1000,
        recaptured_episodes=2 if transaction.get('selective_recollection') else 0,
        image_files_recaptured=sum(2*read(job/name/'rf_ready.json')['frames'] for name in RECOLLECTION_EPISODES)
            if transaction.get('selective_recollection') else 0),
        reference_center_correction=dict(version=VERSION,transaction=str(path),archive=str(job/'archive'),
            preserved_episodes=998 if transaction.get('selective_recollection') else 1000,
            recaptured_episodes=2 if transaction.get('selective_recollection') else 0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selective-actual-rf',type=Path)
    parser.add_argument('--rf-worker',type=int);parser.add_argument('--workers',type=int)
    parser.add_argument('--job',type=Path)
    parser.add_argument('--owner-pid',type=int,default=None)
    options=parser.parse_args()
    if options.selective_actual_rf is not None:
        if any(v is not None for v in (options.rf_worker,options.workers,options.job,options.owner_pid)):
            parser.error('Selective actual RF qualification cannot combine worker arguments')
        _selective_actual_rf(options.selective_actual_rf)
        raise SystemExit(0)
    if any(v is None for v in (options.rf_worker,options.workers,options.job)):
        parser.error('RF workers require --rf-worker, --workers and --job')
    if options.workers<1 or not 0<=options.rf_worker<options.workers:
        parser.error('RF worker index must be inside the frozen worker count')
    lease=options.job/'workers'/f'center_rf_{options.rf_worker}'/'process.lock'
    lease.parent.mkdir(parents=True,exist_ok=True)
    with lease.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rf_worker(options.job,options.rf_worker,options.workers,options.owner_pid)
