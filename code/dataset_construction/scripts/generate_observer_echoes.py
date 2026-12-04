#!/usr/bin/env python3
"""Generate only group-plus-observer IQ directly from actual capture poses.

The formal group/noise component is formed in memory, then complex64 observer
returns are added. Only the mixed channel is persisted under each episode.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
import copy
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import tempfile
import threading
import time
import sys
import numpy as np
from tqdm import tqdm

ROOT=Path(__file__).resolve().parents[1]
C=299792458.
MODEL='group_plus_observer_direct_channel_v2'
OUTPUT_SUBDIR='echoes'
_PREPARED_CACHE=None


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def real_path(path):
    path=Path(path)
    if any(item.is_symlink() for item in (path,*path.parents)):raise ValueError('Refusing symbolic-link path: '+str(path))
    return path


def atomic_bytes(path,raw):
    path=real_path(path)
    descriptor,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(descriptor,'wb') as handle:handle.write(raw);handle.flush();os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():temporary.unlink()


def save_json(path,value):atomic_bytes(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def read_json(path):return json.loads(Path(path).read_text())


def exclusive_iq(path,payload):
    """Atomically publish a new IQ, or reuse an identical crash orphan."""
    path=real_path(path);expected=sha(payload)
    if path.exists():
        if not path.is_file() or digest(path)!=expected:raise ValueError('Conflicting/corrupt existing new IQ retained: '+str(path))
        return expected,True
    descriptor,name=tempfile.mkstemp(prefix='.observer_iq_',suffix='.npy.tmp',dir=path.parent)
    temporary=Path(name)
    try:
        with os.fdopen(descriptor,'wb') as handle:handle.write(payload);handle.flush();os.fsync(handle.fileno())
        try:os.link(temporary,path,follow_symlinks=False)
        except FileExistsError:
            if digest(path)!=expected:raise ValueError('Concurrent different IQ retained: '+str(path))
    finally:
        if temporary.exists():temporary.unlink()
    return expected,False


def sync_directory(path):
    descriptor=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def commit_iq_batch(items):
    """Write ahead, then persist every IQ before publishing any manifest.

    Files keep the original .npy representation and hash. A crash may leave
    identical IQ orphans, which the original hash-based resume can reuse.
    """
    staged=[];result=[]
    try:
        for path,payload in items:
            path=real_path(path);expected=sha(payload)
            if path.exists():
                if not path.is_file() or digest(path)!=expected:
                    raise ValueError('Conflicting/corrupt existing IQ retained: '+str(path))
                result.append((expected,True));continue
            descriptor,name=tempfile.mkstemp(prefix='.observer_iq_',suffix='.npy.tmp',dir=path.parent)
            handle=os.fdopen(descriptor,'wb');temporary=Path(name)
            staged.append((path,temporary,handle,expected))
            handle.write(payload);handle.flush()
            result.append((expected,False))
        for path,temporary,handle,expected in staged:
            os.fsync(handle.fileno());handle.close()
        for path,temporary,handle,expected in staged:
            try:os.link(temporary,path,follow_symlinks=False)
            except FileExistsError:
                if digest(path)!=expected:raise ValueError('Concurrent different IQ retained: '+str(path))
        if items:sync_directory(items[0][0].parent)
        return result
    finally:
        for path,temporary,handle,expected in staged:
            handle.close()
            if temporary.exists():temporary.unlink()


def persist_batches(prepared,rows,metadata,work,events,stop,batch_frames):
    """One bounded writer; only this thread mutates manifests and counters."""
    out=prepared['output'];created=reused=0;finished=False;started=time.perf_counter()
    while not finished:
        batch=[]
        while len(batch)<batch_frames:
            item=work.get()
            if item is None:finished=True;break
            batch.append(item)
        if not batch:break
        if stop is not None and stop.is_set():raise InterruptedError('Mixed echo writer stopped')
        payloads=[]
        for index,mixed,row in batch:
            _verify_row(prepared,dict(row,iq_path=f'iq/frame_{index:05d}.npy'),index)
            buffer=io.BytesIO();np.save(buffer,mixed,allow_pickle=False)
            payloads.append((out/'iq'/f'frame_{index:05d}.npy',buffer.getvalue()))
        lock_path=real_path(Path(os.environ.get('CGT_ECHO_WRITE_LOCK',str(out.parent.parent/'.echo_writer.lock'))))
        with lock_path.open('a+b') as io_lock:
            fcntl.flock(io_lock,fcntl.LOCK_EX)
            hashes=commit_iq_batch(payloads)
            for (index,mixed,row),(checksum,orphan) in zip(batch,hashes):
                if index!=len(rows):raise ValueError('Noncontiguous writer commit')
                row.update(iq_path=f'iq/frame_{index:05d}.npy',iq_sha256=checksum,signal_model=MODEL)
                rows.append(row);reused+=int(orphan);created+=int(not orphan)
            records=out/'frames.jsonl'
            atomic_bytes(records,(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in rows)).encode())
            metadata.update(status='running',frame_count=len(rows),frames_sha256=digest(records),updated_unix=time.time())
            save_json(out/'metadata.json',metadata);sync_directory(out)
        for _,orphan in hashes:
            if events is not None:events.put(dict(frames=1,reused=int(orphan),pending=0))
    return dict(created=created,reused=reused,writer_seconds=time.perf_counter()-started)


def observer_response(position,velocity,station,basis,config,relative_rcs,front_policy='ideal_two_sided',motion_model='exact_constant_velocity_cpi'):
    """Return observer complex64 response and its separate physical reference.

    Far field uses the source kernel's narrowband planar array convention.
    Inside the Fraunhofer distance, per-element Tx-reference/target/Rx paths
    are used explicitly. Both branches sample the original frequency/time grid.
    """
    q,k,ny,nz=map(int,config['iq_shape']);fc=float(config['carrier_hz']);bw=float(config['bandwidth_hz'])
    pri=float(config['pulse_interval_s']);wave=C/fc
    dy=float(config.get('spacing_y_m') or wave/2);dz=float(config.get('spacing_z_m') or wave/2)
    if front_policy not in ('ideal_two_sided','forward_gate'):raise ValueError('Unknown front policy')
    if motion_model not in ('exact_constant_velocity_cpi','linearized_cpi'):raise ValueError('Unknown observer motion model')
    relative_rcs=float(relative_rcs)
    if not np.isfinite(relative_rcs) or relative_rcs<0:raise ValueError('Observer relative RCS must be finite and nonnegative')
    position=np.asarray(position,float);velocity=np.asarray(velocity,float);station=np.asarray(station,float);basis=np.asarray(basis,float)
    if any(item.shape!=(3,) or not np.isfinite(item).all() for item in (position,velocity,station)):
        raise ValueError('Observer/station position and velocity must be finite 3-vectors')
    relative=position-station;r0=float(np.linalg.norm(relative))
    if r0<=1e-6:raise ValueError('Observer coincides with station reference; point propagation undefined')
    local0=relative@basis;radial=float(relative@velocity/r0);physical_doppler=-2*radial/wave
    prf=1/pri;apparent_doppler=(physical_doppler+prf/2)%prf-prf/2
    range_limit=C*k/(2*bw);apparent_range=r0%range_limit
    times=np.arange(q)*pri
    world=position[None]+times[:,None]*velocity[None]
    local=(world-station)@basis;ranges=np.linalg.norm(local,axis=1)
    if np.any(ranges<=1e-6):raise ValueError('Observer intersects station during CPI')
    forward=local[:,0]>0
    gate=forward.astype(float) if front_policy=='forward_gate' else np.ones(q)
    direction=local/ranges[:,None]
    frequency=(np.arange(k)-k//2)*bw/k
    ay=np.arange(ny)*dy;az=np.arange(nz)*dz
    array_diagonal=float(np.hypot((ny-1)*dy,(nz-1)*dz))
    far_field_distance=2*array_diagonal**2/wave
    near_field=bool(np.min(ranges)<far_field_distance)
    reference_range=float(config['reference_range_m'])
    if motion_model=='linearized_cpi':
        phase=-4j*np.pi*(r0+radial*times)/wave
        array=np.exp(2j*np.pi*(ay[:,None]*local0[1]/r0+az[None,:]*local0[2]/r0)/wave)
        range_phase=np.exp(-4j*np.pi*frequency*r0/C)
        amplitude=(reference_range/r0)**2*math.sqrt(relative_rcs)
        response=amplitude*np.exp(phase)[:,None,None,None]*range_phase[None,:,None,None]*array[None,None]
        propagation='legacy_narrowband_planar_linearized_CPI'
    elif near_field:
        rx_distance=np.sqrt(local[:,0,None,None]**2+(local[:,1,None,None]-ay[None,:,None])**2
                            +(local[:,2,None,None]-az[None,None,:])**2)
        if np.any(rx_distance<=1e-6):raise ValueError('Observer intersects a receive element during CPI')
        paths=ranges[:,None,None]+rx_distance
        amplitude=reference_range**2/(ranges[:,None,None]*rx_distance)*math.sqrt(relative_rcs)
        response=amplitude[:,None]*np.exp(-2j*np.pi*(fc+frequency)[None,:,None,None]*paths[:,None]/C)
        propagation='exact_spherical_Tx_reference_target_Rx_element_paths'
    else:
        array=np.exp(2j*np.pi*(ay[None,:,None]*direction[:,1,None,None]+az[None,None,:]*direction[:,2,None,None])/wave)
        range_phase=np.exp(-4j*np.pi*frequency[None,:]*ranges[:,None]/C)
        amplitude=(reference_range/ranges)**2*math.sqrt(relative_rcs)*np.exp(-4j*np.pi*ranges/wave)
        response=amplitude[:,None,None,None]*range_phase[:,:,None,None]*array[:,None]
        propagation='per_pulse_constant_velocity_narrowband_planar_array'
    response=(response*gate[:,None,None,None]).astype(np.complex64)
    apparent_direction=local0/r0;apparent_direction=apparent_direction.copy();apparent_direction[0]=abs(apparent_direction[0])
    apparent_position=station+(apparent_range*apparent_direction)@basis.T
    physical_mirror=station+np.array([abs(local0[0]),local0[1],local0[2]])@basis.T
    cpi=(q-1)*pri;resolution=C/(2*bw)
    range_fraction=abs(radial)*cpi/resolution
    angular_fraction=np.linalg.norm(velocity)*cpi/r0/min(2/ny,2/nz)
    reference=dict(object_id='observer_Drone_1',included_in_iq=bool(relative_rcs>0 and np.any(gate)),included_in_group=False,
        position_reference='measured observer body origin, not camera optical centre',position_ned_m=position.tolist(),
        velocity_ned_m_s=velocity.tolist(),position_array_m=local0.tolist(),true_range_m=r0,range_m=r0,
        apparent_range_m=float(apparent_range),range_aliased=bool(r0>=range_limit),
        range_alias_within_cpi=bool(np.any(ranges>=range_limit)),unambiguous_range_m=range_limit,
        physical_doppler_hz=float(physical_doppler),apparent_doppler_hz=float(apparent_doppler),
        radial_velocity_m_s=radial,apparent_radial_velocity_m_s=float(-apparent_doppler*wave/2),
        doppler_aliased=bool(not np.isclose(physical_doppler,apparent_doppler,rtol=0,atol=1e-8)),
        in_forward_hemisphere=bool(local0[0]>0),front_policy=front_policy,
        forward_pulse_fraction=float(np.mean(forward)),front_back_ambiguous=front_policy=='ideal_two_sided',
        front_back_ambiguity=front_policy=='ideal_two_sided',
        front_mirrored_position_ned_m=physical_mirror.tolist(),apparent_position_ned_m=apparent_position.tolist(),
        apparent_position_note='Modulo range and front-equivalent direction; a geometric FFT reference, not an estimator input',
        azimuth_rad=float(np.arctan2(local0[1],local0[0])),elevation_rad=float(np.arcsin(np.clip(local0[2]/r0,-1,1))),
        relative_rcs=relative_rcs,motion_model=motion_model,propagation_approximation=propagation,
        near_field=near_field,fraunhofer_distance_m=far_field_distance,
        legacy_CPI_range_resolution_fraction=float(range_fraction),legacy_CPI_angular_resolution_fraction=float(angular_fraction),
        legacy_point_model_approximation_exceeded=bool(range_fraction>.25 or angular_fraction>.25),
        clean_power=float(np.mean(abs(response)**2,dtype=np.float64)))
    return response,reference


def _backend_identity(frozen=None):
    import echo_acceleration as acceleration
    cpu=dict(backend=acceleration.BACKEND,device_kind='cpu',backend_sha256=digest(Path(acceleration.__file__)),
        numpy_version=np.__version__,scipy_version=acceleration.scipy.__version__,
        accumulation_dtype='complex128',output_dtype='complex64')
    if frozen is not None:
        if frozen.get('device_kind')=='cpu':
            if frozen!=cpu:raise ValueError('Frozen CPU synthesis implementation changed')
            return copy.deepcopy(frozen)
        return acceleration.validate_frozen_cuda_backend(frozen)
    return cpu if acceleration.compute_device()=='cpu' else acceleration.cuda_backend_identity()


def preserve_io_compatible_provenance(current,previous):
    """Authenticate a recorded IO-only transition, retaining original evidence.

    Only the producer wrapper's hash may differ. RF kernels, observer_response,
    detector, inputs, configuration and GPU identity must remain unchanged.
    """
    if current==previous:return previous
    expected=copy.deepcopy(previous);key='dataset_construction/scripts/generate_observer_echoes.py'
    try:
        old_hash=expected['signal_implementation']['code_sha256'][key]
        new_hash=current['signal_implementation']['code_sha256'][key]
    except (KeyError,TypeError):raise ValueError('Invalid previous mixed-IQ provenance')
    accepted=False
    for path in (ROOT/'reports').glob('build_*/echo_runtime_restart.json'):
        transition=read_json(path)
        if transition.get('status')!='active':continue
        if transition.get('new_identity',{}).get(str(Path(__file__).resolve()),{}).get('sha256')!=new_hash:continue
        for item in transition.get('compatible_generator_sources',[]):
            if item['identity']['sha256']==old_hash and digest(real_path(item['archived']))==old_hash:
                accepted=True;break
        if accepted:break
    if not accepted:raise ValueError('Unregistered mixed-IQ implementation change')
    implementation=expected['signal_implementation'];implementation['code_sha256'][key]=new_hash
    implementation['fingerprint']=sha(canonical(implementation['code_sha256']).encode())
    if expected!=current:raise ValueError('IO transition cannot change mixed IQ inputs, backend or physics')
    return copy.deepcopy(previous)


def prepare_episode(data_dir,name,config,options=None,*,output_dir=None,frozen_backend=None):
    """Prepare one selected actual capture; no group-only IQ is read or saved."""
    if re.fullmatch(r'episode_[0-9]{6}',name) is None:raise ValueError('Invalid episode identifier')
    episode=real_path(Path(data_dir)/name);capture_path=episode/'frames.jsonl';metadata_path=episode/'metadata.json'
    output=real_path((Path(output_dir) if output_dir is not None else Path(data_dir))/name/OUTPUT_SUBDIR)
    if output.exists() and (output/'metadata.json').exists():
        old=read_json(output/'metadata.json')
        if old.get('schema_version')!=MODEL or old.get('provenance',{}).get('model')!=MODEL:
            raise ValueError(name+': existing non-direct/legacy echoes are protected; archive the old dataset before rebuilding')
    raw_capture=capture_path.read_bytes();raw_metadata=metadata_path.read_bytes()
    capture=[json.loads(line) for line in raw_capture.splitlines() if line.strip()];capture_meta=json.loads(raw_metadata)
    if capture_meta.get('status')!='complete' or len(capture)<2 or capture_meta.get('frame_count')!=len(capture):
        raise ValueError(name+': actual capture must be complete with at least two frames')
    from uav_assets import reference_from_metadata,validate_reference_frame
    target_reference=reference_from_metadata(capture_meta)
    for row in capture:validate_reference_frame(capture_meta,row)
    import observer_detectability as shared
    import plan_validation
    from echo_config_compat import preserve_plan_range_policy
    from station_ground import validate_declared_station
    import generate_echoes_fast as fast
    scoped=preserve_plan_range_policy(config,dict(metadata=capture_meta.get('planner_metadata',{})))
    trajectory=shared.trajectory_from_frames(capture,name=name,source='actual')
    trajectory.update(source_path=str(capture_path.resolve()),source_sha256=sha(raw_capture),metadata_sha256=sha(raw_metadata))
    trajectory=fast._signal_trajectory(trajectory)
    if target_reference is not None:trajectory['target_reference']=target_reference
    configured=scoped.get('station') or scoped.get('stations',{}).get(name)
    frozen_station=capture_meta.get('planner_metadata',{}).get('radar_station')
    if frozen_station is not None:
        if configured is not None and configured!=frozen_station:raise ValueError(name+': RF station differs from the frozen actual capture')
        station=frozen_station
    else:station=configured
    if not isinstance(station,dict):raise ValueError(name+': capture/config has no explicit fixed station')
    per=shared._configuration(scoped,trajectory,station)
    validate_declared_station(per['station'])
    movement=plan_validation.motion_parameters(capture_meta)
    if float(per['frame_interval_s'])!=float(movement['frame_interval_s']):raise ValueError(name+': RF and captured motion clocks differ')
    acceptance=shared.policy_from_config(per)
    frozen_acceptance=plan_validation.frozen_observer_detectability_policy(capture_meta)
    if acceptance is None or frozen_acceptance is None:
        raise ValueError(name+': direct mixed-IQ generation requires a frozen all-frame observer detectability policy')
    if acceptance!=frozen_acceptance:raise ValueError(name+': actual capture and RF configuration disagree on frozen detectability policy')
    if not acceptance.get('required',True) and per.get('radar_dataset_policy')!='unconstrained_detection_v1':
        raise ValueError(name+': diagnostic-only detection requires an explicitly frozen dataset policy')
    if acceptance is not None:per['observer_detectability']=acceptance
    settings=dict(front_policy='ideal_two_sided',motion_model='exact_constant_velocity_cpi')
    if options:
        for key,value in options.items():
            if value is not None and (key not in settings or value!=settings[key]):
                raise ValueError('Only the frozen formal observer response model is supported: '+key)
    if acceptance is not None and any(acceptance[key]!=settings[key] for key in settings):
        raise ValueError(name+': observer response model differs from frozen qualification')
    instrument=copy.deepcopy(per);fixed_station=instrument.pop('station')
    instrument.update(station_defaults=fixed_station,stations={name:fixed_station})
    _,radar=fast.resolve_config(instrument,[])
    geometry=fast.geometry(trajectory,per,radar)
    positions=trajectory['observer_positions'];velocities=np.empty_like(positions)
    velocities[:-1]=np.diff(positions,axis=0)/per['frame_interval_s'];velocities[-1]=velocities[-2]
    acceptance_geometry=None
    if acceptance is not None:
        acceptance_geometry=plan_validation.validate_observer_detectability_geometry(trajectory['positions'],positions,capture_meta)
    backend=_backend_identity(frozen_backend)
    policy=dict(**settings,relative_rcs=float(per['relative_rcs']),
        noise='original group/frame SeedSequence noise, no observer noise or mixture renormalization',
        addition='complex64(group_noisy_in_memory) + complex64(observer_clean), complex64 output',
        group_component_storage='in_memory_only',near_field='automatic exact spherical per-element paths below Fraunhofer distance')
    implementation=shared.source_provenance(target_reference)
    provenance=dict(model=MODEL,source='actual',source_sha256=sha(raw_capture),metadata_sha256=sha(raw_metadata),
        source_capture_frames_sha256=sha(raw_capture),source_capture_metadata_sha256=sha(raw_metadata),
        config=per,observer_policy=policy,group_backend=backend,signal_implementation=implementation,numpy_version=np.__version__)
    if target_reference is not None:provenance['target_reference']=target_reference
    if acceptance is not None:provenance.update(observer_detectability_policy=acceptance,
        observer_detectability_geometry=acceptance_geometry,observer_geometry_validator_sha256=digest(Path(plan_validation.__file__)))
    if (output/'metadata.json').is_file():
        provenance=preserve_io_compatible_provenance(provenance,read_json(output/'metadata.json').get('provenance'))
    return dict(name=name,episode=episode,source=capture_path,source_metadata=capture_meta,capture=capture,
        rows=capture,trajectory=trajectory,positions=positions,velocities=velocities,config=per,radar=radar,geometry=geometry,
        shape=tuple(per['iq_shape']),policy=policy,provenance=provenance,
        fingerprint=sha(canonical(provenance).encode()),output=output,
        acceptance_policy=acceptance,acceptance_geometry=acceptance_geometry)


def verify_existing_echo_metadata(root,name,output,metadata,per_episode):
    """CPU-coordinator provenance check; the generating child verifies its GPU."""
    if metadata.get('schema_version')!=MODEL:raise ValueError('Not a direct mixed-IQ output')
    prepared=prepare_episode(Path(root)/'data',name,per_episode,output_dir=Path(output).parent.parent,
        frozen_backend=metadata.get('provenance',{}).get('group_backend'))
    if metadata.get('fingerprint')!=prepared['fingerprint'] or metadata.get('provenance')!=prepared['provenance']:
        raise ValueError(str(output)+': capture/config/code changed; incompatible direct mixed-IQ resume')
    if Path(metadata.get('source_path','')).resolve()!=prepared['source'].resolve():raise ValueError('Existing mixed IQ references another capture')
    if metadata.get('planned_frame_count')!=len(prepared['capture']):raise ValueError('Existing mixed/capture frame count differs')


def prepare_for_request(data_dir,name,config,output_dir,check_only):
    """Reuse preparation only for an unchanged, immediately verified episode.

    This skips repeated geometry/map preparation, never the full IQ reread.
    """
    global _PREPARED_CACHE
    source=real_path(Path(data_dir)/name);destination=real_path(output_dir or data_dir)
    from uav_assets import reference_from_metadata
    reference=reference_from_metadata(read_json(source/'metadata.json'))
    key=(str(source.resolve()),str(destination.resolve()),sha(canonical(config).encode()),
        digest(source/'metadata.json'),digest(source/'frames.jsonl'),sha(canonical(reference).encode()))
    if check_only and _PREPARED_CACHE is not None and _PREPARED_CACHE[0]==key:return _PREPARED_CACHE[1]
    prepared=prepare_episode(data_dir,name,config,output_dir=output_dir)
    _PREPARED_CACHE=(key,prepared)
    return prepared


def _load_iq(path,shape,expected):
    raw=real_path(path).read_bytes()
    if sha(raw)!=expected:raise ValueError('IQ checksum mismatch: '+str(path))
    value=np.load(io.BytesIO(raw),allow_pickle=False)
    if tuple(value.shape)!=tuple(shape) or value.dtype!=np.dtype('complex64') or not np.isfinite(value).all():
        raise ValueError('IQ shape/dtype/finite validation failed: '+str(path))
    return value


def _metadata(prepared):
    import echo_acceleration as acceleration
    per=prepared['config'];geo=prepared['geometry'];radar=prepared['radar'];trajectory=prepared['trajectory']
    result=dict(schema_version=MODEL,fingerprint=prepared['fingerprint'],provenance=prepared['provenance'],
        status='running',frame_count=0,planned_frame_count=len(prepared['capture']),source_path=str(prepared['source'].resolve()),
        iq_dtype='complex64',iq_axes=['pulse','centered_subcarrier','array_y','array_z'],
        station_position_ned_m=per['station']['position_ned_m'],array_basis_in_ned=geo['basis'].tolist(),
        target_ids=list(trajectory['ids']),source_group_target_ids=list(trajectory['ids']),
        frame_interval_s=per['frame_interval_s'],cpi_duration_s=per['iq_shape'][0]*per['pulse_interval_s'],
        range_resolution_m=C/(2*per['bandwidth_hz']),unambiguous_range_m=geo['range_limit'],
        unambiguous_abs_radial_velocity_m_s=geo['velocity_limit'],
        radial_velocity_resolution_m_s=radar.wavelength/(2*per['iq_shape'][0]*per['pulse_interval_s']),
        motion_approximation=dict(range_resolution_fraction=geo['range_migration_resolution_fraction'],
            angular_resolution_fraction=geo['direction_change_resolution_fraction']),
        group_component_range_separation_policy=per.get('range_separation'),
        source_group_range_separation_policy=per.get('range_separation'),
        observer_reference=dict(object_id='observer_Drone_1',included_in_group=False,position_reference='measured observer body origin'),
        signal_kind='simulated calibrated frequency-domain channel; known transmit symbols removed',
        signal_model='direct in-memory noisy group channel plus observer clean response; only mixed IQ persisted',
        amplitude_model='unchanged formal point-scatterer and exact-CPI observer models',
        noise_model='one original group noise realization; observer added without independent noise or total-SNR renormalization',
        velocity_model='complete outgoing world-position difference / assigned interval; final previous segment',
        group_component_storage='in_memory_only',
        range_separation_policy=dict(enabled=False,reason='Original group-only gate is retained separately, not a mixed-IQ qualification'),
        observer_policy=prepared['policy'],generation_backend=MODEL,echo_backend=prepared['provenance']['group_backend'],
        echo_backend_runtime=acceleration.compute_device_manifest(),observer_backend=dict(device='cpu',backend='numpy_separable_or_exact_spherical'),
        limitations=['Free-space simulated point returns; no RF building occlusion, clutter, micro-Doppler or hardware calibration',
                     'Ideal two-sided planar array permits front/back ambiguity; no online observer identity is inferred',
                     'Only derived formal FFT records certify all-frame observer detectability'])
    if prepared['acceptance_policy'] is not None:result.update(observer_detectability_policy=prepared['acceptance_policy'],
        observer_detectability_geometry=prepared['acceptance_geometry'],observer_detectability_validation=dict(
            status='not_evaluated_by_generator',qualification_record='Formal FFT frame records and summary linked by source IQ SHA',
            note='Generator does not run or certify the detector'))
    if per.get('radar_dataset_policy')=='unconstrained_detection_v1':
        result.update(radar_dataset_policy=per['radar_dataset_policy'],
            observer_detection_required=False,radar_difficulty_scope='all_frames',
            radar_quality_interpretation='Unfiltered actual mixture; FFT observer matches and range profile are diagnostic, never generation acceptance')
        result['range_separation_policy']=dict(enabled=False,required=False,
            reason='No group or mixed range-peak acceptance gate; actual mixed IQ diagnosed on every frame')
        result['limitations'][-1]='FFT records measure observer detectability; detection failure does not reject this dataset policy'
        result['observer_detectability_validation'].update(acceptance_required=False,mode='diagnostic_all_frames',
            qualification_record='All-frame FFT diagnostics linked by source IQ SHA; no detection acceptance required')
    if trajectory.get('target_reference') is not None:
        result.update(target_reference=trajectory['target_reference'],
            target_position_reference=trajectory['target_reference']['schema'],
            rf_point_reference=trajectory['target_reference']['schema'])
    return result


def _verify_row(prepared,row,index):
    trajectory=prepared['trajectory'];config=prepared['config']
    from observer_detectability import validate_radar_difficulty
    validate_radar_difficulty(row,config)
    if (row.get('frame_idx')!=index or row.get('iq_path')!=f'iq/frame_{index:05d}.npy'
            or row.get('seed_entropy')!=[config['seed'],trajectory['number'],index]
            or row.get('source_sim_timestamp_ns')!=trajectory['source_timestamps'][index]
            or row.get('target_ids')!=trajectory['ids']
            or row.get('target_positions_ned_m')!=trajectory['positions'][index].tolist()
            or row.get('target_velocities_ned_m_s')!=prepared['geometry']['velocity'][index].tolist()
            or not np.isclose(row.get('physical_time_s',float('nan')),index*config['frame_interval_s'],rtol=0,atol=1e-9)):
        raise ValueError(prepared['name']+': committed mixed label differs from frozen capture/seed')
    reference=row.get('observer_reference',{})
    target_reference=trajectory.get('target_reference')
    expected_position_reference=None if target_reference is None else target_reference['schema']
    if row.get('target_position_reference')!=expected_position_reference:
        raise ValueError(prepared['name']+': mixed IQ target point reference differs from capture')
    if (reference.get('position_ned_m')!=prepared['positions'][index].tolist()
            or reference.get('velocity_ned_m_s')!=prepared['velocities'][index].tolist()
            or reference.get('relative_rcs')!=prepared['policy']['relative_rcs']):
        raise ValueError(prepared['name']+': committed observer reference differs')


def generate_episode(prepared,check_only=False,events=None,stop=None,reserve_gib=100.,batch_frames=8):
    """Persist only the mixed channel; immutable resume checks every IQ hash."""
    import observer_detectability as shared
    if type(batch_frames) is not int or not 1<=batch_frames<=32:raise ValueError('Invalid writer batch size')
    if _backend_identity()!=prepared['provenance']['group_backend']:
        raise ValueError('Generating/checking process backend differs from frozen physical device/software')
    name=prepared['name'];out=real_path(prepared['output']);count=len(prepared['capture']);started=time.perf_counter()
    emit=lambda reused=False,pending=False:events.put(dict(frames=1,reused=int(reused),pending=int(pending))) if events is not None else None
    if check_only and not out.exists():
        for _ in range(count):emit(pending=True)
        return dict(episode=name,status='missing',frames=count,created=0,reused=0,pending=count,seconds=time.perf_counter()-started)
    if not check_only:out.mkdir(parents=True,exist_ok=True)
    metadata_path=out/'metadata.json';records_path=out/'frames.jsonl';lock_path=out/'.generation.lock'
    if check_only and not lock_path.is_file():raise ValueError(name+': existing output has no generation lock')
    lock=lock_path.open('rb' if check_only else 'a+b');created=reused=pending=0;generation_seconds=dict(group_synthesis_and_group_gate_s=0.,observer_synthesis_and_mix_s=0.)
    try:
        fcntl.flock(lock,fcntl.LOCK_SH if check_only else fcntl.LOCK_EX|fcntl.LOCK_NB)
        if metadata_path.exists():
            metadata=read_json(metadata_path)
            if metadata.get('fingerprint')!=prepared['fingerprint'] or metadata.get('provenance')!=prepared['provenance']:
                raise ValueError(name+': existing mixed IQ capture/config/code/backend differs; no overwrite')
            expected_metadata=_metadata(prepared)
            variable={'status','frame_count','echo_backend_runtime'}
            if metadata.get('status') not in ('running','complete') or any(
                    metadata.get(key)!=value for key,value in expected_metadata.items() if key not in variable):
                raise ValueError(name+': immutable mixed metadata differs from frozen capture/physics')
        elif check_only:raise ValueError(name+': existing mixed output lacks metadata')
        else:
            unknown=[p.name for p in out.iterdir() if p.name not in ('.generation.lock','iq')]
            if unknown or ((out/'iq').exists() and any((out/'iq').iterdir())):raise ValueError(name+': unrelated existing output retained')
            metadata=_metadata(prepared);(out/'iq').mkdir(exist_ok=True);save_json(metadata_path,metadata)
        rows=[json.loads(line) for line in records_path.read_text().splitlines() if line.strip()] if records_path.exists() else []
        if any(row.get('frame_idx')!=i for i,row in enumerate(rows)) or len(rows)>count:raise ValueError(name+': noncontiguous committed mixed records')
        # Retain identifiable interrupted temporary writes outside the IQ tree.
        # Never discard an unknown file, or follow a link supplied as an orphan.
        if not check_only:
            for orphan in (out/'iq').glob('.observer_iq_*.npy.tmp'):
                real_path(orphan)
                if not orphan.is_file():raise ValueError('Invalid interrupted IQ temporary')
                archive=out/'.interrupted_writes';archive.mkdir(exist_ok=True)
                orphan.rename(archive/(str(time.time_ns())+'_'+orphan.name))
        allowed={f'frame_{i:05d}.npy' for i in range(count)}
        if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in (out/'iq').iterdir()):raise ValueError(name+': unknown IQ artifact retained')
        if metadata.get('status')=='complete' and (len(rows)!=count or metadata.get('frame_count')!=count or metadata.get('frames_sha256')!=digest(records_path)):
            raise ValueError(name+': complete mixed metadata/manifest changed')
        committed=len(rows)
        for index in range(committed if not check_only else count):
            if stop is not None and stop.is_set():raise InterruptedError('Mixed echo generation stopped')
            destination=real_path(out/'iq'/f'frame_{index:05d}.npy')
            if index<len(rows):
                _verify_row(prepared,rows[index],index);_load_iq(destination,prepared['shape'],rows[index]['iq_sha256'])
                reused+=1;emit(reused=True);continue
            if check_only:pending+=1;emit(pending=True)
        if not check_only and committed<count:
            work=queue.Queue(maxsize=batch_frames)
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='durable_iq_writer') as pool:
                writer=pool.submit(persist_batches,prepared,rows,metadata,work,events,stop,batch_frames)
                def enqueue(item):
                    while True:
                        if writer.done():writer.result();raise RuntimeError('IQ writer exited early')
                        try:work.put(item,timeout=.1);return
                        except queue.Full:pass
                try:
                    for index in range(committed,count):
                        if stop is not None and stop.is_set():raise InterruptedError('Mixed echo generation stopped')
                        if shutil.disk_usage(out).free<reserve_gib*1024**3+math.prod(prepared['shape'])*8*(2*batch_frames+3):
                            raise OSError('Disk reserve reached before new mixed frame')
                        mixed,row,timings=shared.mixed_frame(prepared['trajectory'],index,prepared['config'],prepared['radar'],prepared['geometry'],
                            observer_velocities=prepared['velocities'],observer_policy=prepared['policy'])
                        for key,value in timings.items():generation_seconds[key]+=value
                        enqueue((index,mixed,row))
                finally:
                    if not writer.done():enqueue(None)
                    written=writer.result()
                    created+=written['created'];reused+=written['reused']
        if not check_only and metadata.get('status')!='complete':
            metadata.update(status='complete',frame_count=count,frames_sha256=digest(records_path),completed_unix=time.time())
            save_json(metadata_path,metadata)
            sync_directory(out)
        return dict(episode=name,status='complete' if not pending else 'incomplete',frames=count,created=created,reused=reused,
            pending=pending,seconds=time.perf_counter()-started,output=str(out),runtime_s=generation_seconds,
            group_only_iq_saved=False,detector_executed=False)
    finally:lock.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/echo_config.json')
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--output-dir',type=Path,default=None,help='Container root; writes episode_XXXXXX/echoes, default data-dir')
    parser.add_argument('--start',type=int,default=1);parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--episode',action='append');parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--report-dir',type=Path,default=ROOT/'reports')
    parser.add_argument('--reserve-gib',type=float,default=100.);parser.add_argument('--check-only',action='store_true');parser.add_argument('--no-progress',action='store_true')
    parser.add_argument('--write-batch-frames',type=int,default=8)
    args=parser.parse_args(argv)
    if min(args.start,args.count,args.workers)<1 or args.workers>64 or not 1<=args.write_batch_frames<=32 or not math.isfinite(args.reserve_gib) or args.reserve_gib<0:
        parser.error('Invalid start/count/workers or reserve')
    import echo_acceleration as acceleration
    if acceleration.compute_device()!='cpu' and args.workers!=1:
        parser.error('CUDA requires one generator process per isolated GPU; use the parallel dataset builder for six cards')
    names=args.episode or [f'episode_{i:06d}' for i in range(args.start,args.start+args.count)]
    if len(set(names))!=len(names):parser.error('Duplicate episode request')
    config=read_json(args.config);args.report_dir.mkdir(parents=True,exist_ok=True)
    started_ns=time.time_ns();runtime_path=args.report_dir/f'echo_acceleration_runtime_{started_ns}_{os.getpid()}.json'
    runtime=dict(schema=MODEL,status='starting',pid=os.getpid(),started_unix_ns=started_ns,argv=list(argv or []),
        wrapper_sha256=digest(Path(__file__)),group_only_iq_saved=False,detector_executed=False,
        observer_backend='numpy CPU exact-CPI response',addition_backend='NumPy CPU complex64 addition')
    prepared=[];results=[];errors=[];manager=None;executor=None;stop=None;source_lock=None
    try:
        # Independent GPU workers share the capture tree, while dataset archive
        # takes the same root lock exclusively before moving any source files.
        source_lock=real_path(args.data_dir/'.generate.lock').open('a+b')
        fcntl.flock(source_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        manifest=acceleration.backend_manifest();runtime.update(manifest,status='preflight',runtime_device=acceleration.compute_device_manifest())
        save_json(runtime_path,runtime)
        prepared=[prepare_for_request(args.data_dir,name,config,args.output_dir,args.check_only) for name in tqdm(names,desc='Preflight mixed echoes',disable=args.no_progress)]
        total=sum(len(p['capture']) for p in prepared)
        needed=sum((math.prod(p['shape'])*8+128) for p in prepared for i in range(len(p['capture'])) if not (p['output']/'iq'/f'frame_{i:05d}.npy').exists())
        free=shutil.disk_usage(args.data_dir).free
        if not args.check_only and free<needed+args.reserve_gib*1024**3:raise OSError('Insufficient free disk for mixed IQ plus reserve')
        print(json.dumps(dict(event='mixed_echo_preflight',episodes=len(prepared),frames=total,new_bytes_estimate=needed,
            free_bytes=free,group_only_iq_saved=False,workers=args.workers)),flush=True)
        if args.workers==1:
            events=queue.Queue();stop=threading.Event();executor=ThreadPoolExecutor(max_workers=1)
        else:
            context=multiprocessing.get_context('spawn');manager=context.Manager();events=manager.Queue();stop=manager.Event()
            executor=ProcessPoolExecutor(max_workers=args.workers,mp_context=context)
        futures={executor.submit(generate_episode,p,args.check_only,events,stop,args.reserve_gib,args.write_batch_frames):p['name'] for p in prepared}
        remaining=set(futures)
        with tqdm(total=total,desc='Check mixed echoes' if args.check_only else 'Generate mixed echoes',unit='frame',disable=args.no_progress) as progress:
            while remaining:
                try:item=events.get(timeout=.1);progress.update(item['frames'])
                except queue.Empty:pass
                for future in [f for f in remaining if f.done()]:
                    remaining.remove(future)
                    try:result=future.result();results.append(result);tqdm.write(json.dumps(result,ensure_ascii=False))
                    except Exception as error:errors.append(dict(episode=futures[future],error=repr(error)));tqdm.write(json.dumps(errors[-1]))
            while not events.empty():progress.update(events.get_nowait()['frames'])
        code=0 if not errors and len(results)==len(prepared) and all(r['status']=='complete' for r in results) else 1
        runtime.update(status='complete' if code==0 else 'failed',returncode=code,episodes=results,errors=errors)
        print(json.dumps(dict(event='mixed_echo_summary',complete_episodes=sum(r['status']=='complete' for r in results),
            episodes=len(prepared),frames=total,group_only_iq_saved=False,detector_executed=False,errors=errors)),flush=True)
        return code
    except BaseException as error:
        if stop is not None:stop.set()
        runtime.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error));raise
    finally:
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        if manager is not None:manager.shutdown()
        if source_lock is not None:source_lock.close()
        runtime.update(finished_unix_ns=time.time_ns(),elapsed_wall_seconds=(time.time_ns()-started_ns)/1e9)
        save_json(runtime_path,runtime)


def serve(directory,owner_pid):
    """Serial requests in one GPU-bound process; CUDA and imports stay warm.

    Synthesis remains single-threaded. Only independent file persistence runs
    concurrently, so the shared RF module context is never entered in parallel.
    """
    directory=real_path(directory);directory.mkdir(parents=True,exist_ok=True)
    import observer_detectability as shared
    source_identity=shared.source_provenance()
    seen=None
    while os.getppid()==owner_pid:
        request_path=directory/'request.json'
        if not request_path.exists():time.sleep(.05);continue
        request=read_json(request_path)
        if request['id']==seen:time.sleep(.05);continue
        seen=request['id'];started=time.time();error=None;interrupted=False
        with real_path(Path(request['log'])).open('a',buffering=1) as log:
            with redirect_stdout(log),redirect_stderr(log):
                try:
                    if shared.source_provenance()!=source_identity:raise RuntimeError('Echo service source changed; restart through the audited coordinator')
                    code=main(request['argv'])
                except BaseException as exc:
                    import traceback
                    traceback.print_exc();code=1;error=repr(exc);interrupted=isinstance(exc,KeyboardInterrupt)
        save_json(directory/'result.json',dict(id=seen,pid=os.getpid(),returncode=code,error=error,
            started_unix=started,finished_unix=time.time()))
        if interrupted:break


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--serve':
        parser=argparse.ArgumentParser();parser.add_argument('--serve',type=Path,required=True)
        parser.add_argument('--owner-pid',type=int,required=True);options=parser.parse_args()
        serve(options.serve,options.owner_pid)
    else:raise SystemExit(main())
