#!/usr/bin/env python3
"""Shared checked RF kernels and frozen-source compatibility.

This module has no group-only generation CLI or persistence loop. The mixed
producer and planner reuse its config, geometry, frame-signal and provenance APIs.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager,nullcontext
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import generate_echoes as generator
from echo_acceleration import (accelerated_generation,sha256,compute_device,compute_device_manifest,
    cuda_backend_identity,validate_frozen_cuda_backend,CUDA_BACKEND)
from planning_range_fast import range_gate_context,gate_source_sha256,partial_peak_rule,audit
from range_separation import policy as range_policy
from station_ground import (validate_handover,required_station_frames,station_for_frame,
    per_station_geometry,station_noise_seed,handover_source_sha256,validate_declared_station,handover_policy)

_ORIGINAL={name:getattr(generator,name) for name in ('resolve_config','geometry','frame_signal',
    'provenance','load_trajectories')}


def _range_validation_frame_limit(config):
    policy=config.get('range_separation',{})
    if not isinstance(policy,dict):raise ValueError('range_separation must be an object')
    limit=policy.get('validation_frame_limit')
    if limit is not None and (type(limit) is not int or limit<1):
        raise ValueError('range_separation.validation_frame_limit must be a positive integer or null')
    return limit


def range_validation_frame_count(config,total_frames):
    """Return the required original-frame prefix; absent/null retains all frames."""
    if type(total_frames) is not int or total_frames<0:raise ValueError('Invalid trajectory frame count')
    limit=_range_validation_frame_limit(config)
    if limit is not None and total_frames<limit:
        raise ValueError(f'Trajectory has {total_frames} frames, fewer than the required validation window {limit}')
    return total_frames if limit is None else limit


def _limited_range_gate(config):
    return _range_validation_frame_limit(config) is not None and range_policy(config) is not None




@contextmanager
def _cuda_quality_guard(config,radar):
    """Use the unchanged CPU FFT for numerically ambiguous GPU gate decisions."""
    stats=dict(reference_fallback=False)
    if compute_device()=='cpu':
        yield stats
        return
    from planning_range_fast import PlanningRangeScreen
    import range_separation as reference
    screen=PlanningRangeScreen(config,radar)
    previous_profile,previous_qualify=generator.measured_profile,generator.qualify
    measured={}
    def profile(iq,oversampling=4):
        measured.update(iq=iq,oversampling=oversampling)
        return previous_profile(iq,oversampling)
    def qualify(power,ranges,settings):
        # A conservative complex128 FFT/reduction error envelope, referenced
        # to input power even when range responses nearly cancel.
        bound=float(np.max(np.abs(measured['iq'])))**2
        error=4096*np.finfo(float).eps*config['iq_shape'][1]**2*bound
        if screen._ambiguous(power,ranges,error):
            power=reference.measured_profile(measured['iq'],measured['oversampling'])
            stats['reference_fallback']=True
        return previous_qualify(power,ranges,settings)
    generator.measured_profile,generator.qualify=profile,qualify
    try:yield stats
    finally:generator.measured_profile,generator.qualify=previous_profile,previous_qualify


def _frame_signal_with_window(trajectory,frame_index,config,radar,geo):
    """Keep the RF calculation/seed intact and apply only the declared frame gate."""
    limited=_limited_range_gate(config)
    required=not limited or frame_index<range_validation_frame_count(config,len(trajectory['positions']))
    per=config if required else dict(config,range_separation=dict(config['range_separation'],enabled=False))
    gpu=compute_device()!='cpu'
    with accelerated_generation(generator) if gpu else nullcontext():
        with range_gate_context(),_cuda_quality_guard(per,radar) as quality:
            iq,row=_ORIGINAL['frame_signal'](trajectory,frame_index,per,radar,geo)
    if gpu:
        runtime=compute_device_manifest()
        row['compute_backend']=dict(backend=CUDA_BACKEND,device=runtime['device'],gpu_uuid=runtime['gpu_uuid'].removeprefix('GPU-'),
            physical_gpu_index=runtime.get('physical_gpu_index'),
            accumulation_dtype='complex128',fft_dtype='complex128',output_dtype='complex64',
            reference_fft_fallback=quality['reference_fallback'])
    if limited:
        if required:
            row['range_separation'].update(required=True,validation_frame_limit=_range_validation_frame_limit(config))
        else:
            row['range_separation']=dict(enabled=True,required=False,
                status='not_required_outside_validation_window',validation_frame_limit=_range_validation_frame_limit(config))
    return iq,row


def load_trajectories(root,source):
    trajectories=_ORIGINAL['load_trajectories'](root,source)
    for trajectory in trajectories:
        path=Path(trajectory['source_path'])
        if source=='actual':
            metadata=json.loads((path.parent/'metadata.json').read_text())
            planner_metadata=metadata.get('planner_metadata',{})
            frozen=planner_metadata.get('radar_station')
            frames=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            from uav_assets import reference_from_metadata,validate_reference_frame
            reference=reference_from_metadata(metadata)
            for frame in frames:validate_reference_frame(metadata,frame)
        else:
            value=json.loads(path.read_text());planner_metadata=value.get('metadata',{})
            frozen=planner_metadata.get('radar_station');frames=value['frames']
            from uav_assets import reference_from_metadata
            reference=reference_from_metadata(planner_metadata)
        if reference is not None:trajectory['target_reference']=reference
        if frozen is not None:trajectory['frozen_radar_station']=frozen
        frozen_policy=planner_metadata.get('range_separation_policy')
        trajectory['frozen_range_validation_frame_limit']=_range_validation_frame_limit(
            dict(range_separation={} if frozen_policy is None else frozen_policy))
        trajectory['source_station_ids']=[frame.get('station_id') for frame in frames]
    return trajectories


def _check_frozen_source(trajectory,station):
    frozen=trajectory.get('frozen_radar_station')
    if frozen is not None and (frozen.get('handover') is not None or station.get('handover') is not None):
        if frozen!=station:raise ValueError('Source trajectory frozen station schedule differs from RF config')
    if station.get('handover') is not None and 'source_station_ids' in trajectory:
        expected=[station_for_frame(station,i,len(trajectory['positions']))['station_id'] for i in range(len(trajectory['positions']))]
        if trajectory['source_station_ids']!=expected:raise ValueError('Source frame station IDs differ from frozen handover')


def geometry(trajectory,config,radar):
    station=config['station'];h=validate_handover(station,len(trajectory['positions']))
    if h is None:return _ORIGINAL['geometry'](trajectory,config,radar)
    _check_frozen_source(trajectory,station)
    frames=h['frame_count'];required=required_station_frames(station,frames);geometries={}
    for site in h['stations']:
        geo,valid=per_station_geometry(trajectory,config,radar,site);sid=site['station_id']
        if np.any(required[sid]&~valid):
            raise ValueError(f"{trajectory['name']}: station {sid} violates physical limits in service/overlap frames {np.flatnonzero(required[sid]&~valid).tolist()}")
        geometries[sid]=geo
    first=station_for_frame(station,0,frames);result={key:geometries[first['station_id']][key]
        for key in ('basis','range_limit','velocity_limit')}
    for key in ('local','ranges','radial','velocity'):result[key]=np.empty_like(geometries[first['station_id']][key])
    bases=np.empty((frames,3,3));ids=[None]*frames;range_fractions=[];angular_fractions=[]
    for segment in h['segments']:
        sid=segment['station_id'];geo=geometries[sid];indices=slice(segment['start_frame'],segment['end_frame_exclusive'])
        for key in ('local','ranges','radial','velocity'):result[key][indices]=geo[key][indices]
        bases[indices]=geo['basis'];ids[indices]=[sid]*(segment['end_frame_exclusive']-segment['start_frame'])
        range_fractions.extend(geo['frame_range_migration_fraction'][required[sid]])
        angular_fractions.extend(geo['frame_direction_change_fraction'][required[sid]])
    result.update(frame_bases=bases,station_ids=ids,station_geometries=geometries,
        range_migration_resolution_fraction=float(max(range_fractions)),
        direction_change_resolution_fraction=float(max(angular_fractions)))
    return result


def _signal_trajectory(trajectory):
    """Supply label-only defaults for validation callers without changing poses/time.

    The physical velocity clock remains frame_interval_s and the full position
    sequence. A caller's actual identities, phases and timestamps are preserved.
    """
    result=dict(trajectory);frames,members=np.asarray(result['positions']).shape[:2]
    match=re.fullmatch(r'episode_([0-9]+)',result['name'])
    if 'number' not in result:
        if match is None:raise ValueError('Overlap noise validation needs an episode number')
        result['number']=int(match.group(1))
    number=result['number']
    if type(number) is not int or number<0 or (match and number!=int(match.group(1))):
        raise ValueError('Overlap validation episode number differs from its name')
    result.setdefault('ids',[f'member_{i:02d}' for i in range(members)])
    result.setdefault('phases',['plan']*frames)
    result.setdefault('source_timestamps',[None]*frames)
    if (len(result['ids'])!=members or len(set(result['ids']))!=members or
        len(result['phases'])!=frames or len(result['source_timestamps'])!=frames):
        raise ValueError('Overlap validation trajectory label lengths are inconsistent')
    return result


def resolve_config(config,trajectories,ground=None,*,check_noisy_overlap=True):
    if type(check_noisy_overlap) is not bool:raise ValueError('check_noisy_overlap must be boolean')
    _range_validation_frame_limit(config)
    partial_peak_rule(config)
    active_policy=handover_policy(config)
    # Preserve all original instrument validation without requesting old automatic
    # site selection for a new handover. Legacy trajectories still use that path.
    resolved,radar=_ORIGINAL['resolve_config'](config,[])
    for trajectory in trajectories:
        checked=range_validation_frame_count(resolved,len(trajectory['positions']))
        if ('frozen_range_validation_frame_limit' in trajectory and
            trajectory['frozen_range_validation_frame_limit']!=_range_validation_frame_limit(resolved)):
            raise ValueError('Source trajectory frozen range-validation window differs from RF config')
        name=trajectory['name'];stored=resolved.get('stations',{}).get(name,{})
        station=copy.deepcopy(stored) if stored.get('handover') is not None else dict(resolved['station_defaults'],**stored)
        _check_frozen_source(trajectory,station)
        h=validate_handover(station,len(trajectory['positions']),ground=ground,check_ground=station.get('handover') is not None)
        if h is None:
            if _limited_range_gate(resolved):
                if station.get('position_ned_m') is None:
                    raise ValueError('Frame-limited range validation requires an explicitly planned fixed station')
                generator.resolve_station(station,trajectory)
                resolved.setdefault('stations',{})[name]=station
                per=generator.episode_config(resolved,trajectory)
                # Form velocities and check RF physical limits over the full
                # trajectory before taking the required spectral prefix.
                geo=geometry(trajectory,per,radar)
                check=audit(per,{key:geo[key][:checked] for key in ('local','ranges','radial')},radar)
                if not check['passed']:
                    raise ValueError(f"{name}: fixed station fails range-peak check in required frames {check['failed_frames']}")
            else:
                with range_gate_context():resolved,radar=_ORIGINAL['resolve_config'](resolved,[trajectory])
            continue
        if active_policy is None or any(active_policy[key]!=h[key] for key in ('version','max_stations','min_segment_frames','overlap_frames')):
            raise ValueError('Frozen handover schedule differs from episode handover policy')
        resolved.setdefault('stations',{})[name]=station
        per=generator.episode_config(resolved,trajectory);geo=geometry(trajectory,per,radar)
        if range_policy(per):
            masks=required_station_frames(station,len(trajectory['positions']))
            for sid,mask in masks.items():
                mask[checked:]=False
                if not np.any(mask):continue
                subset={key:geo['station_geometries'][sid][key][mask] for key in ('local','ranges','radial')}
                check=audit(per,subset,radar)
                if not check['passed']:
                    failed=np.flatnonzero(mask)[check['failed_frames']].tolist()
                    raise ValueError(f'{name}: station {sid} fails handover range gate at frames {failed}')
            if check_noisy_overlap:
                # Planned and actually captured positions can differ. Recheck
                # the non-serving side of each overlap on this exact source
                # before any episode IQ is committed. Serving frames are still
                # checked by the normal transactional generation loop.
                probe=_signal_trajectory(trajectory)
                active=np.asarray(geo['station_ids'])
                for sid,mask in masks.items():
                    for frame in np.flatnonzero(mask&(active!=sid)):
                        frame=int(frame)
                        try:
                            iq,_=frame_signal(probe,frame,per,radar,geo,station_id=sid)
                            del iq
                        except ValueError as exc:
                            if 'noisy IQ failed' not in str(exc):raise
                            raise ValueError(f'{name}: station {sid} failed noisy handover overlap at frame {frame}: {exc}') from exc
    return resolved,radar


def frame_signal(trajectory,frame_index,config,radar,geo,station_id=None):
    station=config['station'];h=validate_handover(station,len(trajectory['positions']))
    if h is None:
        if station_id is not None:raise ValueError('Station override requires a frozen handover')
        return _frame_signal_with_window(trajectory,frame_index,config,radar,geo)
    active=station_for_frame(station,frame_index,h['frame_count'])
    if station_id is not None:
        active=next((site for site in h['stations'] if site['station_id']==station_id),None)
        if active is None:raise ValueError('Unknown station for handover validation')
        if not required_station_frames(station,h['frame_count'])[station_id][frame_index]:
            raise ValueError('Station probe is outside its service/overlap interval')
    sid=active['station_id']
    if 'station_geometries' in geo:local_geo=geo['station_geometries'][sid]
    else:
        local_geo,valid=per_station_geometry(trajectory,config,radar,active)
        if not valid[frame_index]:raise ValueError('Handover frame violates station physical limits')
    per=dict(config,station=active,seed=station_noise_seed(config,active))
    iq,row=_frame_signal_with_window(trajectory,frame_index,per,radar,local_geo)
    row.update(station_id=sid,array_basis_in_ned=local_geo['basis'].tolist(),
        station_handover_version=h['version'],noise_stream=h['noise_stream'],base_seed=config['seed'],station_noise_seed=per['seed'])
    return iq,row


def provenance(trajectory,config,*,frozen_backend=None):
    fingerprint,value=_ORIGINAL['provenance'](trajectory,config)
    h=validate_handover(config.get('station',{}))
    limited=_limited_range_gate(config)
    gpu=cuda_backend_identity() if frozen_backend is None else validate_frozen_cuda_backend(frozen_backend)
    if h is None and not limited and gpu is None:return fingerprint,value
    value=dict(value)
    if h is not None:
        value.update(model='segmented_monostatic_handover_point_scatterer_channel_iq',
            handover_implementation_sha256=handover_source_sha256(),station_noise_stream=h['noise_stream'])
    if limited:value.update(range_validation_wrapper_sha256=sha256(__file__),
                            range_validation_frame_limit=_range_validation_frame_limit(config))
    if gpu is not None:value['echo_backend']=gpu
    return hashlib.sha256(generator.canonical(value).encode()).hexdigest(),value










