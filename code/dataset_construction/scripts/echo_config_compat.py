"""Select per-episode RF settings without changing existing IQ provenance.

The builder may change defaults between runs. Existing IQ, including a worker's
partial output, retains its complete original instrument configuration. The
original generator remains responsible for validating every committed IQ file.
"""
from runtime_layout import directory as _directory
import copy
import hashlib
import json
import os
import re
import threading
from pathlib import Path


_CONFIG_CACHE_LOCK = threading.RLock()
_CONFIG_CACHE = None


def scope_episode_config(master, name):
    """Copy this episode's inputs without traversing other frozen stations.

    The returned tree is independently mutable. In particular it never exposes
    objects owned by the private file cache or the publishing coordinator.
    """
    if (not isinstance(master, dict) or not isinstance(master.get('stations', {}), dict)
            or not isinstance(master.get('station_defaults', {}), dict)):
        raise ValueError('Invalid echo configuration/station containers')
    scoped = {key: value for key, value in master.items() if key != 'stations'}
    stations = master.get('stations', {})
    scoped['stations'] = {name: stations[name]} if name in stations else {}
    return copy.deepcopy(scoped)


def _config_file_identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def read_episode_config(path, name):
    """Read a fresh episode config, caching one unchanged master privately.

    Atomic publication, in-place edits and symlink retargeting invalidate the
    cache. File-descriptor and path checks reject a read spanning a publication.
    Writers must still read their full master under the publishing lock; this
    cache is solely for per-episode readers and never returns the cached tree.
    """
    global _CONFIG_CACHE
    path = Path(path).absolute()
    with _CONFIG_CACHE_LOCK:
        identity = _config_file_identity(path.stat())
        if _CONFIG_CACHE is not None and _CONFIG_CACHE[:2] == (path, identity):
            return scope_episode_config(_CONFIG_CACHE[2], name)
        for _ in range(3):
            with path.open('rb') as stream:
                before = _config_file_identity(os.fstat(stream.fileno()))
                payload = stream.read()
                after = _config_file_identity(os.fstat(stream.fileno()))
            current = _config_file_identity(path.stat())
            if before == after == current:
                master = json.loads(payload)
                # Validate before caching; malformed containers are never
                # accepted merely because their file metadata is unchanged.
                result = scope_episode_config(master, name)
                _CONFIG_CACHE = (path, current, master)
                return result
        raise RuntimeError('Echo configuration changed repeatedly while reading: ' + str(path))


def _read(path):
    return json.loads(Path(path).read_text())


def echo_path(container,name):
    """The sole production layout: one mixed-IQ folder per visual episode."""
    if not isinstance(name,str) or re.fullmatch(r'episode_[0-9]{6,}',name) is None:
        raise ValueError('Invalid echo episode ID: '+str(name))
    return Path(container)/name/'echoes'


def find_echo_output(root, job, name):
    # Nested is canonical. Flat published/worker outputs are compatibility
    # inputs only; never silently pick one if two copies claim the episode.
    candidates=[]
    for path in (_directory(Path(root),'data')/name/'echoes',Path(root)/'echoes'/name,*worker_echo_outputs(job,name)):
        if (path.exists() or path.is_symlink()) and path not in candidates:candidates.append(path)
    if len(candidates) > 1:
        raise RuntimeError('Multiple partial IQ outputs require inspection: ' + name)
    return candidates[0] if candidates else None


def worker_echo_outputs(job,name):
    """Find both historical flat and current nested worker IQ, without writes."""
    result=[];folder=Path(job)/'workers'
    if not folder.is_dir():return result
    for worker in sorted(folder.iterdir()):
        if not worker.name.startswith(('gpu','echo')):continue
        for path in (worker/'data'/name/'echoes',worker/'echoes'/name):
            if path.exists() or path.is_symlink():result.append(path)
    return result


def verify_existing_echo_metadata(root, name, output, metadata, per_episode):
    """Check source/config/code provenance without reading every old IQ frame."""
    if metadata.get('provenance',{}).get('model')=='group_plus_observer_camera_optical_center_pipeline_v1':
        from optical_echoes import verify_existing_echo_metadata as verify_optical
        return verify_optical(root,name,output,metadata,per_episode)
    if metadata.get('provenance',{}).get('model')=='group_plus_observer_direct_channel_v2':
        from generate_observer_echoes import verify_existing_echo_metadata as verify_mixed
        return verify_mixed(root,name,output,metadata,per_episode)
    import generate_echoes as generator

    source = _directory(Path(root),'data') / name / 'frames.jsonl'
    source_meta = source.parent / 'metadata.json'
    if (metadata.get('provenance', {}).get('source') != 'actual'
            or Path(metadata.get('source_path', '')).resolve() != source.resolve()):
        raise ValueError(f'{output}: existing IQ must reference its original actual capture')
    capture = _read(source_meta)
    if not isinstance(capture, dict):
        raise ValueError(f'{source_meta}: invalid capture metadata')
    if capture.get('status') != 'complete':
        raise ValueError(f'{output}: existing IQ requires its complete original capture')
    if metadata.get('planned_frame_count') != capture.get('frame_count'):
        raise ValueError(f'{output}: existing IQ/capture frame count mismatch')
    trajectory = dict(source='actual', source_sha256=generator.digest_file(source),
                      metadata_sha256=generator.digest_file(source_meta))
    from generate_echoes_fast import provenance as verified_provenance
    # The multithreaded CPU coordinator must not mutate CUDA visibility/device
    # environment to inspect an existing GPU worker's provenance. Validate its
    # frozen software identity here; the child separately checks its live UUID.
    frozen_backend=metadata['provenance'].get('echo_backend')
    fingerprint, provenance = verified_provenance(trajectory, per_episode,frozen_backend=frozen_backend)
    if metadata.get('fingerprint') != fingerprint or metadata.get('provenance') != provenance:
        raise ValueError(f'{output}: source/config/code changed; refusing incompatible IQ resume')


def select_episode_config(root, job, name, master):
    """Return a fresh generator-input config and the unique old IQ directory."""
    config = scope_episode_config(master, name)
    plan_path = _directory(Path(root),'plans') / (name + '.json')
    plan = _read(plan_path) if plan_path.is_file() else {}
    if not isinstance(plan, dict) or not isinstance(plan.get('metadata', {}), dict):
        raise ValueError(f'{plan_path}: invalid plan metadata')
    if plan:
        config=preserve_plan_range_policy(config,plan)
    frozen = plan.get('metadata', {}).get('radar_station')
    configured = config.setdefault('stations', {}).get(name)
    if any(value is not None and not isinstance(value, dict) for value in (frozen, configured)):
        raise ValueError('Invalid frozen station: ' + name)
    if frozen is not None and configured is not None and frozen != configured:
        raise ValueError('Conflicting frozen station: ' + name)
    station = configured if configured is not None else frozen
    output = find_echo_output(root, job, name)
    if output is not None:
        metadata_path = output / 'metadata.json'
        if output.is_symlink() or not output.is_dir() or metadata_path.is_symlink() or not metadata_path.is_file():
            raise ValueError(f'Refusing unrelated IQ output: {output}')
        metadata = _read(metadata_path)
        if not isinstance(metadata, dict) or not isinstance(metadata.get('provenance'), dict):
            raise ValueError(f'{output}: invalid IQ provenance metadata')
        previous = metadata.get('provenance', {}).get('config')
        if not isinstance(previous, dict) or not isinstance(previous.get('station'), dict):
            raise ValueError(f'{output}: missing original IQ instrument configuration')
        previous = copy.deepcopy(previous)
        old_station = previous['station']
        if station is not None and station != old_station:
            raise ValueError('Conflicting frozen station in existing IQ: ' + name)
        verify_existing_echo_metadata(root, name, output, metadata, previous)
        config = previous
        station = config.pop('station')
        # episode_config() removes these two containers again, reproducing the
        # original per-episode config and fingerprint exactly.
        config['station_defaults'] = copy.deepcopy(station)
        config['stations'] = {}
    if station is not None:
        config.setdefault('stations', {})[name] = copy.deepcopy(station)
    return config, output


def preserve_plan_range_policy(config,plan):
    """A new peak-count rule must not reinterpret an already frozen plan."""
    result=copy.deepcopy(config)
    sampling=plan.get('metadata',{}).get('station_sampling_policy')
    if sampling is None:result.pop('station_sampling_policy',None)
    else:
        from joint_station_search import station_sampling_policy
        result['station_sampling_policy']=station_sampling_policy(dict(station_sampling_policy=sampling))
    dataset_policy=plan.get('metadata',{}).get('radar_dataset_policy')
    if dataset_policy is None:
        result.pop('radar_dataset_policy',None)
    elif dataset_policy=='unconstrained_detection_v1':
        result['radar_dataset_policy']=dataset_policy
    else:
        raise ValueError('Unknown frozen radar dataset policy')
    detectability=plan.get('metadata',{}).get('observer_detectability_policy')
    if detectability is not None:
        from plan_validation import observer_detectability_policy
        result['observer_detectability']=observer_detectability_policy(dict(result,observer_detectability=detectability))
    frozen=plan.get('metadata',{}).get('range_separation_policy')
    if frozen is not None:
        if not isinstance(frozen,dict):raise ValueError('Invalid frozen range separation policy')
        result['range_separation']=copy.deepcopy(frozen)
    else:
        # Plans predating this marker retain the original lower-only gate.
        result.setdefault('range_separation',{}).pop('peak_count_rule',None)
        result['range_separation'].pop('gate_source_sha256',None)
        result['range_separation'].pop('validation_frame_limit',None)
    station=plan.get('metadata',{}).get('radar_station',{})
    if isinstance(station,dict) and station.get('handover') is not None:
        from station_ground import validate_handover,handover_policy
        h=validate_handover(station,len(plan['frames']) if 'frames' in plan else None)
        saved=plan.get('metadata',{}).get('station_handover_policy')
        if saved is None:
            saved=dict(enabled=True,**{key:h[key] for key in ('version','max_stations','min_segment_frames','overlap_frames')})
        p=handover_policy(dict(station_handover=saved))
        if p is None or any(p[key]!=h[key] for key in ('version','max_stations','min_segment_frames','overlap_frames')):
            raise ValueError('Frozen plan handover policy differs from schedule')
        result['station_handover']=copy.deepcopy(saved)
    else:
        result.pop('station_handover',None)
    return result


def config_identity(config, name):
    """Ignore unrelated stations, while invalidating receipts on RF changes."""
    scoped = {key: value for key, value in config.items() if key not in ('stations', 'station_defaults')}
    scoped['station'] = dict(config.get('station_defaults', {}), **config.get('stations', {}).get(name, {}))
    payload = json.dumps(scoped, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_frozen_plan(plan, name, config):
    """Preflight frozen range scope and all-frame RF physics; never select a site."""
    import numpy as np
    from plan_validation import observer_detectability_policy,frozen_observer_detectability_policy,validate_observer_detectability_geometry
    requested=observer_detectability_policy(config)
    frozen=frozen_observer_detectability_policy(plan['metadata'])
    if requested is not None and frozen is None:
        raise ValueError('Frozen plan lacks observer detectability acceptance; generate a fresh plan')
    if frozen is not None:
        if requested!=frozen:raise ValueError('Frozen plan observer detectability policy differs from RF config')
        validate_observer_detectability_geometry([frame['group_positions_ned'] for frame in plan['frames']],
            [frame['observer_reference_ned'] for frame in plan['frames']],plan['metadata'],planning=True)
    from generate_echoes_fast import resolve_config,geometry

    station = dict(config.get('station_defaults', {}), **config.get('stations', {}).get(name, {}))
    if station.get('position_ned_m') is None:
        raise ValueError(f'{name}: existing plan has no frozen station; refusing implicit station search')
    frozen = plan.get('metadata', {}).get('radar_station')
    if frozen is not None and config.get('stations', {}).get(name) != frozen:
        raise ValueError('Conflicting frozen station: ' + name)
    # Keep historical unmarked stations unchanged. A newly declared AGL site
    # must still match the actual terrain before any capture or RF preflight,
    # including when the optional range-spectrum gate is disabled.
    from station_ground import validate_declared_station
    validate_declared_station(station)
    trajectory = dict(name=name, positions=np.asarray([frame['group_positions_ned'] for frame in plan['frames']]))
    resolved, radar = resolve_config(config, [trajectory])
    # resolve_config checks the frozen spectral window when enabled.
    # geometry also checks aliasing when that optional gate is disabled.
    from generate_echoes import episode_config
    geometry(trajectory, episode_config(resolved, trajectory), radar)
