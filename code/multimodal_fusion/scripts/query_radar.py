"""Deterministic, GT-free visual-ray queries into existing joint radar power."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys

import numpy as np
from tqdm import tqdm

from .common import atomic_json, clean, digest, sha_file
from .geometry import candidates, verify_same_base
from .radar import FEATURES, RadarVolume
from .v2g import profile, read_episode

PROJECT = Path(__file__).resolve().parents[3]
MODULE = Path(__file__).resolve().parents[1]
SCHEMA = 'visual_ray_radar_queries_v1'


def load_config(path):
    config = json.loads(Path(path).read_text())
    offsets = np.asarray(config['depth_offsets_sigma'], float)
    if offsets.ndim != 1 or not len(offsets) or not np.isfinite(offsets).all() or len(set(offsets)) != len(offsets):
        raise ValueError('depth_offsets_sigma must contain distinct finite offsets')
    for key in ('minimum_depth_m', 'contrast_floor_power'):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError('Expected positive finite ' + key)
    for key in ('allow_unverified_doppler_prior', 'require_calibrated_sigma'):
        if not isinstance(config[key], bool):
            raise ValueError('Expected boolean ' + key)
    for key in ('local_half_width_bins', 'background_half_width_bins'):
        widths = config[key]
        if len(widths) != 4 or any(type(w) is not int or w < 0 or w > maximum for w, maximum in zip(widths, (16, 19, 7, 7))):
            raise ValueError('Invalid nonduplicating native FFT window: ' + key)
    if any(a > b for a, b in zip(config['local_half_width_bins'], config['background_half_width_bins'])):
        raise ValueError('Background window must contain the local window')
    if type(config['slab_cache_entries']) is not int or not 1 <= config['slab_cache_entries'] <= 64:
        raise ValueError('slab_cache_entries must be between 1 and 64')
    return config


def implementation_sha():
    return digest({str(p.relative_to(MODULE)): sha_file(p) for p in sorted((MODULE/'scripts').glob('*.py'))})


def source_receipt(path, frame_idx, window):
    receipt_path = path.with_suffix('.json')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('schema') != 'radar_joint_power_v2' or receipt.get('frame_idx') != frame_idx or receipt.get('window') != window:
        raise ValueError('Radar frame/window receipt mismatch: ' + str(path))
    if any(not isinstance(receipt.get(key), str) or not re.fullmatch('[0-9a-f]{64}', receipt[key]) for key in ('source_iq_sha256', 'fingerprint')):
        raise ValueError('Radar receipt is missing its IQ/config SHA: ' + str(path))
    actual = sha_file(path)
    if receipt.get('h5_sha256') != actual:
        raise ValueError('Radar HDF5 SHA mismatch: ' + str(path))
    return receipt, dict(file=str(path), sha256=actual, receipt_sha256=sha_file(receipt_path))


def reusable(path, binding):
    """Only reuse an output whose own content and upstream binding still match."""
    try:
        record = json.loads(path.with_suffix('.json').read_text())
        content_sha = record.pop('content_sha256')
        if digest(record) != content_sha or record['schema'] != SCHEMA or record['binding'] != clean(binding):
            return None
        if sha_file(path) != record['npz_sha256']:
            return None
        return record['statistics']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_frame(path, frame, coordinate, source, radar, config, binding, uncertainty):
    members = frame['members']
    n, k = len(members), len(config['depth_offsets_sigma'])
    features = np.full((n, k, len(FEATURES)), np.nan)
    profiles = np.full((n, k, 40), np.nan, np.float32)
    queries = np.full((n, k, 4), np.nan)
    peaks = np.full((n, k, 4), np.nan)
    positions = np.full((n, k, 3), np.nan)
    depths = np.full((n, k), np.nan)
    radial = np.full((n, k), np.nan)
    flags = {name: np.zeros((n, k), bool) for name in ('candidate_valid', 'geometry_valid', 'peak_valid', 'doppler_prior_available', 'doppler_prior_used')}
    window_groups = np.full((n, k), -1, np.int32)
    records, stats = [], Counter(frames=1, members=n, candidates=n*k)
    for i, member in enumerate(members):
        if member['localization_valid']:
            proposals = candidates(member['ray_origin'], member['ray_direction'], member['depth_mean_m'], member['depth_std_m'],
                member['velocity'], member['velocity_valid'], config['depth_offsets_sigma'], radar.attrs['carrier_hz'], config['minimum_depth_m'])
        else:
            proposals = [dict(index=j,offset_sigma=offset,depth_m=np.nan,position=np.full(3,np.nan),query=np.full(4,np.nan),
                radial_velocity_m_s=None,velocity_prior_available=False,geometry_valid=False,reasons=[])
                for j,offset in enumerate(config['depth_offsets_sigma'])]
        group_ids, entries = {}, []
        for j, candidate in enumerate(proposals):
            if not member['localization_valid']:
                candidate['geometry_valid'] = False
                candidate['reasons'].append('visual_localization_invalid')
            feature, doppler_profile, peak, meta = radar.query(candidate)
            features[i, j], profiles[i, j], peaks[i, j] = feature, doppler_profile, peak
            positions[i, j], depths[i, j], queries[i, j] = candidate['position'], candidate['depth_m'], candidate['query']
            radial[i, j] = candidate['radial_velocity_m_s'] if candidate['radial_velocity_m_s'] is not None else np.nan
            for name in flags:
                flags[name][i, j] = meta['valid'] if name == 'candidate_valid' else meta[name]
            key = meta.pop('window_key', None)
            if key is not None:
                window_groups[i, j] = group_ids.setdefault(key, len(group_ids))
            entries.append(dict(index=j, offset_sigma=candidate['offset_sigma'], depth_m=candidate['depth_m'],
                query=candidate['query'], position_3d=candidate['position'], radial_velocity_m_s=candidate['radial_velocity_m_s'], **meta))
            stats['valid_candidates'] += int(meta['valid'])
            stats['peak_valid_candidates'] += int(meta['peak_valid'])
            stats['doppler_prior_used'] += int(meta['doppler_prior_used'])
            stats['full_doppler_candidates'] += int(meta['valid'] and not meta['doppler_prior_used'])
        stats['distinct_member_windows'] += len(group_ids)
        records.append(dict(**member, candidates=entries, distinct_query_windows=len(group_ids)))
    arrays = dict(
        track_ids=np.asarray([m['track_id'] for m in members], np.int64),
        track_uids=np.asarray([m['track_uid'] for m in members], dtype=str),
        detection_uids=np.asarray([m['detection_uid'] for m in members], dtype=str),
        depth_offsets_sigma=np.asarray(config['depth_offsets_sigma'], float), candidate_depth_m=depths,
        candidate_position_3d=positions, query_r_fD_u_v=queries, radial_velocity_m_s=radial,
        features=features, feature_valid=np.isfinite(features), feature_names=np.asarray([f[0] for f in FEATURES]),
        feature_units=np.asarray([f[1] for f in FEATURES]), peak_r_fD_u_v=peaks,
        doppler_profile_power=profiles, doppler_profile_valid=np.isfinite(profiles), window_group_ids=window_groups,
        ray_origin=np.asarray([m['ray_origin'] if m['ray_origin'] is not None else [np.nan]*3 for m in members], float).reshape(n, 3),
        ray_direction=np.asarray([m['ray_direction'] if m['ray_direction'] is not None else [np.nan]*3 for m in members], float).reshape(n, 3),
        depth_mean_m=np.asarray([m['depth_mean_m'] for m in members], float),
        depth_std_m=np.asarray([m['depth_std_m'] for m in members], float),
        velocity=np.asarray([m['velocity'] if m['velocity'] is not None else [np.nan]*3 for m in members], float).reshape(n, 3),
        velocity_valid=np.asarray([m['velocity_valid'] for m in members], bool),
        relation_context=np.asarray([m['relation_context'] for m in members], float).reshape(n, 14),
        relation_context_valid=np.asarray([m['relation_context_valid'] for m in members], bool),
        ae_valid=radar.ae, rd_valid=radar.rd, **flags)
    for name, axis in zip(('range_axis', 'doppler_axis', 'u_axis', 'v_axis'), radar.axes):
        arrays[name] = axis
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    result = dict(schema=SCHEMA, binding=binding, npz_sha256=sha_file(path), statistics=dict(stats),
        episode_id=frame['episode_id'], frame_idx=frame['frame_idx'], physical_time_s=frame['physical_time_s'],
        coordinate_frame='base_local', coordinate_transform=coordinate, uncertainty=uncertainty,
        radar_source=source, radar_processing=radar.attrs,
        radar_windows={name: np.asarray(value) for name, value in radar.handle['windows'].items()},
        spacing_y_m=float(radar.handle['spacing_y_m'][()]), spacing_z_m=float(radar.handle['spacing_z_m'][()]),
        feature_names=[f[0] for f in FEATURES], feature_units=[f[1] for f in FEATURES],
        relation_feature_names=frame['relation_feature_names'], config=config, members=records,
        semantics=dict(GT_used=False, trained_network=False, independent_member_echo_power=False,
            power='original linear FFT power; energy is discrete power-bin sum',
            sigma_candidates='proposal offsets; coverage is unverified unless upstream sigma is calibrated',
            velocity_axis_verified=radar.velocity_axis_verified,
            unverified_velocity_prior_opt_in=config['allow_unverified_doppler_prior'],
            interpolation='4D multilinear; positive-weight corners must all be valid; no resolution gain',
            doppler_profile='mean power over valid local range/u/v bins for each searched Doppler bin',
            doppler_shape='full-axis search uses circular mean/std; uniform circular mean/std is invalid; local search uses window moments',
            peak_offset_units=['m', 'Hz', 'direction cosine', 'direction cosine'],
            window_group_ids='same group within one member means identical discrete core window',
            array_ambiguity='forward hemisphere only; planar array front/back ambiguity remains'))
    result['content_sha256'] = digest(result)
    atomic_json(path.with_suffix('.json'), result)
    return dict(stats)


def process_episode(job):
    name = job['episode']
    try:
        frames, coordinate, files = read_episode(job['visual'], name)
        frames = [f for f in frames if f['frame_idx'] in job['frame_ids']]
        if len(frames) != len(job['frame_ids']):
            raise ValueError('Selected V2G frames are missing')
        statistics, artifacts = Counter(), []
        for frame in frames:
            if 'sigma_calibration' in job['config']:
                frame=dict(frame,members=[dict(member,depth_std_raw_m=member['depth_std_m'],
                    depth_std_m=member['depth_std_m']*job['config']['sigma_calibration']['scale'] if member['depth_std_m'] is not None else None)
                    for member in frame['members']])
            iq_sha, physical_config = None, None
            for window, directory in job['radar'].items():
                path = Path(directory)/name/f"frame_{frame['frame_idx']:05d}.h5"
                receipt, source = source_receipt(path, frame['frame_idx'], window)
                if iq_sha is not None and iq_sha != receipt['source_iq_sha256']:
                    raise ValueError('Rectangular and Hann inputs come from different IQ echoes')
                iq_sha = receipt['source_iq_sha256']
                if job['radar_metadata'][window]['sources'][name]['metadata_sha256'] != coordinate.get('extrinsics_sha256'):
                    raise ValueError('Radar and V2G belong to different episode metadata')
                binding = dict(implementation_sha256=job['implementation'], config_sha256=digest(job['config']),
                    visual_profile=job['profile'], visual_episode_sources=files, graph_sha256=frame['graph_sha256'],
                    radar=source, radar_summary_sha256=job['radar_metadata'][window]['sha256'])
                output = Path(job['output'])/window/name/f"frame_{frame['frame_idx']:05d}.npz"
                with RadarVolume(path, job['config']) as radar:
                    verify_same_base(coordinate, radar.attrs)
                    signature = digest(dict(carrier=radar.attrs['carrier_hz'], bandwidth=radar.attrs['bandwidth_hz'],
                        pri=radar.attrs['pulse_interval_s'], axes=radar.axes))
                    if physical_config is not None and physical_config != signature:
                        raise ValueError('Rectangular and Hann physical radar configurations differ')
                    physical_config = signature
                    for key in ('schema', 'fingerprint', 'source_iq_sha256', 'frame_idx', 'window'):
                        if radar.attrs.get(key) != receipt[key]:
                            raise ValueError('Radar HDF5/receipt identity differs: ' + key)
                    stat = reusable(output, binding)
                    if stat is not None:
                        statistics['reused_frames'] += 1
                    elif job['check_only']:
                        statistics['missing_or_stale_frames'] += 1
                        continue
                    else:
                        stat = write_frame(output, frame, coordinate, source, radar, job['config'], binding, job.get('uncertainty',job['profile']['uncertainty']))
                        statistics['written_frames'] += 1
                    statistics.update(stat)
                artifacts.append(str(output.relative_to(job['output'])))
        return dict(statistics=statistics, artifacts=artifacts, checked=len(frames)*len(job['radar']))
    except Exception as error:
        raise ValueError(f'{name}: {error}') from error


def episode_name(value):
    if value.isdigit():
        value = f'episode_{int(value):06d}'
    if not re.fullmatch(r'episode_\d{6}', value):
        raise argparse.ArgumentTypeError('Expected episode number or episode_XXXXXX')
    return value


def build_jobs(args, config, visual_profile):
    visual = Path(args.visual_root).resolve()
    output = Path(args.output).resolve()
    roots = dict(rectangular=Path(args.radar_rectangular).resolve(), hann=Path(args.radar_hann).resolve())
    roots = {key: str(path) for key, path in roots.items() if args.window == 'both' or args.window == key}
    for source in (visual, *(Path(p) for p in roots.values())):
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('Output must be separate from all source directories')
    metadata = {}
    for window, directory in roots.items():
        path = Path(directory)/'summary.json'
        summary = json.loads(path.read_text())
        if summary.get('schema') != 'radar_joint_power_v2' or summary.get('status') != 'complete' or summary['options']['window'] != window:
            raise ValueError('Radar processing is incomplete or belongs to another window: ' + directory)
        metadata[window] = dict(sources=summary['sources'], sha256=sha_file(path))
    available = sorted(p.name for p in (visual/'localization/prediction_results/current/predictions').glob('episode_*') if p.is_dir())
    episodes = args.episode or [e for e in available if int(e.split('_')[1]) >= args.start]
    if args.count is not None:
        episodes = episodes[:args.count]
    if not episodes or len(set(episodes)) != len(episodes) or not set(episodes) <= set(available):
        raise ValueError('Selected episodes are missing or duplicated')
    jobs, total = [], 0
    implementation = implementation_sha()
    for name in episodes:
        index = visual/'localization/prediction_results/current/predictions'/name/'frames.jsonl'
        ids = [r['frame_idx'] for r in map(json.loads, index.read_text().splitlines())]
        selected = ids if args.frame is None else [i for i in ids if i in args.frame]
        if not selected or (args.frame is not None and set(selected) != set(args.frame)):
            raise ValueError('Selected frames do not exist in ' + name)
        if any(name not in m['sources'] for m in metadata.values()):
            raise ValueError('Radar episode missing from its completion summary: ' + name)
        per_episode_metadata = {w:dict(sha256=m['sha256'],sources={name:m['sources'][name]}) for w,m in metadata.items()}
        jobs.append(dict(episode=name, frame_ids=selected, visual=str(visual), output=str(output), config=config,
            radar=roots, radar_metadata=per_episode_metadata, profile=visual_profile, implementation=implementation, check_only=args.check_only))
        total += len(selected)*len(roots)
    return jobs, total, len(available)


def run(args):
    config = load_config(args.config)
    visual_profile = profile(args.visual_root)
    uncertainty=visual_profile['uncertainty']
    certificate=getattr(args,'sigma_calibration_file',None)
    if certificate:
        if uncertainty.get('status')=='calibrated':
            raise ValueError('Upstream sigma is already calibrated; refusing to apply a second OOF scale')
        certificate=Path(certificate);calibration=json.loads(certificate.read_text())
        checksum=calibration.pop('content_sha256')
        if digest(calibration)!=checksum or calibration.get('status')!='calibrated' or calibration.get('validation_used_for_fit') is not False:
            raise ValueError('Invalid TRAIN OOF sigma calibration certificate')
        manifest=json.loads((Path(args.visual_root)/'localization/prediction_results/current/manifest.json').read_text())
        current=json.loads((Path(manifest.get('binding',manifest)['phase_output'])/'manifest.json').read_text())
        if any(calibration.get(key)!=current[key] for key in ('checkpoint_sha','detector_sha')):
            raise ValueError('Sigma calibration belongs to another visual model')
        if calibration.get('protocol_sha256')!=current.get('protocol_sha256'):
            raise ValueError('Sigma calibration belongs to another capture protocol')
        splits=json.loads(Path(calibration['split_manifest_file']).read_text())
        if digest(splits)!=calibration.get('split_manifest_digest'):
            raise ValueError('Sigma calibration split manifest changed')
        fit=set(calibration['fit_episode_ids'])
        if not fit or not fit<=set(splits['splits']['train']) or fit&set(splits['splits'].get('validation',[])):
            raise ValueError('Sigma calibration fit includes non-TRAIN episodes')
        scale=calibration['scale']
        if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid sigma scale')
        for path,sha in calibration['sources'].items():
            if sha_file(path)!=sha:raise ValueError('Sigma calibration source changed: '+path)
        config['sigma_calibration']=dict(file=str(certificate.resolve()),sha256=sha_file(certificate),scale=scale,certificate_content_sha256=checksum)
        uncertainty=dict(status='calibrated',scale=scale,source='TRAIN depth-head OOF',certificate_sha256=checksum)
    calibrated = uncertainty.get('status') == 'calibrated'
    if config['require_calibrated_sigma'] and not calibrated:
        raise ValueError('Upstream visual depth sigma has not been calibrated')
    jobs, total, available = build_jobs(args, config, visual_profile)
    for job in jobs:job['uncertainty']=uncertainty
    output = Path(args.output).resolve()
    if not args.check_only:
        output.mkdir(parents=True, exist_ok=True)
    lock_path = output/'.queries.lock'
    lock = None
    started = False
    try:
        if not args.check_only or lock_path.exists():
            lock = lock_path.open('rb' if args.check_only else 'a+b')
            try:
                fcntl.flock(lock, (fcntl.LOCK_SH if args.check_only else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Output is occupied by another query process: ' + str(output)) from None
        scope = dict(episodes=[job['episode'] for job in jobs], frame_filter=args.frame,
            all_published_episodes=len(jobs)==available, all_frames_in_selected_episodes=args.frame is None,
            windows=list(jobs[0]['radar']), selected_frame_window_tasks=total)
        if not args.check_only:
            atomic_json(output/'summary.json', dict(schema=SCHEMA, status='running', scope=scope))
            started = True
        print(f"[queries] {len(jobs)} episodes, {total} frame/window tasks; sigma={visual_profile['uncertainty'].get('status')}; workers={min(args.workers,len(jobs))}", flush=True)
        print(f"[queries] Missing velocity uses the full Doppler axis; unverified-axis narrow search opt-in={config['allow_unverified_doppler_prior']}; no training.", flush=True)
        stats, artifacts = Counter(), []
        with tqdm(total=total, desc='Joint radar queries', unit='frame') as progress:
            if args.workers == 1:
                results = map(process_episode, jobs)
                for result in results:
                    stats.update(result['statistics']);artifacts.extend(result['artifacts'])
                    progress.update(result['checked']);progress.set_postfix(reused=stats['reused_frames'], missing=stats['missing_or_stale_frames'])
            else:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=multiprocessing.get_context('spawn')) as pool:
                    futures = [pool.submit(process_episode, job) for job in jobs]
                    try:
                        for future in as_completed(futures):
                            result = future.result()
                            stats.update(result['statistics']);artifacts.extend(result['artifacts'])
                            progress.update(result['checked']);progress.set_postfix(reused=stats['reused_frames'], missing=stats['missing_or_stale_frames'])
                    except BaseException:
                        for future in futures:future.cancel()
                        raise
        if profile(args.visual_root) != visual_profile:
            raise ValueError('V2G upstream changed during processing; rerun with stable inputs')
        if any(sha_file(Path(directory)/'summary.json')!=jobs[0]['radar_metadata'][window]['sha256'] for window,directory in jobs[0]['radar'].items()):
            raise ValueError('Radar upstream changed during processing; rerun with stable inputs')
        if implementation_sha()!=jobs[0]['implementation']:
            raise ValueError('Query implementation changed during processing; rerun after code is stable')
        summary = dict(schema=SCHEMA, status='complete' if not stats['missing_or_stale_frames'] else 'incomplete',
            scope=scope, statistics=dict(stats),
            implementation_sha256=implementation_sha(), config=config, visual_profile=visual_profile,
            output_directory=str(output), artifacts=sorted(artifacts), GT_used=False, trained_network=False)
        if not args.check_only:
            atomic_json(output/'summary.json', summary)
        print(json.dumps(clean(dict(output=str(output), status=summary['status'], **dict(stats))), ensure_ascii=False), flush=True)
        return 0 if not stats['missing_or_stale_frames'] else 1
    except BaseException as error:
        if started:
            atomic_json(output/'summary.json', dict(schema=SCHEMA, status='failed', scope=scope, error=str(error)))
        raise
    finally:
        if lock is not None:lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(MODULE/'configs/queries.json'))
    parser.add_argument('--sigma-calibration-file',help='Verified compatible TRAIN OOF scale receipt; changes invalidate D1/D2 evidence')
    parser.add_argument('--visual-root', default=str(PROJECT/'results/uav_vision'))
    parser.add_argument('--radar-rectangular', default=str(PROJECT/'results/BS_echo/radar_spectra'))
    parser.add_argument('--radar-hann', default=str(PROJECT/'results/BS_echo/radar_spectra_hann'))
    parser.add_argument('--output', default=str(PROJECT/'results/joint_processing/radar_queries'))
    parser.add_argument('--window', choices=('rectangular', 'hann', 'both'), default='both')
    parser.add_argument('--workers', type=int, default=8, help='CPU episode workers; bounded local HDF5 reads')
    parser.add_argument('--episode', action='append', type=episode_name, help='Repeatable; number or episode_XXXXXX')
    parser.add_argument('--frame', action='append', type=int, help='Repeatable frame index within each selected episode')
    parser.add_argument('--start', type=int, default=1, help='First episode number if --episode is absent')
    parser.add_argument('--count', type=int, help='Maximum selected episodes')
    parser.add_argument('--check-only', action='store_true', help='Verify selected source/output hashes without writing')
    args = parser.parse_args(argv)
    if args.workers < 1 or args.start < 1 or (args.count is not None and args.count < 1) or (args.frame is not None and (min(args.frame) < 0 or len(set(args.frame)) != len(args.frame))):
        parser.error('workers/start/count must be positive; frame indices nonnegative and distinct')
    try:
        return run(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'[queries] Error: {error}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
