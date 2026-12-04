#!/usr/bin/env python3
"""Export RD, AE and joint power plus one paired PNG per IQ frame."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import h5py
import numpy as np
from tqdm import tqdm
from spectra import IQ_AXES, JOINT_SHAPE, JOINT_CHUNKS, sampling_grid, window_vectors, projections
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[3]/'results/BS_echo/.cache/echo_processing/matplotlib'))
from plotting import save_pair

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
SCHEMA = 'radar_joint_power_v2'
FRAME_BUDGET_BYTES = 4 * int(np.prod(JOINT_SHAPE)) + 1024**2


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def real(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('Use real paths without symbolic links: '+str(path))
    return path.resolve()


def save_spectra(path, iq, instrument, window, identity):
    grid = sampling_grid(instrument)
    windows = window_vectors(window)
    with h5py.File(path, 'w') as out:
        out.attrs.update(identity, window_mode=window, iq_axes=','.join(IQ_AXES),
                         iq_shape=instrument['iq_shape'], spatial_fft_shape=JOINT_SHAPE[2:],
                         carrier_hz=instrument['carrier_hz'],
                         bandwidth_hz=instrument['bandwidth_hz'], pulse_interval_s=instrument['pulse_interval_s'],
                         station_position_ned_m=instrument['station_position_ned_m'],
                         array_basis_in_ned=instrument['array_basis_in_ned'],
                         physical_velocity_axis_verified=False,
                         angle_mapping='forward hemisphere; planar array has front/back ambiguity',
                         window_normalization='each applied window has unit mean',
                         fft_normalization='range IFFT /128; Doppler FFT /40; spatial FFT /(16*16)',
                         rd_reduction='sum over ae_valid, multiplied by delta_u * delta_v',
                         ae_reduction='sum over range and Doppler',
                         joint_valid_rule='rd_valid[:, :, None, None] & ae_valid[None, None, :, :]')
        for key, values in grid.items():
            out.create_dataset(key, data=values)
        for key, unit in [('range_axis', 'm'), ('doppler_axis', 'Hz'), ('u_axis', '1'), ('v_axis', '1')]:
            out[key].attrs['units'] = unit
        out['ae_valid'].attrs['axes'] = 'u,v'
        out['rd_valid'].attrs['axes'] = 'range,doppler'
        applied = out.create_group('windows')
        for name, vector in zip(IQ_AXES, windows):
            applied.create_dataset(name, data=vector)
        joint = out.create_dataset('joint_power', shape=JOINT_SHAPE, dtype='float32',
                                   chunks=JOINT_CHUNKS, fletcher32=True)
        joint.attrs['axes'] = 'range,doppler,u,v'
        rd, ae = projections(iq, grid, windows, joint)
        out.create_dataset('rd_power', data=rd).attrs['axes'] = 'range,doppler'
        out.create_dataset('ae_power', data=ae).attrs['axes'] = 'u,v'
    return dict(grid, rd_power=rd, ae_power=ae)


def process_frame(job):
    path, expected, instrument, options, destination, fingerprint, index, check, overwrite = job
    path, destination = real(path), real(destination)
    raw = path.read_bytes()
    iq_sha = sha_bytes(raw)
    if expected != iq_sha:
        raise ValueError('Source IQ checksum differs: '+str(path))
    name = f'frame_{index:05d}'
    spectra, png, receipt = destination/(name+'.h5'), destination/(name+'.png'), destination/(name+'.json')
    for artifact in (spectra, png, receipt):
        if artifact.is_symlink(): raise ValueError('Unexpected output symbolic link: '+str(artifact))
    previous = json.loads(receipt.read_text()) if receipt.exists() else None
    identity = dict(schema=SCHEMA, fingerprint=fingerprint, source_iq_sha256=iq_sha,
                    frame_idx=index, window=options['window'])
    if previous and all(previous.get(k) == v for k, v in identity.items()):
        if (spectra.is_file() and png.is_file() and sha_file(spectra) == previous.get('h5_sha256')
                and sha_file(png) == previous.get('png_sha256')):
            return 'reused'
    if check:
        raise ValueError('Missing, changed or incomplete spectrum output: '+str(destination/name))
    if (destination/(name+'.npz')).exists():
        raise ValueError('Legacy NPZ found; choose a separate HDF5 output directory: '+str(destination))
    if previous and not overwrite:
        raise ValueError('Existing spectrum differs; inspect or use --overwrite: '+str(receipt))
    iq = np.load(io.BytesIO(raw), allow_pickle=False)
    destination.mkdir(parents=True, exist_ok=True)
    spectra_tmp, png_tmp = destination/(name+'.h5.tmp'), destination/(name+'.png.tmp')
    if spectra_tmp.is_symlink() or png_tmp.is_symlink():
        raise ValueError('Unexpected temporary output symbolic link: '+str(destination/name))
    try:
        maps = save_spectra(spectra_tmp, iq, instrument, options['window'], identity)
        save_pair(png_tmp, maps, f"{destination.name}/{name} ({options['window']})",
                  options['display_dynamic_range_db'], options['angle_bins'])
        hashes = dict(h5_sha256=sha_file(spectra_tmp), png_sha256=sha_file(png_tmp))
        os.replace(spectra_tmp, spectra)
        os.replace(png_tmp, png)
        write_json(receipt, dict(identity, **hashes))
    finally:
        spectra_tmp.unlink(missing_ok=True)
        png_tmp.unlink(missing_ok=True)
    return 'written'


def main(default_window='rectangular'):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, default=WORKSPACE/'data')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--config', type=Path, default=ROOT/'configs/processing.json')
    p.add_argument('--window', choices=('rectangular', 'hann'), default=default_window)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--start', type=int, default=1)
    p.add_argument('--count', type=int)
    p.add_argument('--episode', action='append')
    p.add_argument('--frame', type=int, action='append')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--no-progress', action='store_true')
    a = p.parse_args()
    if not 1 <= a.workers <= 64 or a.start < 1 or (a.count is not None and a.count < 1):
        p.error('Positive start/count and 1..64 workers required')
    default_output = 'radar_spectra_hann' if a.window == 'hann' else 'radar_spectra'
    source, output = real(a.input_dir), real(a.output_dir or WORKSPACE/'results/BS_echo'/default_output)
    if source == output or output.is_relative_to(source) or source.is_relative_to(output):
        p.error('Input and output directories must be separate')
    options = json.loads(a.config.read_text())
    if (set(options) != {'angle_bins', 'display_dynamic_range_db'}
            or type(options['angle_bins']) is not int or not 3 <= options['angle_bins'] <= 721
            or not np.isfinite(options['display_dynamic_range_db']) or options['display_dynamic_range_db'] <= 0):
        p.error('Invalid spectrum configuration')
    options['window'] = a.window
    folders = sorted(source.glob('episode_*'))
    if a.episode:
        requested = set(a.episode)
        if any(Path(n).name != n for n in requested): p.error('Invalid episode name')
        folders = [f for f in folders if f.name in requested]
        if {f.name for f in folders} != requested: p.error('Requested episode is missing')
    else:
        folders = [f for f in folders if f.name[8:].isdigit() and int(f.name[8:]) >= a.start
                   and (a.count is None or int(f.name[8:]) < a.start+a.count)]
        if a.count is not None and len(folders) != a.count: p.error('Requested episode coverage is incomplete')
    if not folders: p.error('No episodes selected')
    sources, jobs = {}, []
    software = {name: sha_file(ROOT/'scripts'/name) for name in ('process_echoes.py', 'spectra.py', 'plotting.py')}
    migration = json.loads((ROOT/'configs/path_migration.json').read_text())
    if software['process_echoes.py'] == migration['current_sha']:
        software['process_echoes.py'] = migration['previous_sha']
    for folder in tqdm(folders, desc='Checking inputs', disable=a.no_progress, unit='episode'):
        echo = real(folder/'echoes')
        metadata_raw, rows_raw = (echo/'metadata.json').read_bytes(), (echo/'frames.jsonl').read_bytes()
        meta = json.loads(metadata_raw)
        rows = [json.loads(s) for s in rows_raw.splitlines() if s.strip()]
        if (meta.get('status') != 'complete' or len(rows) != meta.get('frame_count') or not rows
                or [r['frame_idx'] for r in rows] != list(range(len(rows)))):
            raise ValueError('Incomplete IQ manifest: '+str(echo))
        if meta.get('frames_sha256') and meta['frames_sha256'] != sha_bytes(rows_raw):
            raise ValueError('IQ manifest checksum differs: '+str(echo))
        if tuple(meta.get('iq_axes', ())) != IQ_AXES:
            raise ValueError('Unexpected IQ axis order: '+str(echo))
        instrument = {key: meta['provenance']['config'][key]
                      for key in ('iq_shape', 'carrier_hz', 'bandwidth_hz', 'pulse_interval_s')}
        for key in ('spacing_y_m', 'spacing_z_m'):
            instrument[key] = meta['provenance']['config'].get(key)
        for key in ('station_position_ned_m', 'array_basis_in_ned'):
            instrument[key] = meta[key]
        sampling_grid(instrument)
        binding = dict(metadata_sha256=sha_bytes(metadata_raw), frames_sha256=sha_bytes(rows_raw))
        sources[folder.name] = binding
        fingerprint = sha_bytes(json.dumps(dict(schema=SCHEMA, instrument=instrument, source=binding,
                                               options=options, software=software), sort_keys=True).encode())
        selected = rows if a.frame is None else [r for r in rows if r['frame_idx'] in a.frame]
        if a.frame is not None and {r['frame_idx'] for r in selected} != set(a.frame):
            p.error('Requested frame is missing in '+folder.name)
        for row in selected:
            relative = Path(row['iq_path'])
            if relative.is_absolute() or '..' in relative.parts: raise ValueError('Invalid IQ path')
            path = real(echo/relative)
            if not path.is_relative_to(echo) or not path.is_file(): raise ValueError('Missing IQ '+str(path))
            jobs.append((str(path), row['iq_sha256'], instrument, options, str(output/folder.name),
                         fingerprint, row['frame_idx'], a.check_only, a.overwrite))
    if a.check_only and not output.is_dir(): raise ValueError('Output directory does not exist')
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.processing.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        workers = min(a.workers, len(jobs))
        if not a.check_only:
            missing = sum(not (Path(job[4])/f'frame_{job[6]:05d}.h5').is_file() for job in jobs)
            reserve = min(workers, len(jobs) - missing) if a.overwrite else 0
            required = (missing + reserve) * FRAME_BUDGET_BYTES
            available = shutil.disk_usage(output).free
            print(f'[{a.window}] HDF5 new/replacement budget: {required/1024**3:.2f} GiB; '
                  f'free: {available/1024**3:.2f} GiB', flush=True)
            if required > available:
                raise ValueError('Insufficient disk space for selected frames')
        state = dict(schema=SCHEMA, status='running', source_directory=str(source), output_directory=str(output),
                     options=options, code_sha256=software, episodes=len(folders), frames=len(jobs),
                     completed_frames=0, reused_frames=0, sources=sources, started_unix=time.time(),
                     joint_shape=JOINT_SHAPE, physical_velocity_axis_verified=False)
        summary = output/'summary.json'
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool, tqdm(
                    total=len(jobs), desc=f'{a.window} RD + AE + joint', unit='frame', disable=a.no_progress) as bar:
                pending, cursor = {}, iter(jobs)
                def submit():
                    for _ in range(2*workers-len(pending)):
                        job = next(cursor, None)
                        if job is None: break
                        pending[pool.submit(process_frame, job)] = job
                submit()
                last = 0
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.pop(future)
                        result = future.result()
                        state['completed_frames'] += 1
                        state['reused_frames'] += result == 'reused'
                        bar.update()
                    if not a.check_only and time.monotonic()-last > 1:
                        write_json(summary, state); last = time.monotonic()
                    submit()
            for name, binding in sources.items():
                echo = source/name/'echoes'
                if (sha_file(echo/'metadata.json') != binding['metadata_sha256']
                        or sha_file(echo/'frames.jsonl') != binding['frames_sha256']):
                    raise ValueError('Source manifests changed during processing: '+name)
            state.update(status='complete', finished_unix=time.time())
        except BaseException as error:
            state.update(status='failed', error=str(error), finished_unix=time.time())
            raise
        finally:
            if not a.check_only:
                write_json(summary, state)
    print(json.dumps({k: state[k] for k in ('status', 'episodes', 'frames', 'reused_frames', 'output_directory')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
