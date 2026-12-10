"""Validate and publish a complete new batch; recover directory exchanges by inode.

No IQ/metadata bytes are rewritten. Old trees are removed only after every new
target is installed and the durable commit receipt has been written.
"""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from plan_preview_paths import check_real_path

SCHEMA = 'rendered_optical_center_dataset_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    check_real_path(Path(path))
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def identity(path):
    path = Path(path)
    check_real_path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return [stat.st_dev, stat.st_ino]


def relative(root, name):
    name = Path(name)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError('Artifact path escaped its dataset: ' + str(name))
    result = Path(root) / name
    check_real_path(result)
    return result


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def episode_inventory(data, name, *, decode=True, verified_files=None):
    """Content proof, independent of historical generator working directories."""
    import numpy as np
    from PIL import Image
    folder = data / name
    metadata = read(folder / 'metadata.json')
    capture = rows(folder / 'frames.jsonl')
    echo = read(folder / 'echoes/metadata.json')
    iq_rows = rows(folder / 'echoes/frames.jsonl')
    indices = list(range(len(capture)))
    if (not capture or metadata.get('status') != 'complete' or echo.get('status') != 'complete'
            or metadata.get('frame_count') != len(capture) or echo.get('frame_count') != len(capture)
            or [row['frame_idx'] for row in capture] != indices
            or [row['frame_idx'] for row in iq_rows] != indices):
        raise ValueError('Incomplete RGB/IQ frame coverage: ' + name)
    files = {key: sha(folder / key) for key in (
        'metadata.json', 'frames.jsonl', 'echoes/metadata.json', 'echoes/frames.jsonl')}
    if verified_files is not None and any(verified_files.get(str(folder / key)) != value for key, value in files.items()):
        raise ValueError('Verified metadata identity differs: ' + name)
    provenance = echo['provenance']
    if (echo.get('frames_sha256') != files['echoes/frames.jsonl']
            or provenance.get('source_capture_frames_sha256') != files['frames.jsonl']
            or provenance.get('source_capture_metadata_sha256') != files['metadata.json']):
        raise ValueError('IQ/capture source binding differs: ' + name)
    config = provenance['config']
    if config['iq_shape'] != [40, 128, 16, 16] or config['bandwidth_hz'] != 64e6:
        raise ValueError('Expected the new 64MHz / 128-point instrument: ' + name)
    rgb = []
    for frame, iq_row in zip(capture, iq_rows):
        path = relative(folder, frame['rgb_path'])
        stat = path.stat()
        checksum = sha(path) if verified_files is None else verified_files[str(path)]
        if not isinstance(checksum, str) or len(checksum) != 64:
            raise ValueError('Missing verified RGB checksum: ' + str(path))
        rgb.append(dict(path=frame['rgb_path'], sha256=checksum, size=stat.st_size,
                        device=stat.st_dev, inode=stat.st_ino, mtime_ns=stat.st_mtime_ns))
        if decode and verified_files is None:
            with Image.open(path) as picture:
                picture.load()
                if picture.size != tuple(metadata['resolution']):
                    raise ValueError('RGB resolution differs: ' + str(path))
        iq_path = relative(folder / 'echoes', iq_row['iq_path'])
        checksum = sha(iq_path) if verified_files is None else verified_files[str(iq_path)]
        if checksum != iq_row['iq_sha256']:
            raise ValueError('IQ checksum differs: ' + str(iq_path))
        if decode and verified_files is None:
            iq = np.load(iq_path, allow_pickle=False, mmap_mode='r')
            if iq.shape != (40, 128, 16, 16) or not np.iscomplexobj(iq) or not np.isfinite(iq).all():
                raise ValueError('Invalid complex IQ: ' + str(iq_path))
    return dict(frames=len(capture), files=files, rgb=rgb,
                plan_sha256=sha(data / 'plans' / (name + '.json')))


def file_stamp(path):
    check_real_path(Path(path))
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def inventory_stamp(data, name):
    """Cheap file identities, including ctime; never read image/IQ payloads."""
    folder = data / name
    capture, echoes = rows(folder / 'frames.jsonl'), rows(folder / 'echoes/frames.jsonl')
    rgb = [row['rgb_path'] for row in capture]
    iq = [row['iq_path'] for row in echoes]
    if (len(set(rgb)) != len(rgb) or len(set(iq)) != len(iq)
            or sorted('rgb/' + p.name for p in (folder / 'rgb').iterdir()) != sorted(rgb)
            or sorted('iq/' + p.name for p in (folder / 'echoes/iq').iterdir()) != sorted(iq)):
        raise ValueError('RGB/IQ inventory differs: ' + name)
    files = [data / 'plans' / (name + '.json')]
    files += [folder / key for key in ('metadata.json', 'frames.jsonl', 'rgb',
                                      'echoes/metadata.json', 'echoes/frames.jsonl', 'echoes/iq')]
    files += [relative(folder, key) for key in rgb]
    files += [relative(folder / 'echoes', key) for key in iq]
    return [(str(path), file_stamp(path)) for path in files]


def publication_source_aliases(root):
    """Only the exact audited publisher-only change may reuse old QA proofs.

    Generator/validator/config/data identities are never substituted. Historical
    receipts remain untouched; this only accounts for the old cache including
    the publisher's own source file among its validation dependencies.
    """
    target = Path(__file__).resolve()
    current, checksum = file_stamp(target), sha(target)
    aliases = []
    for path in (root / 'reports/resume_verification_upgrade').glob('*/transaction.json'):
        record = read(path)
        if record.get('status') != 'complete' or record.get('kind') != 'publication_reuse_verified_payloads_v1':
            continue
        entries = [item for item in record.get('changes', []) if item.get('path') == str(target)]
        if len(entries) != 1:
            continue
        item = entries[0]
        if (item.get('after_stat') != current or item.get('after_sha256') != checksum
                or sha(Path(item['before'])) != item['before_sha256']
                or sha(Path(item['after'])) != checksum):
            continue
        old, new = record['old_identity'], record['new_identity']
        if {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)} != {str(target)}:
            continue
        before_stat = item.get('before_stat')
        if isinstance(before_stat, list) and len(before_stat) == 6:
            aliases.append((str(target), before_stat))
    return aliases


def receipt_matches(root, job, name, stamp, aliases):
    from render_planning import digest, resume_check_matches
    path = job / name / 'resume_checks/echo.json'
    schema = 'production_echo_stat_resume_v1'
    if resume_check_matches(path, schema, digest(stamp)):
        return True
    # stamp = ((ready_stamp, output_path, library_versions, IQ_stats), receipt_hash)
    # ready_stamp = (validation_sources, capture_receipt_hash, input_stats)
    for target, previous in aliases:
        payload, receipt_hash = stamp
        ready = payload[0]
        environment = [(path, previous if path == target else stat) for path, stat in ready[0]]
        old_ready = (environment, *ready[1:])
        historical = ((old_ready, *payload[1:]), receipt_hash)
        if resume_check_matches(path, schema, digest(historical)):
            return True
    return False


def checked_inventory(root, data, job, name, expected, aliases):
    """Reuse exact producer validation, falling back only for this episode."""
    from build_dataset import _echo_stamp
    before = inventory_stamp(data, name)
    trusted, proof = None, None
    try:
        candidate = _echo_stamp(root, job, name)
        receipt = read(job / name / 'phase_state.json')['echo']
        if (receipt.get('status') == 'passed' and receipt.get('frames') == expected['frames']
                and receipt.get('outputs', {}).get('frames') == expected['frames']
                and receipt_matches(root, job, name, candidate, aliases)):
            trusted = receipt['outputs']['files']
            proof = candidate
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass  # Missing or stale proof is never permission to skip content checks.
    item = episode_inventory(data, name, verified_files=trusted)
    if item['frames'] != expected['frames']:
        raise ValueError('Production frame count differs from frozen plan: ' + name)
    plan_sha = expected['plan_receipt']['inputs']['plan']
    if item['plan_sha256'] != plan_sha:
        raise ValueError('Published plan differs from authenticated plan: ' + name)
    qualification = expected.get('render_qualification')
    if qualification:
        inputs = qualification['inputs']
        if (item['files']['metadata.json'] != inputs['metadata_sha256']
                or item['files']['frames.jsonl'] != inputs['frames_sha256']):
            raise ValueError('Published capture metadata differs from qualification: ' + name)
        recorded = inputs['rgb']
        if ({row['path']: row['sha256'] for row in item['rgb']}
                != {path: value['sha256'] for path, value in recorded.items()}):
            raise ValueError('Published RGB differs from rendered qualification: ' + name)
    if before != inventory_stamp(data, name) or (proof is not None and proof != _echo_stamp(root, job, name)):
        raise ValueError('Publication inputs changed during verification: ' + name)
    return item, before, trusted is not None


class PublicationProgress:
    def __init__(self, root, total, workers):
        self.path = root / 'reports/publication_progress.json'
        self.value = dict(stage='verify', status='running', pid=os.getpid(), total=total,
                          completed=0, reused=0, full_checks=0, workers=workers,
                          started_unix=time.time())
        self.last = 0.
        self.update(force=True)

    def update(self, *, force=False, **values):
        self.value.update(values)
        now = time.monotonic()
        if force or now - self.last >= 1.:
            self.last = now
            self.value['updated_unix'] = time.time()
            write(self.path, self.value)


def prepare(root, workspace, contract, *, workers=4):
    """Called only after full RGB and mixed-IQ production checks pass."""
    from tqdm import tqdm
    names = sorted(contract['episodes'])
    status = read(root / 'reports/production_000001_1000/status.json')
    if (names != [f'episode_{n:06d}' for n in range(1, 1001)]
            or status.get('status') != 'complete' or status.get('completed') != 1000
            or status.get('core_complete') is not True
            or any(status.get('phase_counts',{}).get(phase,{}).get('passed')!=1000 for phase in ('plan','capture','echo'))):
        raise ValueError('Overwrite requires all 1000 episodes with complete validated RGB and mixed IQ')
    data = root / 'data'
    if sorted(p.name for p in data.glob('episode_*')) != names:
        raise ValueError('Staging episode coverage differs')
    (data / 'plans').mkdir(exist_ok=True)
    total = sum(item['frames'] for item in contract['episodes'].values())
    if not 1 <= workers <= 16:
        raise ValueError('Publication workers must be between 1 and 16')
    marker = read(root / 'production_workspace.json')
    if (marker.get('implementation_identity') != contract['implementation_identity']
            or status.get('implementation_identity') != contract['implementation_identity']):
        raise ValueError('Publication software differs from the frozen production contract')
    aliases = publication_source_aliases(root)
    progress = PublicationProgress(root, len(names), workers)
    job = root / 'reports/production_000001_1000'
    records, payloads, stamps = {}, [], {}
    reused = 0
    def verify(name):
        destination = data / 'plans' / (name + '.json')
        plan = root / 'plans' / (name + '.json')
        if not destination.is_file() or sha(destination) != sha(plan):
            shutil.copyfile(plan, destination)
        return checked_inventory(root, data, job, name, contract['episodes'][name], aliases)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(verify, name): name for name in names}
            try:
                with tqdm(total=len(names), desc='Publication checks', unit='episode') as bar:
                    for future in as_completed(futures):
                        name = futures[future]
                        records[name], stamps[name], cached = future.result()
                        reused += int(cached)
                        bar.update(1)
                        progress.update(completed=len(records), reused=reused,
                                        full_checks=len(records)-reused)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        # No payload re-read: catch changes to an earlier episode while later
        # episodes were checked, before committing a replacement of live data.
        progress.update(force=True, stage='finalize', completed=len(names),
                        reused=reused, full_checks=len(names)-reused)
        records = {name: records[name] for name in names}
    except BaseException as exc:
        progress.update(force=True, status='failed', error=str(exc))
        raise
    for name in names:
        item = records[name]
        payloads.extend(dict(move=0, path=name + '/' + key, sha256=value) for key, value in item['files'].items())
        payloads.extend(dict(move=0, path=name + '/' + row['path'], sha256=row['sha256']) for row in item['rgb'])
        payloads.append(dict(move=0, path='plans/' + name + '.json', sha256=item['plan_sha256']))
        iq_rows = rows(data / name / 'echoes/frames.jsonl')
        payloads.extend(dict(move=0, path=name + '/echoes/' + row['iq_path'], sha256=row['iq_sha256']) for row in iq_rows)
        if item['frames'] != contract['episodes'][name]['frames']:
            raise ValueError('Production frame count differs from frozen plan: ' + name)
        records[name] = item
    splits = dict(train=names[:800], validation=names[800:])
    spacing = read(root / 'configs/dataset_config.json')['formation_spacing_distribution_m']
    protocol = dict(schema=SCHEMA, source_root=str(root), counts=dict(episodes=1000, frames=total),
                    episodes=records, splits=splits, configuration_sha256=contract['configuration_sha256'],
                    implementation_identity=contract['implementation_identity'],
                    publication=dict(data_root=str(workspace / 'data'), staging_data_root=str(data)),
                    policy=dict(observer_reference='camera_optical_center', bandwidth_hz=64e6,
                                iq_shape=[40, 128, 16, 16], radar_products=['mixed_iq'], spectrum_windows=[],
                                formation_spacing_bounds_m=[spacing['low'], spacing['high']]))
    write(data / 'protocol.json', protocol)
    write(data / 'splits.json', splits)
    checksum = sha(data / 'protocol.json')
    write(data / 'dataset.json', dict(schema=SCHEMA, protocol_sha256=checksum, counts=protocol['counts'],
        episodes=[dict(episode_id=name, frames=item['frames'], plan_path='plans/' + name + '.json',
                       plan_sha256=item['plan_sha256']) for name, item in records.items()]))
    pending = root / 'publication_inputs'
    pending.mkdir(exist_ok=True)
    # Publish the planned station table together with its actual observations.
    shutil.copyfile(root / 'configs/echo_config.json', pending / 'echo_config.json')
    write(pending / 'dataset_split.json', dict(schema='sequential_episode_800_200_v1',
          capture_protocol_sha256=checksum, splits=splits))
    pairs = [(data, workspace / 'data')]
    pairs += [(pending / 'echo_config.json', workspace / 'code/dataset_construction/configs/echo_config.json'),
              (pending / 'dataset_split.json', workspace / 'code/uav_vision/configs/dataset_split.json')]
    moves = []
    for source, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.stat().st_dev != target.parent.stat().st_dev:
            raise ValueError('Atomic overwrite requires staging and final targets on one filesystem')
        moves.append(dict(source=str(source), target=str(target), new=identity(source), old=identity(target)))
    progress.update(force=True, stage='flush')
    # Flush generated payloads before committing any replacement directory.
    libc = ctypes.CDLL(None, use_errno=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        if libc.syncfs(fd) != 0:
            raise OSError(ctypes.get_errno(), 'Unable to flush staged dataset')
    finally:
        os.close(fd)
    progress.update(force=True, stage='finalize')
    for name in names:
        if stamps[name] != inventory_stamp(data, name):
            raise ValueError('Publication payload changed before commit: ' + name)
    anchors = [dict(move=0, path=key, sha256=sha(data / key)) for key in ('protocol.json', 'dataset.json', 'splits.json')]
    anchors += [dict(move=i, path='', sha256=sha(pairs[i][0])) for i in range(1, len(pairs))]
    write(root / 'publication_artifacts.json', payloads)
    journal = dict(version=1, status='prepared', protocol_sha256=checksum, moves=moves, anchors=anchors,
                   artifacts_sha256=sha(root / 'publication_artifacts.json'),
                   configuration_sha256=contract['configuration_sha256'])
    write(root / 'publication.json', journal)
    progress.update(force=True, stage='prepared', status='complete')
    return journal


def exchange(source, target):
    """Linux atomic exchange: canonical data remains present throughout."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(source), -100, os.fsencode(target), 2) != 0:
        error = ctypes.get_errno()
        raise OSError(error, 'Atomic directory exchange failed', str(target))


def commit(root, *, verified=False):
    """Caller owns the global publication and pipeline locks; safe after SIGKILL."""
    path = root / 'publication.json'
    journal = read(path)
    if journal.get('version') != 1 or journal.get('status') not in ('prepared', 'committed', 'complete'):
        raise ValueError('Invalid publication journal')
    moves = journal['moves']
    # Preflight every target before making any changes; recover a lost journal
    # update by observing where the recorded new inode currently resides.
    for move in moves:
        source, target = Path(move['source']), Path(move['target'])
        if identity(target) == move['new']:
            if journal['status'] == 'prepared' and identity(source) != move['old']:
                raise ValueError('Replacement rollback inode changed: ' + str(source))
        elif journal['status'] != 'prepared' or identity(source) != move['new'] or identity(target) != move['old']:
            raise ValueError('Replacement target changed; refusing overwrite: ' + str(target))
    def check(item):
        move = moves[item['move']]
        base = Path(move['target'] if identity(move['target']) == move['new'] else move['source'])
        file = relative(base, item['path']) if item['path'] else base
        if sha(file) != item['sha256']:
            raise ValueError('Replacement payload changed: ' + str(file))
    for item in journal['anchors']:
        check(item)
    if sha(root / 'publication_artifacts.json') != journal['artifacts_sha256']:
        raise ValueError('Publication artifact manifest changed')
    if not verified and journal['status'] == 'prepared':
        from tqdm import tqdm
        for item in tqdm(read(root / 'publication_artifacts.json'), desc='Verify interrupted publication', unit='file'):
            check(item)
    if journal['status'] == 'prepared':
        for move in moves:
            source, target = Path(move['source']), Path(move['target'])
            if identity(target) == move['new']:
                continue
            if move['old'] is None:
                source.rename(target)
            else:
                exchange(source, target)
            sync_dir(source.parent)
            sync_dir(target.parent)
        journal['status'] = 'committed'
        write(path, journal)
    # No permanent archives: deletion starts only after durable full commit.
    for move in moves:
        source = Path(move['source'])
        if source.exists():
            if identity(source) != move['old']:
                raise ValueError('Refusing to remove an unknown rollback tree: ' + str(source))
            if source.is_dir():
                shutil.rmtree(source)
            else:
                source.unlink()
            sync_dir(source.parent)
    journal['status'] = 'complete'
    write(path, journal)
    print('[publication] 完整 RGB＋混合 IQ 已覆盖 data；输入划分已同步，旧数据临时回退副本已清理。', flush=True)


def publish(root, workspace, contract=None, *, workers=4):
    """Serialize all publishers, and refuse to replace spectra being processed."""
    root, workspace = Path(root), Path(workspace)
    state_dir = workspace / 'results/joint_processing/dataset_construction'
    state_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        locks = [state_dir / '.publication.lock', state_dir / 'reports/.dataset_build.lock',
                 root / 'reports/.dataset_build.lock']
        # Recover historical publications using their original move list.
        # New RGB/IQ-only publications never move or lock spectrum directories.
        windows = ()
        if (root / 'publication.json').exists():
            windows = tuple(Path(move['target']).name for move in read(root / 'publication.json')['moves']
                            if Path(move['target']).parent == workspace / 'results/BS_echo')
        for base in (root, workspace):
            for name in windows:
                folder = base / 'results/BS_echo' / name
                if folder.exists():
                    locks.append(folder / '.processing.lock')
        for path in locks:
            check_real_path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open('a+'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('发布或谱处理正在运行，请待其结束后用原命令续跑：' + str(path)) from None
        if not (root / 'publication.json').exists():
            if contract is None:
                raise ValueError('A verified production contract is required before publication')
            try:
                prepare(root, workspace, contract, workers=workers)
            except BaseException as exc:
                progress_path = root / 'reports/publication_progress.json'
                if progress_path.exists():
                    progress = read(progress_path)
                    progress.update(status='failed', error=str(exc), updated_unix=time.time())
                    write(progress_path, progress)
                raise
            commit(root, verified=True)
        else:
            commit(root)


def validate(data, start=1, count=1000, status=False):
    from tqdm import tqdm
    data = Path(data)
    protocol, index = read(data / 'protocol.json'), read(data / 'dataset.json')
    names = sorted(protocol['episodes'])
    if (protocol.get('schema') != SCHEMA or index.get('protocol_sha256') != sha(data / 'protocol.json')
            or read(data / 'splits.json') != protocol['splits'] or index['counts'] != protocol['counts']
            or sorted(p.name for p in data.glob('episode_*')) != names
            or sorted(n for group in protocol['splits'].values() for n in group) != names):
        raise ValueError('Published dataset identity/coverage differs')
    selected = [f'episode_{n:06d}' for n in range(start, start + count)]
    if not set(selected) <= set(names):
        raise ValueError('Validation selection is outside the published dataset')
    if not status:
        for name in tqdm(selected, desc='Verify published dataset', unit='episode'):
            if episode_inventory(data, name) != protocol['episodes'][name]:
                raise ValueError('Published content changed: ' + name)
    print(json.dumps(dict(status='published' if status else 'validated', counts=protocol['counts'],
                          data_root=str(data), checked_episodes=0 if status else len(selected))))
    return 0
