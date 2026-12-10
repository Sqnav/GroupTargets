"""Launch-time GPU reassignment without changing frozen planning/RF sources.

Completed artifacts retain their provenance. A search that must move to a new
physical GPU restarts with the same frozen scenario; its old cursor is retained
in a durable transaction, never relabelled as a checkpoint from the new GPU.
"""
from contextlib import ExitStack, contextmanager
import copy
import fcntl
import hashlib
import json
import os
import uuid
from pathlib import Path
import sys
import time

SOURCE = Path(__file__).resolve().parent
SPECIAL = {'--rebuild-all', '--rebuild-failed', '--resume-rebuild',
           '--correct-reference-centers', '--restart-unfinished-planning',
           '--planning-restart-baseline', '--capture-runtime-baseline',
           '--echo-runtime-baseline', '--preserve-planning-cursors'}


def workspace(command):
    from runtime_resources import option
    if any(arg.split('=', 1)[0] in SPECIAL for arg in command):
        return None
    value = next((option(command, flag) for flag in
                  ('--output-root', '--production-root', '--planning-root')
                  if option(command, flag)), None)
    if value is None:
        return None
    path = Path(value).absolute()
    if path != path.resolve():
        raise ValueError('Dataset workspace must use its real path')
    project = SOURCE.parents[1]
    if (project.is_relative_to(path) or path.is_relative_to(project / 'data')
            or path.is_relative_to(project / 'code')):
        raise ValueError('GPU reassignment requires an isolated dataset workspace')
    return path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_uuid(value):
    """Normalize the producer's bare UUID and nvidia-smi's GPU- prefix."""
    if not isinstance(value, str):
        raise ValueError('Missing physical GPU UUID in existing IQ')
    return 'GPU-' + str(uuid.UUID(value.removeprefix('GPU-')))


def iq_resume_bindings(root, job, names):
    """Read routing evidence only; ordinary IQ provenance/SHA checks still run.

    Metadata, not stale task affinity or worker number, identifies the device
    that made an unfinished output. Never relabel or relocate IQ here.
    """
    from echo_config_compat import find_echo_output
    bindings = {}
    for name in names:
        output = find_echo_output(root, job, name)
        if output is None:
            continue
        path = output / 'metadata.json'
        if (output.is_symlink() or output.resolve() != output or not output.is_dir()
                or path.is_symlink() or not path.is_file()):
            raise ValueError('Invalid existing IQ output: ' + str(output))
        raw = path.read_bytes()
        metadata = json.loads(raw)
        backend = metadata.get('provenance', {}).get('group_backend', {})
        if backend.get('device_kind') != 'cuda':
            raise ValueError('CUDA resume cannot adopt non-CUDA IQ: ' + name)
        bindings[name] = dict(gpu_uuid=gpu_uuid(backend.get('device_identity', {}).get('gpu_uuid')),
                              output=str(output), metadata_sha256=hashlib.sha256(raw).hexdigest(),
                              recorded_status=metadata.get('status'))
    return bindings


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def lock_paths(root):
    return (root.parent / ('.' + root.name + '.pipeline.lock'),
            root / '.planning_workspace.lock', root / '.production_workspace.lock',
            root / 'reports/.dataset_build.lock')


@contextmanager
def idle_workspace(root):
    with ExitStack() as stack:
        for path in lock_paths(root):
            if not path.parent.exists():
                continue
            handle = stack.enter_context(path.open('a+'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('该数据集任务仍在运行，请先在原终端停止，再重新启动；不会更改运行中的 GPU 分配。') from None
        yield


@contextmanager
def launch_guard(root):
    """Serialize resource launchers, including while waiting for eligible GPUs."""
    root.parent.mkdir(parents=True, exist_ok=True)
    path = root.parent / ('.' + root.name + '.resources.lock')
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('该数据集已有启动器正在运行或等待 GPU，请勿重复启动。') from None
        with idle_workspace(root):
            pass
        yield


def replay(transaction, status):
    """Finish an interrupted reassignment before creating another one."""
    journal = transaction / 'transition.json'
    record = read(journal)
    before, after = read(transaction / 'before.json'), read(transaction / 'after.json')
    current = read(status)
    if current != before and current != after:
        raise ValueError('Dataset status changed during an unfinished GPU reassignment')
    for item in record['retained_search_files']:
        source, destination = Path(item['source']), transaction / item['destination']
        if source.exists():
            if destination.exists() or source.is_symlink() or sha(source) != item['sha256']:
                raise ValueError('Search evidence changed during GPU reassignment: ' + str(source))
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
        elif not destination.is_file() or sha(destination) != item['sha256']:
            raise ValueError('Missing retained search evidence: ' + str(destination))
    save(status, after)
    record['status'] = 'complete'
    save(journal, record)


def prepare(root, command, devices):
    from runtime_resources import option
    # This launch boundary is reached only after acquiring the resource guard.
    # The update checks every workspace lock again and never signals a process.
    from dataset_construction.runtime_update import apply_pending
    apply_pending(root)
    # Imports are the real production validators. No replacement implementation
    # or monkeypatch is installed in the frozen coordinator.
    sys.path.insert(0, str(SOURCE / 'scripts'))
    try:
        import build_dataset_parallel as builder
        import planning_resampling as resampling
    finally:
        sys.path.pop(0)
    start = int(option(command, '--start', '1'))
    count = int(option(command, '--count', '1000'))
    production = (root / 'production_workspace.json').exists()
    prefix = 'production' if production else 'build'
    job = root / 'reports' / f'{prefix}_{start:06d}_{count}'
    status = job / 'status.json'
    if not status.is_file():
        return  # New coordinator assigns the entire selected pool itself.
    with idle_workspace(root):
        state = read(status)
        if state.get('status') in ('complete', 'phase_complete'):
            return
        marker = read(root / ('production_workspace.json' if production else 'planning_workspace.json'))
        identity = builder.implementation_identity(SOURCE)
        range_matches = (marker.get('start') == start and marker.get('count') == count)
        if production:
            range_matches = (marker.get('start', start + 1) <= start
                             and start + count <= marker.get('start', 0) + marker.get('count', 0))
        if (marker.get('implementation_identity') != identity
                or state.get('implementation_identity') != identity
                or not range_matches
                or Path(marker.get('output_root', '')).resolve() != root):
            raise ValueError('Dataset source/range identity changed; refusing GPU reassignment')
        configuration = builder.prepared_batch_configuration(root)
        if (read(job / 'configuration_at_start.json') != configuration
                or (not production and configuration != builder.prepared_batch_configuration(SOURCE))):
            raise ValueError('Frozen dataset configuration changed; refusing GPU reassignment')
        history = job / 'resource_scheduling'
        for journal in sorted(history.glob('*/transition.json')):
            if read(journal).get('status') != 'complete':
                replay(journal.parent, status)
        state = read(status)
        updated = copy.deepcopy(state)
        affinity = updated.setdefault('compute_affinity', {})
        devices = sorted(devices, key=lambda row: row['index'])
        available = {row['uuid']: row for row in devices}
        if not available:
            raise ValueError('Cannot schedule a dataset without eligible GPUs')
        loads = dict.fromkeys(available, 0)
        searches = {}
        scenarios = {}
        retained = []
        changes = {}
        names = [f'episode_{number:06d}' for number in range(start, start + count)]
        bindings = iq_resume_bindings(root, job, names) if production else {}
        updated['echo_resume_bindings'] = bindings
        # Keep resumable cursors on an eligible original card; distribute all
        # other pending work over the whole pool, including newly available GPUs.
        for name in names:
            folder = job / name
            scenario = resampling.load(folder, name)
            scenarios[name] = scenario
            active = resampling.active_folder(folder, scenario)
            has_plan = (root / 'plans' / (name + '.json')).is_file()
            files = [] if production or has_plan else sorted(set(
                path for pattern in ('planning_state.json', 'joint_round_*.json',
                                     'route_guidance_*.json', 'inherited_route_history.json',
                                     'checkpoint_source_transition.json')
                for path in active.glob(pattern)))
            searches[name] = files
            previous = affinity.get(name, {})
            required = bindings.get(name, {}).get('gpu_uuid')
            if required in available:
                loads[required] += 1
            elif files and previous.get('gpu_uuid') in available:
                loads[previous['gpu_uuid']] += 1
        for name in names:
            previous = affinity.get(name, {})
            files = searches[name]
            required = bindings.get(name, {}).get('gpu_uuid')
            if required is not None and required not in available:
                # The coordinator defers only these pending episodes. Other
                # work may run on all eligible cards, without corrupting IQ.
                assignment = dict(gpu=None, gpu_uuid=required)
                if previous != assignment:
                    changes[name] = dict(previous=previous, next=assignment, reason='original_IQ_GPU_unavailable')
                    affinity[name] = assignment
                continue
            if required is not None:
                gpu = available[required]
            elif files and previous.get('gpu_uuid') in available:
                gpu = available[previous['gpu_uuid']]
            else:
                gpu = min(devices, key=lambda row: (loads[row['uuid']], row['index']))
                loads[gpu['uuid']] += 1
            assignment = dict(gpu=gpu['index'], gpu_uuid=gpu['uuid'])
            if previous == assignment:
                continue
            changes[name] = dict(previous=previous, next=assignment)
            affinity[name] = assignment
            if files and previous.get('gpu_uuid') != gpu['uuid']:
                if scenarios[name] is None:
                    raise ValueError('Cannot restart a moved search without its frozen scenario journal: ' + name)
                for path in files:
                    if path.is_symlink():
                        raise ValueError('Search evidence cannot be a symlink')
                    retained.append(dict(source=str(path),
                        destination='searches/' + str(path.relative_to(job)), sha256=sha(path)))
        if not changes and state.get('echo_resume_bindings', {}) == bindings:
            return
        transaction = history / str(time.time_ns())
        save(transaction / 'before.json', state)
        save(transaction / 'after.json', updated)
        save(transaction / 'transition.json', dict(version=1, status='prepared',
             policy='all_eligible_fresh_work_preserve_existing_IQ_device', selected=devices, changes=changes,
             echo_resume_bindings=bindings,
             retained_search_files=retained, scheduler_sha256=sha(Path(__file__)),
             interpretation='Only future GPU assignment changes. Completed outputs and their provenance are retained; moved unfinished searches restart with the same frozen seed/spec.'))
        replay(transaction, status)
        print(f'[resources] 已按 {len(devices)} 张合格 GPU 重新分配待办任务；已完成产物保留。', flush=True)
        if bindings:
            unavailable = sum(item['gpu_uuid'] not in available for item in bindings.values())
            print(f'[resources] {len(bindings)} 段已有 IQ 保留原物理 GPU；其中 {unavailable} 段原卡暂不可用，未完成部分保留待续跑。', flush=True)
