"""Activate the reviewed resume optimization only at an idle launch boundary.

The live coordinator and its frozen sources are never patched. The payload is
an exact-hash replacement, not an open-ended migration of historical provenance.
"""
from contextlib import ExitStack
import hashlib
import json
import os
import re
from pathlib import Path
import tempfile
import time


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_bytes(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            os.chmod(name, path.stat().st_mode & 0o777)
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def file_stamp(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def apply_pending(root):
    from . import runtime_schedule as schedule
    source = schedule.SOURCE
    payload = source / 'resume_verification_update.json'
    if not payload.is_file():
        return
    update = schedule.read(payload)
    if update.get('version') == 2:
        updates = update.get('updates')
        if (not isinstance(updates, list) or not updates
                or len({item['relative_path'] for item in updates}) != len(updates)):
            raise ValueError('Invalid pending dataset update bundle')
        # No coordinator is imported until every exact-source transaction has
        # completed. Interrupted bundles replay the remaining transactions.
        for item in updates:
            apply_one(root, item, digest(encoded(item)))
        return
    apply_one(root, update, schedule.sha(payload))


def apply_one(root, update, payload_sha256):
    from . import runtime_schedule as schedule
    source = schedule.SOURCE
    if update['version'] != 1 or update['relative_path'] not in (
            'scripts/build_dataset_parallel.py', 'scripts/build_dataset.py', 'scripts/publish_dataset.py'):
        raise ValueError('Unsupported pending dataset update')
    # The one reviewed update belongs to this production workspace. Other
    # historical batches require their own explicit compatibility review.
    if Path(root).resolve() != Path(update['workspace']).resolve():
        return
    target = source / update['relative_path']
    audit = root / 'reports/resume_verification_upgrade'
    if 'audit_id' in update:
        if (re.fullmatch(r'[0-9a-f]{16}', update['audit_id']) is None
                or update['audit_id'] != update['after_sha256'][:16]):
            raise ValueError('Invalid pending update audit identity')
        audit = audit / update['audit_id']
    journal = audit / 'transaction.json'
    if journal.exists() and schedule.read(journal).get('status') == 'complete':
        return
    with ExitStack() as stack:
        # Lock all known users of these shared sources, not just the selected
        # root. The launcher's resource lock is already held by the caller.
        roots = {root, source}
        roots.update(p.parent for p in root.parent.glob('*/planning_workspace.json'))
        roots.update(p.parent for p in root.parent.glob('*/production_workspace.json'))
        for location in sorted(roots):
            stack.enter_context(schedule.idle_workspace(location))
        if journal.exists():
            record = schedule.read(journal)
            if record['payload_sha256'] != payload_sha256:
                raise ValueError('Pending update changed during activation')
        else:
            if digest(target.read_bytes()) != update['before_sha256']:
                raise ValueError('Pending update does not match the current source; refusing overwrite')
            raw = target.read_bytes()
            before_stat = file_stamp(target)
            revised = raw.decode()
            for edit in update['edits']:
                if revised.count(edit['before']) != 1:
                    raise ValueError('Pending update context changed')
                revised = revised.replace(edit['before'], edit['after'])
            revised = revised.encode()
            if digest(revised) != update['after_sha256']:
                raise ValueError('Pending update output SHA mismatch')
            compile(revised, str(target), 'exec')
            marker_path = root / 'production_workspace.json'
            marker_raw = marker_path.read_bytes()
            marker = json.loads(marker_raw)
            job = root / 'reports' / f"production_{marker['start']:06d}_{marker['count']}"
            state_path = job / 'status.json'
            state_raw = state_path.read_bytes()
            state = json.loads(state_raw)
            old = marker['implementation_identity']
            if state.get('implementation_identity') != old:
                raise ValueError('Production status and source contract disagree')
            # Check the complete frozen source set, not just the edited file.
            for name, identity in old.items():
                original = Path(name)
                if original.resolve() != original or original.is_symlink():
                    raise ValueError('Noncanonical frozen source')
                actual = original.read_bytes()
                if identity != dict(bytes=len(actual), sha256=digest(actual)):
                    raise ValueError('Frozen source changed before activation: ' + name)
            expected = dict(bytes=len(raw), sha256=digest(raw))
            if old.get(str(target)) != expected:
                raise ValueError('Updated source does not match production provenance')
            new = dict(old)
            new[str(target)] = dict(bytes=len(revised), sha256=digest(revised))
            state['implementation_identity'] = new
            state.setdefault('implementation_transitions', []).append(dict(
                kind=update['kind'], journal=str(journal), time_unix=time.time()))
            marker['implementation_identity'] = new
            changes = [(target, raw, revised), (state_path, state_raw, encoded(state)),
                       (marker_path, marker_raw, encoded(marker))]
            entries = []
            for index, (path, before, after) in enumerate(changes):
                before_path = audit / f'{index}_before'
                after_path = audit / f'{index}_after'
                atomic_bytes(before_path, before)
                atomic_bytes(after_path, after)
                entries.append(dict(path=str(path), before=str(before_path), after=str(after_path),
                                    before_sha256=digest(before), after_sha256=digest(after)))
                if path == target:
                    entries[-1]['before_stat'] = before_stat
            record = dict(version=1, status='prepared', kind=update['kind'],
                          payload_sha256=payload_sha256, changes=entries,
                          old_identity=old, new_identity=new, created_unix=time.time())
            schedule.save(journal, record)
        # An interrupted activation can replay only the exact before/after
        # bytes. No running worker is permitted until all three writes finish.
        for entry in record['changes']:
            path = Path(entry['path'])
            if path.resolve() != path or path.is_symlink():
                raise ValueError('Activation target is not canonical')
            before, after = Path(entry['before']).read_bytes(), Path(entry['after']).read_bytes()
            if digest(before) != entry['before_sha256'] or digest(after) != entry['after_sha256']:
                raise ValueError('Activation snapshot changed')
            if path.read_bytes() not in (before, after):
                raise ValueError('Activation target changed: ' + str(path))
        for entry in record['changes']:
            path = Path(entry['path'])
            after = Path(entry['after']).read_bytes()
            if path.read_bytes() != after:
                atomic_bytes(path, after)
            if 'before_stat' in entry:
                entry['after_stat'] = file_stamp(path)
        record.update(status='complete', committed_unix=time.time())
        schedule.save(journal, record)
        print('[workflow] 已在任务空闲时应用更新：'+update['kind'], flush=True)
