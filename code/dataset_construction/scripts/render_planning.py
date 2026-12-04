"""Durable rendered-candidate qualification for explicitly authorized new batches.

No simulator is started on import. Planning workers call the existing capture
and validation commands; this module binds their results and archives only an
owned rejected candidate before requesting another frozen scene-slot draw.
"""
from __future__ import annotations

from runtime_layout import directory as _directory
import copy
from functools import lru_cache
import hashlib
import json
import shutil
from pathlib import Path
import time

from plan_preview_paths import check_real_path, is_preview_only_output

MODE = 'isolated_render_qualified_planning'
VERSION = 'render_qualified_candidate_v1'


class RenderQualityRejected(RuntimeError):
    """Only an explicit rendered quality failure may advance a scene draw."""


def enabled(args):
    return bool(getattr(args, 'render_qualified_planning', False))


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _file_identity(path):
    value=Path(path).stat()
    return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns


@lru_cache(maxsize=1024)
def _sha_cached(path,identity):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    if _file_identity(path)!=identity:raise ValueError('Rendered qualification input changed during hashing')
    return h.hexdigest()


def sha(path):
    # Repeated receipt checks in one worker need not reread the same large RGB.
    # Inode/size/mtime/ctime changes invalidate the content-hash cache.
    path=str(Path(path).absolute())
    return _sha_cached(path,_file_identity(path))


def write(path, value):
    path = Path(path);check_real_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def capture_sources(source_root):
    return {name: sha(Path(source_root) / 'scripts' / name) for name in
        ('collect_group.py','group_visibility.py','validate_dataset.py','run_batch.py',
         'plan_validation.py','uav_assets.py','segmentation_instances.py','segmentation_palette.py')}


def rgb_inventory(directory, rows):
    directory = Path(directory);result = {}
    for index, row in enumerate(rows):
        if row.get('frame_idx') != index:
            raise ValueError('Rendered frame indices are not consecutive')
        relative = Path(row['rgb_path'])
        path = directory / relative;check_real_path(path)
        if relative.is_absolute() or '..' in relative.parts or not path.is_file():
            raise ValueError('Unsafe or missing rendered RGB path')
        if str(relative) in result:
            raise ValueError('Duplicate rendered RGB path')
        result[str(relative)] = dict(bytes=path.stat().st_size, sha256=sha(path))
    if {str(path.relative_to(directory)) for path in (directory / 'rgb').glob('*') if path.is_file()} != set(result):
        raise ValueError('Rendered RGB inventory differs from frame records')
    return result


def qualification_inputs(root, name, folder, source_root):
    root, folder = Path(root), Path(folder)
    plan_path = _directory(root,'plans') / (name + '.json');data = _directory(root,'data') / name
    plan = read(plan_path);metadata = read(data / 'metadata.json')
    if not isinstance(plan, dict) or not isinstance(metadata, dict):
        raise ValueError('Missing rendered plan or capture metadata')
    rows = [json.loads(line) for line in (data / 'frames.jsonl').read_text().splitlines() if line.strip()]
    policy = plan['metadata'].get('render_quality_policy')
    summary = metadata.get('render_quality_summary', {})
    if (not isinstance(policy, dict) or policy.get('enabled') is not True or metadata.get('render_quality_policy') != policy
            or metadata.get('status') != 'complete' or metadata.get('frame_count') != len(plan['frames'])
            or len(rows) != len(plan['frames']) or summary.get('status') != 'passed'
            or summary.get('checked_frames') != len(rows)):
        raise ValueError('Every rendered frame must pass the frozen image-quality policy')
    if not isinstance(metadata.get('capture_render_settings'), dict):
        raise ValueError('Rendered capture must record its actual camera settings')
    report = folder / 'render_validation.json'
    if read(report, {}).get('passed') is not True:
        raise ValueError('Full rendered capture validation has not passed')
    return dict(plan_sha256=sha(plan_path), metadata_sha256=sha(data / 'metadata.json'),
        frames_sha256=sha(data / 'frames.jsonl'), validation_sha256=sha(report),
        policy_sha256=digest(policy), capture_render_settings=metadata['capture_render_settings'],
        image_settings_sha256=sha(root / 'configs' / 'airsim_settings.json'),
        capture_sources=capture_sources(source_root), rgb=rgb_inventory(data, rows), frames=len(rows))


def verify_qualification(root, name, folder, source_root):
    receipt_path = Path(folder) / 'render_qualification.json'
    receipt = read(receipt_path)
    if (not isinstance(receipt, dict) or receipt.get('version') != VERSION
            or receipt.get('status') != 'passed' or receipt.get('episode') != name
            or receipt.get('inputs') != qualification_inputs(root, name, folder, source_root)):
        raise ValueError('Rendered-candidate qualification changed or is missing: ' + name)
    return receipt


def prepare_owner(root, name, folder):
    """Never adopt pre-existing data merely because its metadata says complete."""
    root, folder = Path(root), Path(folder)
    path = folder / 'render_candidate_owner.json';owner = read(path)
    plan = _directory(root,'plans') / (name + '.json');data = _directory(root,'data') / name
    expected = dict(version=VERSION, episode=name, plan_sha256=sha(plan), output=str(data))
    if owner is not None:
        if {key: owner.get(key) for key in expected} != expected:
            raise ValueError('Rendered candidate ownership or plan changed')
        return owner
    if (data.exists() or data.is_symlink()) and not is_preview_only_output(data):
        raise ValueError('Refusing to adopt existing data for a new rendered candidate: ' + name)
    owner = dict(expected, created_unix=time.time())
    write(path, owner)
    return owner


def qualify(worker, root, name, folder, python, source_root):
    """Execute existing capture/validation; receipt is written only after all pass."""
    root, folder = Path(root), Path(folder)
    if read(folder / 'render_qualification.json') is not None:
        return verify_qualification(root, name, folder, source_root)
    prepare_owner(root, name, folder)
    data = _directory(root,'data') / name
    metadata = read(data / 'metadata.json', {})
    if metadata.get('failure_kind')=='render_quality_rejection':
        raise RenderQualityRejected('Previously interrupted rendered-quality rejection requires archival/redraw')
    if metadata.get('status') != 'complete':
        worker.archive_partial(name, folder)
        write(folder / 'capture_owned.json', dict(output=str(data), created_unix=time.time(),
            purpose='rendered_candidate_not_yet_accepted'))
        try:
            worker.command('capture', [python, '-u', 'scripts/run_batch.py', '--start', str(int(name.split('_')[-1])),
                '--count', '1', '--root', str(root), '--plan-dir', str(_directory(root,'plans')),
                '--data-dir', str(_directory(root,'data')), '--launch-scene', '--no-progress'], folder, 1800)
        except Exception as error:
            metadata = read(data / 'metadata.json', {})
            if metadata.get('failure_kind') == 'render_quality_rejection':
                raise RenderQualityRejected(str(error)) from error
            raise
    worker.command('validate', [python, '-u', 'scripts/validate_dataset.py', '--episode', name,
        '--data-dir', str(_directory(root,'data')), '--report-dir', str(folder / 'validation'),
        '--no-progress', '--no-preview'], folder, 900)
    report=folder/'validation/dataset_validation.json'
    if read(report,{}).get('passed') is not True:
        raise ValueError('Full rendered capture validation has not passed')
    frozen_report=folder/'render_validation.json';temporary=frozen_report.with_suffix('.tmp')
    shutil.copyfile(report,temporary);temporary.replace(frozen_report)
    inputs = qualification_inputs(root, name, folder, source_root)
    receipt = dict(version=VERSION, status='passed', episode=name, inputs=inputs,
        qualified_unix=time.time(), reuse='These exact RGB/actual poses are the formal capture; no second rendering')
    write(folder / 'render_qualification.json', receipt)
    return receipt


def tree_identity(path):
    path = Path(path);check_real_path(path)
    if not path.exists() or path.is_symlink():
        raise ValueError('Missing or linked rendered candidate artifact')
    files = [path] if path.is_file() else sorted(path.rglob('*'))
    result = {}
    for file in files:
        check_real_path(file)
        if file.is_file():
            result['.' if file == path else str(file.relative_to(path))] = dict(bytes=file.stat().st_size, sha256=sha(file))
        elif not file.is_dir():
            raise ValueError('Unsupported rendered candidate artifact')
    return result


def rejection_path(folder):
    return Path(folder) / 'render_rejection_transaction.json'


def reject(worker, root, name, folder, error):
    """Journal and archive only the current owned, explicitly rejected candidate."""
    root, folder = Path(root), Path(folder)
    if read(folder / 'render_qualification.json') is not None:
        raise ValueError('Cannot reject an accepted rendered candidate')
    owner = prepare_owner(root, name, folder)
    metadata = read(_directory(root,'data') / name / 'metadata.json', {})
    if metadata.get('status') == 'complete' or metadata.get('failure_kind') != 'render_quality_rejection':
        raise ValueError('Only an explicit failed rendered-quality candidate may be redrawn')
    phases = read(folder / 'phase_state.json', {})
    if any(v.get('status') == 'passed' for v in phases.values() if isinstance(v, dict)):
        raise ValueError('Cannot redraw a candidate with accepted phase receipts')
    import planning_resampling as resampling
    journal = resampling.load(folder, name)
    if journal is None:
        raise ValueError('Rendered rejection needs the frozen scene-slot sampling journal')
    generation = journal['draws'][-1]['generation'];archive = folder / 'render_rejections' / f'generation_{generation:04d}'
    path = rejection_path(folder);previous = read(path)
    if previous is not None:
        if previous.get('status') != 'complete':
            return resume_rejection(worker, root, name, folder)
        archived = Path(previous['archive']) / 'transaction.json'
        if archived.exists() and read(archived) != previous:
            raise ValueError('Prior render rejection transaction changed')
        write(archived, previous)
    if archive.exists():
        raise ValueError('Rendered rejection archive already exists')
    artifacts = []
    for source, label in [(_directory(root,'plans')/(name+'.json'), 'plan.json'), (_directory(root,'data')/name, 'data'),
            (_directory(root,'previews')/(name+'_plan.png'), 'preview.png'), (folder/'capture_owned.json', 'capture_owned.json'),
            (folder/'render_candidate_owner.json', 'render_candidate_owner.json'),
            (folder/'validation', 'validation'), (folder/'render_validation.json','render_validation.json'),
            (folder/'capture.log','capture.log'), (folder/'validate.log','validate.log')]:
        if source.exists():
            artifacts.append(dict(source=str(source), destination=str(archive/label), identity=tree_identity(source)))
    transaction = dict(version=VERSION, status='prepared', episode=name, generation=generation,
        owner=owner, archive=str(archive), artifacts=artifacts, journal_sha256=digest(journal),
        failure_kind='render_quality_rejection', failure_diagnostics=copy.deepcopy(metadata.get('failure_diagnostics')),
        error=str(error), created_unix=time.time(), worker_id=worker.id,
        local_echo_config=read(worker.echo_config))
    write(path, transaction)
    return resume_rejection(worker, root, name, folder)


def resume_rejection(worker, root, name, folder):
    """Resume exactly once after a crash between artifact moves and scene redraw."""
    root, folder = Path(root), Path(folder)
    path = rejection_path(folder);transaction = read(path)
    if transaction is None or transaction.get('status') == 'complete':
        return transaction
    if transaction.get('version') != VERSION or transaction.get('episode') != name:
        raise ValueError('Invalid rendered rejection transaction')
    for artifact in transaction['artifacts']:
        source, destination = Path(artifact['source']), Path(artifact['destination'])
        check_real_path(source);check_real_path(destination)
        if destination.exists():
            if source.exists() or tree_identity(destination) != artifact['identity']:
                raise ValueError('Ambiguous or changed rendered rejection artifact')
        else:
            if tree_identity(source) != artifact['identity']:
                raise ValueError('Rendered rejection source changed')
            destination.parent.mkdir(parents=True, exist_ok=True);source.rename(destination)
    archive = Path(transaction['archive'])
    write(archive / 'echo_config.json', transaction['local_echo_config'])
    import planning_resampling as resampling
    journal = resampling.load(folder, name)
    trigger = dict(reason='render_quality_rejection', transaction=str(path),
        archive=str(archive), generation=transaction['generation'],
        failure_diagnostics=transaction['failure_diagnostics'])
    if digest(journal) == transaction['journal_sha256']:
        updated = resampling.redraw(folder, journal, trigger, worker.coordinator.dataset_configuration())
    elif (journal['draws'][-1].get('trigger') == trigger
            and journal['draws'][-1]['generation'] == transaction['generation'] + 1):
        updated = journal
    else:
        raise ValueError('Sampling journal changed during rendered candidate rejection')
    transaction.update(status='complete', completed_unix=time.time(), resampled=updated is not None,
        next_generation=updated['draws'][-1]['generation'] if updated is not None else None)
    write(path, transaction);write(archive / 'transaction.json', transaction)
    return transaction
