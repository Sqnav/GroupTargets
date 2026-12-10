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
import os
import shutil
import tempfile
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


def resume_check_matches(path,schema,signature):
    try:
        value=read(path,{})
        return value==dict(schema=schema,signature=signature)
    except (OSError,ValueError,TypeError):
        return False


def save_resume_check(path,schema,signature):
    """An atomic optimization record, separate from immutable qualification."""
    path=Path(path);check_real_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as stream:
            json.dump(dict(schema=schema,signature=signature),stream,sort_keys=True)
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def qualification_resume_signature(root,name,folder,source_root,receipt):
    """Stat every enumerated RGB and bind all small inputs and verifier sources.

    The first accepted signature is written only after actual content checks.
    ctime/inode catch same-size edits and replacements even with restored mtime.
    Legacy source-transition receipts use the original complete verification.
    """
    root,folder,source_root=Path(root),Path(folder),Path(source_root)
    if (not isinstance(receipt,dict) or receipt.get('version')!=VERSION
            or receipt.get('status')!='passed' or receipt.get('episode')!=name):return None
    inputs=receipt['inputs'];sources=capture_sources(source_root)
    if inputs.get('capture_sources')!=sources:return None
    data=_directory(root,'data')/name
    paths=[Path(__file__),folder/'render_qualification.json',folder/'render_validation.json',
        _directory(root,'plans')/(name+'.json'),data/'metadata.json',data/'frames.jsonl',
        root/'configs/airsim_settings.json',data/'rgb']
    paths.extend(source_root/'scripts'/key for key in sources)
    inventory={str(p.relative_to(data)) for p in (data/'rgb').iterdir() if p.is_file()}
    if inventory!=set(inputs['rgb']):raise ValueError('RGB inventory changed: '+name)
    for relative in inventory:
        path=data/relative;check_real_path(path)
        if Path(relative).is_absolute() or '..' in Path(relative).parts or not path.resolve().is_relative_to(data.resolve()):
            raise ValueError('RGB path escaped episode')
        if path.stat().st_size!=inputs['rgb'][relative]['bytes']:raise ValueError('RGB size changed: '+name)
        paths.append(path)
    stamps=[]
    for path in sorted(set(paths)):
        check_real_path(path);st=path.stat()
        stamps.append((str(path.absolute()),st.st_dev,st.st_ino,st.st_mode,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
    return digest(dict(version='qualification_stat_resume_v1',files=stamps))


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


def verify_qualification(root, name, folder, source_root, *, allow_resume=False):
    receipt_path = Path(folder) / 'render_qualification.json'
    receipt = read(receipt_path)
    signature=(qualification_resume_signature(root,name,folder,source_root,receipt) if allow_resume else None)
    cache=Path(folder)/'resume_checks/qualification.json'
    if signature is not None and resume_check_matches(cache,'qualification_stat_resume_v1',signature):
        return receipt
    inputs = qualification_inputs(root, name, folder, source_root)
    if isinstance(receipt, dict) and receipt.get('inputs', {}).get('capture_sources') != inputs['capture_sources']:
        # The external-silhouette measurement is a deliberate change, not an
        # equivalent recomputation of old masks (which are not retained). Keep
        # precisely the previously audited captures under their ORIGINAL source
        # and measurement contracts; only future captures use the new method.
        audit = Path(root) / 'reports/boundary_sampling_upgrade'
        transition = read(audit / 'transaction.json', {})
        old, new = transition.get('old_identity', {}), transition.get('new_identity', {})
        changed = {p for p in set(old) | set(new) if old.get(p) != new.get(p)}
        compatible = (transition.get('status') == 'complete'
            and transition.get('kind') == 'external_silhouette_background_support'
            and set(old) == set(new)
            and {Path(p).name for p in changed} == {'group_visibility.py','validate_dataset.py','render_planning.py'}
            and all(Path(p) == Path(source_root)/'scripts'/Path(p).name for p in changed)
            and transition.get('retained_qualifications', {}).get(name) == sha(receipt_path)
            and transition.get('retained_capture_sources', {}).get(name) == receipt['inputs'].get('capture_sources')
            and transition.get('new_capture_sources') == inputs['capture_sources'])
        if compatible:
            for path in changed:
                snapshot = audit/'sources'/Path(path).relative_to(Path(source_root).parent)
                if sha(snapshot) != old[path]['sha256'] or sha(path) != new[path]['sha256']:
                    raise ValueError('Boundary sampling migration source evidence changed')
            inputs['capture_sources'] = receipt['inputs']['capture_sources']
    if isinstance(receipt, dict) and receipt.get('inputs', {}).get('capture_sources') != inputs['capture_sources']:
        # Explicit, byte-preserving migration for equivalent color decoding and
        # passing a sealed preflight result. Never rewrite historical producers.
        audit = Path(root) / 'reports/capture_optimization_upgrade'
        transition = read(audit / 'transaction.json', {})
        old, new = transition.get('old_identity', {}), transition.get('new_identity', {})
        changed = {p for p in set(old) | set(new) if old.get(p) != new.get(p)}
        allowed = {'group_visibility.py','plan_validation.py','run_batch.py','collect_group.py','render_planning.py'}
        compatible = (transition.get('status') == 'complete'
            and transition.get('kind') == 'exact_color_and_sealed_plan_validation'
            and set(old) == set(new) and {Path(p).name for p in changed} == allowed
            and all(Path(p) == Path(source_root)/'scripts'/Path(p).name for p in changed)
            and transition.get('retained_qualifications', {}).get(name) == sha(receipt_path)
            and transition.get('retained_capture_sources', {}).get(name) == receipt['inputs'].get('capture_sources')
            and transition.get('new_capture_sources') == inputs['capture_sources'])
        if compatible:
            for path in changed:
                snapshot = audit/'sources'/Path(path).relative_to(Path(source_root).parent)
                if (sha(snapshot) != old[path]['sha256'] or
                        (Path(path).name in inputs['capture_sources'] and sha(path) != new[path]['sha256'])):
                    raise ValueError('Capture optimization source evidence changed')
            inputs['capture_sources'] = receipt['inputs']['capture_sources']
    if isinstance(receipt, dict) and receipt.get('inputs', {}).get('capture_sources') != inputs['capture_sources']:
        # Explicit lifecycle-only upgrade: retain exact old receipts and their
        # actual source identity. Every data hash is still checked below.
        audit = Path(root) / 'reports/capture_runtime_upgrade'
        transition = read(audit / 'transaction.json', {})
        allowed = {'owned_scene.py', 'run_batch.py', 'build_dataset_parallel.py', 'render_planning.py'}
        old, new = transition.get('old_identity', {}), transition.get('new_identity', {})
        changed = {p for p in set(old) | set(new) if old.get(p) != new.get(p)}
        compatible = (transition.get('version') == 1 and transition.get('status') == 'complete'
            and transition.get('kind') == 'retain_clean_scene_after_quality_rejection'
            and bool(changed) and set(old) == set(new)
            and all(Path(p) == Path(source_root) / 'scripts' / Path(p).name
                    and Path(p).name in allowed for p in changed)
            and transition.get('retained_qualifications', {}).get(name) == sha(receipt_path)
            and transition.get('old_capture_sources') == receipt['inputs'].get('capture_sources')
            and transition.get('new_capture_sources') == inputs['capture_sources'])
        if compatible:
            for path in changed:
                snapshot = audit / 'sources' / Path(path).relative_to(Path(source_root).parent)
                # Historical capture compatibility binds capture producers.
                # Later orchestration-only upgrades may change the coordinator;
                # the workspace marker authenticates their full current source.
                capture_dependency = Path(path).name in inputs['capture_sources']
                if ((capture_dependency and sha(path) != new[path]['sha256'])
                        or sha(snapshot) != old[path]['sha256']):
                    raise ValueError('Capture runtime upgrade source evidence changed')
            inputs['capture_sources'] = receipt['inputs']['capture_sources']
    if (not isinstance(receipt, dict) or receipt.get('version') != VERSION
            or receipt.get('status') != 'passed' or receipt.get('episode') != name
            or receipt.get('inputs') != inputs):
        raise ValueError('Rendered-candidate qualification changed or is missing: ' + name)
    if signature is not None:
        if signature!=qualification_resume_signature(root,name,folder,source_root,receipt):
            raise ValueError('Rendered inputs changed during qualification: '+name)
        save_resume_check(cache,'qualification_stat_resume_v1',signature)
    return receipt


def candidate_recovery(root, name, folder, source_root):
    """Classify owned, uncommitted captures without changing data or receipts.

    Missing receipts after interruption are not evidence of foreign data. The
    original candidate owner must nevertheless authenticate the exact plan;
    accepted or downstream data must never enter the partial-capture mover.
    """
    root, folder = Path(root), Path(folder)
    data = _directory(root, 'data') / name
    plan_path = _directory(root, 'plans') / (name + '.json')
    for path in (data, plan_path, folder / 'render_candidate_owner.json',
                 folder / 'capture_owned.json', folder / 'phase_state.json',
                 folder / 'render_qualification.json', data / 'metadata.json'):
        check_real_path(path)
    if not data.is_dir() or is_preview_only_output(data):
        raise ValueError('No captured candidate to recover: ' + name)
    if (folder / 'render_qualification.json').exists():
        verify_qualification(root, name, folder, source_root)
        return 'commit_phase_receipts'
    phases = read(folder / 'phase_state.json', {})
    if any(v.get('status') == 'passed' for v in phases.values() if isinstance(v, dict)):
        raise ValueError('Accepted phase has lost its render qualification: ' + name)
    if (data / 'echoes').exists() or (data / 'echoes').is_symlink():
        raise ValueError('Candidate has downstream IQ; automatic recovery refused: ' + name)
    owner = read(folder / 'render_candidate_owner.json', {})
    expected = dict(version=VERSION, episode=name, plan_sha256=sha(plan_path), output=str(data))
    if {key: owner.get(key) for key in expected} != expected:
        raise ValueError('Missing candidate ownership or changed original plan: ' + name)
    if read(folder / 'capture_owned.json', {}).get('output') != str(data):
        raise ValueError('Capture ownership does not match candidate output: ' + name)
    # The collector copies this metadata before saving frames. A missing file
    # is allowed only for an owned capture interrupted before initialization.
    metadata = read(data / 'metadata.json')
    if metadata is None:
        return 'recapture_original_plan'
    plan = read(plan_path)
    if (metadata.get('plan_file') != str(plan_path)
            or metadata.get('planner_metadata') != plan.get('metadata')):
        raise ValueError('Captured metadata differs from the owned plan: ' + name)
    if metadata.get('status') == 'complete':
        if metadata.get('failure_kind') is not None:
            raise ValueError('Complete candidate has contradictory failure metadata: ' + name)
        return 'validate_complete_capture'
    if metadata.get('failure_kind') == 'render_quality_rejection':
        return 'reject_failed_candidate'
    if metadata.get('status') not in ('failed', 'running', 'capturing', 'interrupted'):
        raise ValueError('Unknown candidate capture status: ' + name)
    return 'recapture_original_plan'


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
    recovery = None
    if data.exists() and not is_preview_only_output(data):
        action = candidate_recovery(root, name, folder, source_root)
        print(json.dumps(dict(event='recover_render_candidate', episode=name, action=action)), flush=True)
        if action == 'validate_complete_capture':
            recovery = dict(action=action, original_owner_sha256=sha(folder / 'render_candidate_owner.json'),
                reused_existing_capture=True, original_capture_source_hashes_reconstructed=False,
                capture_sources_scope='Current qualification implementation; not an attestation of historical capture sources')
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
    if recovery is not None:
        receipt['recovery'] = recovery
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
