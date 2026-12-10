"""Read-only, receipt-bound evidence pictures for the central visualization gallery."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from ..scripts.common import atomic_json, sha_file
from ..shared_evidence import plotting as shared_plotting


def _result(images=(), reused=0, missing=0, pending=(), **metadata):
    reasons = list(dict.fromkeys(pending))
    images = [str(Path(path).resolve()) for path in images]
    status = ('partial' if images else 'pending') if reasons or missing else 'complete'
    return dict(status=status, images=images, reused=reused, missing=missing,
                pending=reasons, **metadata)


def _roots(source_root, destination):
    source, target = Path(source_root).resolve(), Path(destination).resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError('Gallery destination must be separate from numerical source directories')
    return source, target


@contextmanager
def _read_lock(root, name):
    """Never create a lock or wait for a producer that is still writing."""
    handle = None
    try:
        path = root / name
        if path.exists():
            handle = path.open('rb')
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield
    finally:
        if handle is not None:
            handle.close()


def _json(path):
    return json.loads(Path(path).read_text())


def _relative(root, name):
    name = Path(name)
    if name.is_absolute() or '..' in name.parts:
        raise ValueError(f'Unsafe artifact path: {name}')
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Artifact escapes its source directory: {name}')
    return path


def _verified(root, name, artifacts):
    path = _relative(root, name)
    expected = artifacts.get(str(name))
    if not isinstance(expected, str):
        raise ValueError(f'Source receipt does not bind artifact: {path}')
    if sha_file(path) != expected:
        raise ValueError(f'Source artifact SHA mismatch: {path}')
    return path


def _picture_valid(path, binding):
    try:
        receipt = _json(path.with_suffix('.json'))
        return (receipt['binding'] == binding
                and sha_file(path) == receipt['image_sha256'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _copy_picture(source, destination, binding):
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.gallery_', suffix='.png', dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copyfile(source, temporary)
        if sha_file(temporary) != binding['source_image_sha256']:
            raise ValueError(f'Diagnostic image changed while copying: {source}')
        temporary.replace(destination)
        atomic_json(destination.with_suffix('.json'), dict(
            binding=binding, image_sha256=sha_file(destination)))
    finally:
        temporary.unlink(missing_ok=True)


def collect_diagnostics(source_root, destination, check_only=False):
    """Copy only images committed by the complete D2 summary, with SHA receipts."""
    root, target = _roots(source_root, destination)
    try:
        with _read_lock(root, '.diagnostics.lock'):
            summary_path = root / 'summary.json'
            if not summary_path.is_file():
                return _result(pending=['D2 diagnostic summary is not available'])
            summary = _json(summary_path)
            if summary.get('status') != 'complete':
                return _result(pending=[f"D2 diagnostic source is {summary.get('status', 'incomplete')}; previous pictures are not current"])
            summary_sha = sha_file(summary_path)
            artifacts = summary.get('artifacts_sha256', {})
            names = sorted(name for name in artifacts if name in (
                'coverage.png', 'evidence_overlap.png', 'candidate_ranking.png')
                or (Path(name).parts[:1] == ('samples',) and Path(name).suffix.lower() == '.png'))
            if not names:
                return _result(pending=['The completed D2 source contains no committed diagnostic pictures'])
            images, reused, missing, pending = [], 0, 0, []
            for name in names:
                try:
                    source = _verified(root, name, artifacts)
                except FileNotFoundError:
                    missing += 1
                    pending.append(f'Committed D2 picture is missing: {name}')
                    continue
                output = _relative(target, name)
                binding = dict(source_summary_sha256=summary_sha,
                               source_relative_path=name, source_image_sha256=artifacts[name])
                if _picture_valid(output, binding):
                    reused += 1
                elif check_only:
                    missing += 1
                    pending.append(f'Gallery diagnostic picture is missing or stale: {name}')
                    continue
                else:
                    _copy_picture(source, output, binding)
                images.append(output)
            if sha_file(summary_path) != summary_sha:
                raise ValueError('D2 summary changed during gallery collection')
            return _result(images, reused, missing, pending)
    except BlockingIOError:
        return _result(pending=['D2 diagnostic writer is active; existing gallery pictures are retained but not certified current'])


def _episode_names(values):
    names = []
    for value in values:
        text = str(value)
        if text.isdigit():
            text = f'episode_{int(text):06d}'
        if re.fullmatch(r'episode_\d{6}', text) is None:
            raise ValueError(f'Invalid episode ID: {value}')
        if text not in names:
            names.append(text)
    return names


def _frame_ids(values):
    ids = []
    for value in values:
        if isinstance(value, bool) or re.fullmatch(r'\d+', str(value)) is None:
            raise ValueError(f'Invalid frame ID: {value}')
        index = int(value)
        if index not in ids:
            ids.append(index)
    return ids


def _draw_shared(source, output):
    """Use the existing plot implementation, publishing its PNG and receipt atomically."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.gallery_', dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        shared_plotting.plot_frame(source, temporary)
        temporary.replace(output)
        temporary.with_suffix('.json').replace(output.with_suffix('.json'))


def render_shared(source_root, destination, plot_episodes=5, plot_frames=3,
                  episodes=None, frames=None, check_only=False):
    """Draw a small deterministic sample of completed Phase E episode artifacts.

    GT and numerical processing are never called. A running, unlocked source may
    supply completed episodes, but the returned status remains partial/pending.
    """
    root, target = _roots(source_root, destination)
    if plot_episodes < 1 or plot_frames < 1:
        raise ValueError('Episode/frame sample limits must be positive')
    explicit_episodes = _episode_names(episodes) if episodes is not None else None
    explicit_frames = _frame_ids(frames) if frames is not None else None
    try:
        with _read_lock(root, '.shared.lock'):
            return _render_shared_locked(root, target, plot_episodes, plot_frames,
                                         explicit_episodes, explicit_frames, check_only)
    except BlockingIOError:
        return _result(pending=['Shared-evidence writer is active; existing gallery pictures are retained but not certified current'])


def _render_shared_locked(root, target, plot_episodes, plot_frames, episodes, frames, check_only):
    summary_path = root / 'summary.json'
    if not summary_path.is_file():
        return _result(pending=['Shared-evidence summary is not available'])
    summary = _json(summary_path)
    status = summary.get('status')
    if status not in ('complete', 'running'):
        return _result(pending=[f'Shared-evidence source is {status or "incomplete"}'])
    summary_sha = sha_file(summary_path)
    pending = [] if status == 'complete' else [
        'Shared-evidence source is not complete; only committed episodes are shown']
    scope = summary.get('scope', {})
    windows = scope.get('windows', ['rectangular'])
    scope_episodes = set(scope.get('episodes', []))
    available = {}
    for window in windows:
        window_root = _relative(root, window)
        for receipt_path in sorted(window_root.glob('episode_*/complete.json')):
            episode = receipt_path.parent.name
            if re.fullmatch(r'episode_\d{6}', episode) is None:
                continue
            if scope_episodes and episode not in scope_episodes:
                continue
            receipt = _json(receipt_path)
            if receipt.get('status') != 'complete':
                continue
            episode_binding = receipt.get('binding', {})
            for key in ('implementation_sha256', 'config_sha256', 'split_manifest_sha256', 'input_protocol'):
                expected = summary.get('binding', {}).get(key)
                if expected is not None and episode_binding.get(key) != expected:
                    raise ValueError(f'Shared episode does not match current summary ({key}): {receipt_path}')
            available[(window, episode)] = (receipt_path.parent, receipt)
    selected = episodes if episodes is not None else shared_plotting.evenly_spaced(
        {episode for _, episode in available}, plot_episodes)
    if not selected:
        return _result(pending=pending + ['No completed shared-evidence episodes are available'])
    images, reused, missing = [], 0, 0
    plot_sha = sha_file(shared_plotting.__file__)
    for episode in selected:
        for window in windows:
            item = available.get((window, episode))
            if item is None:
                missing += 1
                pending.append(f'Shared-evidence episode is not complete: {window}/{episode}')
                continue
            directory, receipt = item
            artifacts = receipt.get('artifacts_sha256', {})
            try:
                metrics_path = _verified(directory, 'frame_metrics.json', artifacts)
            except FileNotFoundError:
                missing += 1
                pending.append(f'Shared-evidence frame list is missing: {window}/{episode}')
                continue
            rows = _json(metrics_path)['frames']
            names = {}
            for row in rows:
                name = row['file']
                match = re.fullmatch(r'frame_(\d{5,})\.npz', name)
                if match is None:
                    raise ValueError(f'Invalid committed shared frame path: {name}')
                index = int(match[1])
                if index in names:
                    raise ValueError(f'Duplicate committed shared frame: {directory}/{name}')
                names[index] = name
            selected_frames = frames if frames is not None else shared_plotting.evenly_spaced(names, plot_frames)
            if not selected_frames:
                missing += 1
                pending.append(f'Shared-evidence episode has no selected frames: {window}/{episode}')
            for index in selected_frames:
                name = names.get(index)
                if name is None:
                    missing += 1
                    pending.append(f'Shared-evidence frame is missing: {window}/{episode}/frame_{index:05d}')
                    continue
                try:
                    source = _verified(directory, name, artifacts)
                    metadata = _verified(directory, str(Path(name).with_suffix('.json')), artifacts)
                except FileNotFoundError:
                    missing += 1
                    pending.append(f'Committed shared frame artifact is missing: {window}/{episode}/{name}')
                    continue
                output = _relative(target, str(Path(window) / episode / Path(name).with_suffix('.png')))
                binding = dict(npz_sha256=artifacts[name], metadata_sha256=artifacts[metadata.name],
                               plotting_sha256=plot_sha)
                if _picture_valid(output, binding):
                    reused += 1
                elif check_only:
                    missing += 1
                    pending.append(f'Gallery shared-evidence picture is missing or stale: {window}/{episode}/{name}')
                    continue
                else:
                    _draw_shared(source, output)
                images.append(output)
    if sha_file(summary_path) != summary_sha:
        raise ValueError('Shared-evidence summary changed during gallery rendering')
    return _result(images, reused, missing, pending, selected_episodes=selected,
                   source_status=status, frame_selection='explicit' if frames is not None else 'evenly_spaced')
