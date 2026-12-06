"""Repair proven runtime-counter-only summary drift without changing frozen models.

D1/E summaries contain run-local written/reused counters. Re-running completed
stages can change their byte hashes while every trained input remains identical.
This narrowly scoped reconciliation requires reconstruction of the exact old
summary hashes AND full verification of the frozen Phase F inputs and outputs.
Failed reruns can also rewrite run_config.json before rejecting stale inputs.
That execution receipt may be restored only to its exact recorded old bytes.
No checkpoint, feature, label or authoritative model binding is rewritten.
"""
import argparse
from contextlib import ExitStack
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys

from .scripts.common import atomic_json, sha_file


PROJECT = Path(__file__).resolve().parents[2]
COUNTERS = ('written_frames', 'reused_frames')


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def _sha(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def reconstruct_query_summary(current, expected_sha):
    """Try a bounded set of known runtime counters; never change physical fields."""
    if _sha(current) == expected_sha:
        return copy.deepcopy(current)
    statistics = current.get('statistics')
    if not isinstance(statistics, dict):
        return None
    total = statistics.get('frames')
    if type(total) is not int or total < 0:
        return None
    items = list(statistics.items())
    first = next((i for i, (key, _) in enumerate(items) if key in COUNTERS), 0)
    before = [(key, value) for key, value in items[:first] if key not in COUNTERS]
    after = [(key, value) for key, value in items[first:] if key not in COUNTERS]
    # The common first-run/all-reused cases are 0/N. Current split counts and
    # their complements cover mixed runs without brute-forcing frame counts.
    values = {0, total}
    for key in COUNTERS:
        value = statistics.get(key)
        if type(value) is int and 0 <= value <= total:
            values.update((value, total - value))
    layouts = [[]]
    layouts.extend([(key, value)] for key in COUNTERS for value in sorted(values))
    for written in sorted(values):
        reused = total - written
        layouts.extend(([('written_frames', written), ('reused_frames', reused)],
                        [('reused_frames', reused), ('written_frames', written)]))
    for counters in layouts:
        candidate = copy.deepcopy(current)
        candidate['statistics'] = dict(before + counters + after)
        if _sha(candidate) == expected_sha:
            return candidate
    return None


def reconstruct_shared_summary(current, expected_sha, expected_query_sha, total_frames):
    if _sha(current) == expected_sha:
        return copy.deepcopy(current)
    if not isinstance(current.get('binding'), dict) or type(total_frames) is not int or total_frames < 0:
        return None
    values = {0, total_frames}
    value = current.get('reused_frames')
    if type(value) is int and 0 <= value <= total_frames:
        values.add(value)
    for reused in sorted(values):
        candidate = copy.deepcopy(current)
        candidate['binding']['query_summary_sha256'] = expected_query_sha
        candidate['reused_frames'] = reused
        if _sha(candidate) == expected_sha:
            return candidate
    return None


def reconstruct_run_config(current, marker):
    """Restore only a failed rerun's summary hashes and resource bookkeeping."""
    expected = marker.get('artifacts_sha256', {}).get('run_config.json')
    if expected is None:
        return None
    if _sha(current) == expected:
        return copy.deepcopy(current)
    if set(current) != {'binding', 'device', 'gpu_count'}:
        return None
    old_binding = marker['binding']
    binding = copy.deepcopy(current.get('binding'))
    if not isinstance(binding, dict) or not isinstance(binding.get('datasets'), dict):
        return None
    if set(binding['datasets']) != set(old_binding['datasets']):
        return None
    for split, record in binding['datasets'].items():
        if not isinstance(record, dict):
            return None
        for key in ('query_summary_sha256', 'shared_summary_sha256'):
            record[key] = old_binding['datasets'][split][key]
    # Do not conceal changes to hyperparameters, dataset partitions or code.
    if binding != old_binding:
        return None
    for gpu_count in range(17):
        for device in ('cuda', 'cpu'):
            candidate = copy.deepcopy(current)
            candidate.update(binding=old_binding, device=device, gpu_count=gpu_count)
            if _sha(candidate) == expected:
                return candidate
    return None


def _read(path):
    return json.loads(Path(path).read_text())


def _expected_summaries(marker):
    if marker.get('status') != 'complete':
        return None
    datasets = marker['binding']['datasets']
    if set(datasets) != {'train', 'validation'}:
        raise ValueError('Frozen Phase F must bind TRAIN and validation, with no TEST')
    expected = {(row['query_summary_sha256'], row['shared_summary_sha256']) for row in datasets.values()}
    if len(expected) != 1:
        raise ValueError('Frozen Phase F splits refer to different evidence summaries')
    return next(iter(expected))


def _lock_existing(stack, path, exclusive):
    # A published stage normally already has its lock. Refuse an unlocked
    # repair rather than creating files during the read-only verification.
    if not path.is_file():
        raise ValueError('Cannot verify idle published stage; missing lock: ' + str(path))
    stream = stack.enter_context(path.open('rb'))
    try:
        fcntl.flock(stream, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError('Published evidence/model is occupied; finish that run before reconciliation: ' + str(path)) from None


def _verify_outputs(root, marker, reconstructed_run_config):
    artifacts = marker.get('artifacts_sha256')
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError('Frozen Phase F has no complete artifact checksum registry')
    for variant in marker['binding']['models']:
        for filename in ('best.pt', 'train_predictions.jsonl', 'validation_predictions.jsonl'):
            if f'{variant}/{filename}' not in artifacts:
                raise ValueError('Frozen Phase F lacks a bound model/prediction artifact')
    for relative, expected in artifacts.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Frozen Phase F output changed: ' + str(relative))
        if sha_file(path) != expected:
            if relative != 'run_config.json' or _sha(reconstructed_run_config) != expected:
                raise ValueError('Frozen Phase F output changed: ' + str(relative))


def reconcile(args):
    roots = {key: Path(getattr(args, key)).resolve() for key in
             ('localization_root', 'query_root', 'shared_root', 'visual_root', 'data_root')}
    model_root, query_root, shared_root = (roots[k] for k in ('localization_root', 'query_root', 'shared_root'))
    marker_path = model_root / 'complete.json'
    if not marker_path.is_file():
        print('[frozen inputs] No completed Phase F model; no summary reconciliation needed.', flush=True)
        return 0
    marker = _read(marker_path)
    expected = _expected_summaries(marker)
    if expected is None:
        print('[frozen inputs] Phase F is incomplete; no frozen summary binding to reconcile.', flush=True)
        return 0
    query_path, shared_path = query_root / 'summary.json', shared_root / 'summary.json'
    run_path = model_root / 'run_config.json'
    expected = (*expected, marker['artifacts_sha256']['run_config.json'])
    actual = (sha_file(query_path), sha_file(shared_path), sha_file(run_path))
    if actual == expected:
        print('[frozen inputs] D1/E summary hashes match the frozen Phase F inputs.', flush=True)
        return 0
    with ExitStack() as stack:
        # This order agrees with E's D1-read-lock -> E-output-lock ordering.
        # Exclusive evidence locks also prevent readers observing the two-file
        # update halfway through; the F shared lock prevents model training.
        _lock_existing(stack, query_root / '.queries.lock', exclusive=not args.check_only)
        _lock_existing(stack, shared_root / '.shared.lock', exclusive=not args.check_only)
        _lock_existing(stack, model_root / '.localization.lock', exclusive=not args.check_only)
        marker = _read(marker_path)
        marker_sha = sha_file(marker_path)
        expected = _expected_summaries(marker)
        if expected is None:
            raise ValueError('Phase F completion changed during summary reconciliation')
        expected = (*expected, marker['artifacts_sha256']['run_config.json'])
        current_query, current_shared = _read(query_path), _read(shared_path)
        current_run = _read(run_path)
        actual = (sha_file(query_path), sha_file(shared_path), sha_file(run_path))
        if actual == expected:
            print('[frozen inputs] D1/E summary hashes already match the frozen Phase F inputs.', flush=True)
            return 0
        if current_query.get('status') != 'complete' or current_shared.get('status') != 'complete':
            raise ValueError('D1/E are incomplete; runtime-counter reconciliation is not applicable')
        query = reconstruct_query_summary(current_query, expected[0])
        shared = reconstruct_shared_summary(current_shared, expected[1], expected[0],
                                            current_query.get('statistics', {}).get('frames'))
        run_config = reconstruct_run_config(current_run, marker)
        if query is None or shared is None or run_config is None:
            raise ValueError('Evidence differs beyond recognized runtime counters; regenerate/validate current Phase F instead of rebinding old models')
        # Exact old hash reconstruction prevents accidental changes to config,
        # artifact registries, source versions, physical data or visual profile.
        if (_sha(query), _sha(shared), _sha(run_config)) != expected:
            raise ValueError('Exact frozen summary reconstruction failed')
        _verify_outputs(model_root, marker, run_config)
        from .localization.data import FusionDataset
        checked = {}
        for split, original in marker['binding']['datasets'].items():
            dataset = FusionDataset(query_root, shared_root, roots['visual_root'], roots['data_root'],
                                    args.splits, split=split, window=original['window'],
                                    episodes=original['episodes'])
            ignored = {'sources', 'query_summary_sha256', 'shared_summary_sha256'}
            current_binding = {key: value for key, value in dataset.binding.items() if key not in ignored}
            frozen_binding = {key: value for key, value in original.items() if key not in ignored}
            if current_binding != frozen_binding:
                changed = sorted(key for key in current_binding.keys() | frozen_binding.keys()
                                 if current_binding.get(key) != frozen_binding.get(key))
                raise ValueError('Frozen Phase F physical inputs/code differ (' + split + ': ' + ', '.join(changed)
                                 + '); current Phase F verification/training is required')
            checked[split] = dict(frames=len(dataset), bound_files=len(dataset.expected))
        if sha_file(marker_path) != marker_sha or (sha_file(query_path), sha_file(shared_path), sha_file(run_path)) != actual:
            raise ValueError('Source completion records changed during reconciliation')
        details = ', '.join(f'{split} {count["frames"]} frames/{count["bound_files"]} bound files'
                            for split, count in checked.items())
        if args.check_only:
            print('[frozen inputs] Proven runtime-metadata-only drift; all physical inputs, weights and predictions match. '
                  'D1/E summaries and the execution receipt can be restored; no files changed. ' + details, flush=True)
            return 1
        # Roll back the first summary if updating the second fails. Original
        # summaries must use the same atomic JSON encoding before any writes.
        if (_sha(current_query), _sha(current_shared), _sha(current_run)) != actual:
            raise ValueError('Current summary formatting is not canonical; refusing a non-exact rollback')
        written = []
        try:
            if actual[0] != expected[0]:
                atomic_json(query_path, query)
                written.append((query_path, current_query))
            if actual[1] != expected[1]:
                atomic_json(shared_path, shared)
                written.append((shared_path, current_shared))
            if actual[2] != expected[2]:
                atomic_json(run_path, run_config)
                written.append((run_path, current_run))
            if (sha_file(query_path), sha_file(shared_path), sha_file(run_path)) != expected or sha_file(marker_path) != marker_sha:
                raise ValueError('Final restored summary checksum/model version differs')
        except BaseException:
            for path, previous in reversed(written):
                atomic_json(path, previous)
            raise
        print('[frozen inputs] Restored exact frozen D1/E summaries and the execution receipt after full verification; '
              'model weights, predictions and feature tensors are unchanged. ' + details, flush=True)
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    base = PROJECT / 'results/joint_processing'
    parser.add_argument('--localization-root', default=str(base / 'localization'))
    parser.add_argument('--query-root', default=str(base / 'radar_queries'))
    parser.add_argument('--shared-root', default=str(base / 'shared_evidence'))
    parser.add_argument('--visual-root', default=str(PROJECT / 'results/uav_vision'))
    parser.add_argument('--data-root', default=str(PROJECT / 'data'))
    parser.add_argument('--splits', default=str(PROJECT / 'code/uav_vision/configs/dataset_split.json'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args(argv)
    try:
        return reconcile(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('[frozen inputs] ' + str(error), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
