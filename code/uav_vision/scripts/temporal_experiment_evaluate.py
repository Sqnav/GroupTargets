"""Offline, paired comparison of causal detection variants with fixed GT rules.

Prediction is completed and written before labels are opened in each episode.
Production detections, feature caches, model weights and thresholds are read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[3]
SCHEMA = "causal_temporal_detection_comparison_v1"
BOX_TOLERANCE = .02
SCORE_TOLERANCE = 1e-4


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def compact(row):
    keys = ('bbox_xyxy', 'detection_score', 'track_id', 'source', 'input_index', 'association')
    return {key: row[key] for key in keys if key in row}


def as_arrays(rows):
    return (np.asarray([r['bbox_xyxy'] for r in rows], np.float32).reshape(-1, 4),
            np.asarray([r['detection_score'] for r in rows], np.float32))


def detection_key(row):
    return tuple(row['bbox_xyxy']) + (float(row['detection_score']),)


def empty_counts():
    return dict(frames=0, ground_truth=0, detections=0, tp=0, fp=0, fn=0, error_frames=0,
                low_score_detections=0, low_score_tp=0, low_score_fp=0)


def add_counts(target, source):
    for key, value in source.items():
        target[key] = target.get(key, 0) + value


def evaluate_rows(rows, truth, relaxed):
    from .detection_report import frame_errors
    error = frame_errors(rows, truth, relaxed=relaxed)
    low = {i for i, row in enumerate(rows) if row.get('source') == 'current_image_low_score'}
    false = {row['prediction_index'] for row in error['false_positive_detections']}
    counts = dict(frames=1, ground_truth=len(truth['boxes']), detections=len(rows),
                  tp=error['matched_count'], fp=error['fp'], fn=error['fn'],
                  error_frames=int(bool(error['fp'] or error['fn'])),
                  low_score_detections=len(low), low_score_tp=len(low - false), low_score_fp=len(low & false))
    return error, counts


def compare_errors(before, after):
    old_fn = {r['target_id'] for r in before['missed_ground_truth']}
    new_fn = {r['target_id'] for r in after['missed_ground_truth']}
    old_fp = {detection_key(r) for r in before['false_positive_detections']}
    new_fp = {detection_key(r) for r in after['false_positive_detections']}
    return dict(fn_recovered=len(old_fn - new_fn), fn_introduced=len(new_fn - old_fn),
                fp_removed=len(old_fp - new_fp), fp_introduced=len(new_fp - old_fp),
                fn_net_reduction=before['fn']-after['fn'], fp_net_reduction=before['fp']-after['fp'])


def process_episode(job):
    from .temporal_experiment_tracker import CausalDetectionManager, TrackerConfig
    episode, options, common = job
    official = Path(options['official']) / episode
    output = Path(options['output']) / 'episodes' / episode
    output.mkdir(parents=True, exist_ok=True)
    sources = sorted(official.glob('frame_*.json'))
    if not sources:
        raise FileNotFoundError(f'Missing official episode: {official}')
    raw_sources = [(path, path.read_bytes()) for path in sources]
    source_hashes = {path.name: hashlib.sha256(raw).hexdigest() for path, raw in raw_sources}
    labels_path = Path(options['data_root']) / episode / 'frames.jsonl'
    binding = dict(common, episode=episode, official_receipts_sha256=digest(source_hashes))
    arrays = candidate_receipt = None
    if options['candidate_root']:
        from .temporal_candidates import load_episode
        candidate_path = Path(options['candidate_root']) / f'{episode}.npz'
        arrays, candidate_receipt = load_episode(candidate_path)
        binding['candidate_receipt_sha256'] = sha(candidate_path.with_suffix('.json'))
        if candidate_receipt['binding']['confidence'] != .3:
            raise ValueError('Expected predeclared low candidate threshold 0.3')
    # This label hash binds evaluation only. Label contents are not parsed until
    # both variants have produced and saved the entire episode's predictions.
    binding['evaluation_labels_sha256'] = sha(labels_path)
    report_path = output / 'evaluation.json'
    predictions_path = output / 'predictions.jsonl'
    if report_path.is_file() and predictions_path.is_file():
        saved = json.loads(report_path.read_text())
        if saved.get('binding') == binding and saved.get('predictions_sha256') == sha(predictions_path):
            return saved
        raise ValueError(f'Changed experiment binding; use a separate output: {output}')
    high_config = TrackerConfig(recover_low=False, require_roi_for_low=False)
    high = CausalDetectionManager(high_config)
    low = CausalDetectionManager(TrackerConfig(recover_low=True, require_roi_for_low=True)) if arrays is not None else None
    consistency = dict(frames=0, mismatches=0, max_box_difference_px=0., max_score_difference=0.,
                       bitwise_equal_frames=0, high_boxes_replaced_with_official=True,
                       box_tolerance_px=BOX_TOLERANCE, score_tolerance=SCORE_TOLERANCE)
    candidate_frames = {int(fid): i for i, fid in enumerate(arrays['frame_ids'])} if arrays is not None else {}
    candidate_rgb = {r['name']: r['sha256'] for r in candidate_receipt['binding']['rgb']} if candidate_receipt else {}
    if arrays is not None and set(candidate_frames) != {int(path.stem[6:]) for path in sources}:
        raise ValueError(f'Candidate/official frame coverage differs: {episode}')
    records = []
    diagnostics = {}
    temporary = predictions_path.with_name(predictions_path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('w') as stream:
            for path, raw_bytes in raw_sources:
                source = json.loads(raw_bytes)
                frame = int(path.stem.removeprefix('frame_'))
                raw = source['single_frame_detections']
                boxes, scores = as_arrays(raw)
                high_result = high.update(boxes, scores, frame)
                variants = dict(official=[compact(r) for r in source['detections']],
                                raw_single_frame=[compact(r) for r in raw],
                                persistent_high=[compact(r) for r in high_result['detections']])
                frame_diagnostics = dict(persistent_high=high_result['diagnostics'])
                if low is not None:
                    if source['identity']['weights_sha256'] != candidate_receipt['binding']['weights_sha256']:
                        raise ValueError('Candidate/official model weights differ')
                    if source['identity']['source_rgb_sha256'] != candidate_rgb.get(path.stem + '.png'):
                        raise ValueError('Candidate/official RGB source differs')
                    index = candidate_frames[frame]
                    left, right = arrays['offsets'][index:index+2]
                    cb, cs, cr = (arrays[key][left:right].copy() for key in ('boxes', 'scores', 'roi'))
                    selected = cs >= .8
                    same_shape = cb[selected].shape == boxes.shape and cs[selected].shape == scores.shape
                    bd = float(np.max(np.abs(cb[selected]-boxes))) if same_shape and len(boxes) else 0.
                    sd = float(np.max(np.abs(cs[selected]-scores))) if same_shape and len(scores) else 0.
                    consistency['frames'] += 1
                    consistency['max_box_difference_px'] = max(consistency['max_box_difference_px'], bd)
                    consistency['max_score_difference'] = max(consistency['max_score_difference'], sd)
                    consistency['bitwise_equal_frames'] += int(same_shape and bd == 0 and sd == 0)
                    if not same_shape or bd > BOX_TOLERANCE or sd > SCORE_TOLERANCE:
                        consistency['mismatches'] += 1
                        atomic_json(output/'candidate_mismatch.json', dict(episode=episode, frame=frame,
                            expected_count=len(scores), actual_count=int(selected.sum()), same_shape=same_shape,
                            box_difference_px=bd, score_difference=sd, consistency=consistency))
                        raise ValueError(f'High-score candidate mismatch; comparison rejected: {episode}/{path.stem}')
                    # Make the controlled comparison exact: high-score detections
                    # use published boxes/scores; only new low candidates differ.
                    cb[selected], cs[selected] = boxes, scores
                    low_result = low.update(cb, cs, frame, roi=cr)
                    variants['persistent_low_recovery'] = [compact(r) for r in low_result['detections']]
                    frame_diagnostics['persistent_low_recovery'] = low_result['diagnostics']
                for name, value in frame_diagnostics.items():
                    if value['prediction_only_detections'] != 0:
                        raise ValueError('Predicted-only boxes must not be emitted as measurements')
                    item = diagnostics.setdefault(name, dict(prediction_only_detections=0,
                        recovered_low_count=0, withheld_high_count=0))
                    for key in item:
                        item[key] += int(value.get(key, 0))
                record = dict(episode=episode, frame_index=frame, variants=variants, diagnostics=frame_diagnostics)
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        temporary.replace(predictions_path)
    finally:
        temporary.unlink(missing_ok=True)

    # Prediction has finished. Ground truth is used exclusively below.
    labels = {r['frame_idx']: r for r in (json.loads(line) for line in labels_path.read_text().splitlines() if line)}
    if set(labels) != {row['frame_index'] for row in records}:
        raise ValueError(f'Label/prediction frame coverage differs: {episode}')
    totals, changes, frame_deltas = {}, {}, []
    for record in records:
        truth_group = labels[record['frame_index']]['group']
        truth = dict(boxes=truth_group['bboxes_xywh'], target_ids=truth_group['ids'])
        frame_result = {}
        for matching, relaxed in (('strict', False), ('relaxed', True)):
            evaluated, cache = {}, {}
            for name, rows in record['variants'].items():
                key = tuple(detection_key(row) for row in rows)
                if key not in cache:
                    cache[key] = evaluate_rows(rows, truth, relaxed)
                error, counts = cache[key]
                # Sources differ across otherwise identical box lists. Low counts
                # require their own source tags, while matching itself is shared.
                counts = dict(counts)
                low_indices = {i for i, row in enumerate(rows) if row.get('source') == 'current_image_low_score'}
                false_indices = {row['prediction_index'] for row in error['false_positive_detections']}
                counts.update(low_score_detections=len(low_indices), low_score_tp=len(low_indices-false_indices),
                              low_score_fp=len(low_indices & false_indices))
                add_counts(totals.setdefault(name, {}).setdefault(matching, empty_counts()), counts)
                evaluated[name] = error
            comparisons = {name: compare_errors(evaluated['official'], error)
                           for name, error in evaluated.items() if name != 'official'}
            for name, delta in comparisons.items():
                add_counts(changes.setdefault(name, {}).setdefault(matching, {}), delta)
            if any(error['fp'] or error['fn'] for error in evaluated.values()):
                frame_result[matching] = dict(
                    variants={name: dict(tp=error['matched_count'], fp=error['fp'], fn=error['fn'],
                        missed_target_ids=[r['target_id'] for r in error['missed_ground_truth']],
                        false_positive_detections=error['false_positive_detections']) for name, error in evaluated.items()},
                    changes_vs_official=comparisons)
        if frame_result:
            frame_deltas.append(dict(episode=episode, frame_index=record['frame_index'], **frame_result))
    result = dict(schema=SCHEMA, status='complete', binding=binding, episode=episode,
                  split='train' if int(episode.split('_')[-1]) <= 800 else 'validation',
                  predictions_sha256=sha(predictions_path), metrics=totals, changes_vs_official=changes,
                  candidate_consistency=consistency, diagnostics=diagnostics, frame_deltas=frame_deltas)
    atomic_json(report_path, result)
    return result


def main(argv=None):
    from .temporal_experiment_tracker import TrackerConfig
    from .detection_report import RELAXED_MATCHING
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=PROJECT/'data')
    parser.add_argument('--official', type=Path, default=PROJECT/'results/uav_vision/detection/dinov3_rgb')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-root', type=Path)
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args(argv)
    if not 1 <= args.start <= args.end <= 1000:
        parser.error('Expected an episode range inside 1..1000')
    args.output = args.output.resolve()
    for protected in (args.data_root.resolve(), args.official.resolve(), (args.official.parent/'frame_features_cache').resolve()):
        if args.output == protected or protected in args.output.parents:
            parser.error('Output must be an isolated experiment directory')
    args.output.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), Path(__file__).with_name('temporal_experiment_tracker.py'),
             Path(__file__).with_name('detection_report.py')]
    common = dict(schema=SCHEMA, implementation_sha256={path.name: sha(path) for path in files},
                  protocol_sha256=sha(args.data_root/'protocol.json'),
                  high_config=asdict(TrackerConfig(recover_low=False, require_roi_for_low=False)),
                  low_config=asdict(TrackerConfig(recover_low=True, require_roi_for_low=True)) if args.candidate_root else None,
                  strict_matching=dict(method='score_ordered_iou', iou_threshold=.5), relaxed_matching=RELAXED_MATCHING,
                  labels_used_for_inference=False, predicted_only_boxes_count_as_detection=False)
    options = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    names = [f'episode_{i:06d}' for i in range(args.start, args.end+1)]
    atomic_json(args.output/'manifest.json', dict(common, episodes=names, status='running', options=options))
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(process_episode, (name, options, common)): name for name in names}
        for future in tqdm(as_completed(pending), total=len(pending), desc='Causal temporal comparison', unit='episode'):
            results.append(future.result())
    results.sort(key=lambda item: item['episode'])
    combined = {key: dict(episodes=0, metrics={}, changes_vs_official={}, diagnostics={}) for key in ('all', 'train', 'validation')}
    consistency = dict(frames=0, mismatches=0, bitwise_equal_frames=0, max_box_difference_px=0., max_score_difference=0.)
    with (args.output/'frame_deltas.jsonl').open('w') as stream:
        for item in results:
            for key in ('frames', 'mismatches', 'bitwise_equal_frames'):
                consistency[key] += item['candidate_consistency'][key]
            for key in ('max_box_difference_px', 'max_score_difference'):
                consistency[key] = max(consistency[key], item['candidate_consistency'][key])
            for delta in item['frame_deltas']:
                stream.write(json.dumps(dict(split=item['split'], **delta), ensure_ascii=False) + '\n')
            for scope in ('all', item['split']):
                target = combined[scope]
                target['episodes'] += 1
                for section in ('metrics', 'changes_vs_official'):
                    for name, matchings in item[section].items():
                        for matching, values in matchings.items():
                            add_counts(target[section].setdefault(name, {}).setdefault(matching, {}), values)
                for name, values in item['diagnostics'].items():
                    add_counts(target['diagnostics'].setdefault(name, {}), values)
    for scope in combined.values():
        for variant in scope['metrics'].values():
            for values in variant.values():
                values.update(precision=values['tp']/max(1, values['tp']+values['fp']),
                              recall=values['tp']/max(1, values['tp']+values['fn']),
                              f1=2*values['tp']/max(1, 2*values['tp']+values['fp']+values['fn']))
    report = dict(common, status='complete', results=combined, candidate_consistency=consistency,
                  elapsed_seconds=time.monotonic()-started, episodes=names,
                  notes=['Train episodes are descriptive, not independent generalization evidence.',
                         'Validation episodes 801..1000 are reported separately; no TEST partition is used.',
                         'No GT is used in prediction, tracking, candidate selection or threshold tuning.',
                         'All extra detections require a current RGB detector box; pure predictions are not emitted.'])
    atomic_json(args.output/'metrics.json', report)
    with (args.output/'summary.csv').open('w', newline='') as stream:
        keys = ['scope', 'variant', 'matching', 'frames', 'ground_truth', 'tp', 'fp', 'fn', 'precision', 'recall',
                'error_frames', 'low_score_detections', 'low_score_tp', 'low_score_fp']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for scope, grouped in combined.items():
            for name, matchings in grouped['metrics'].items():
                for matching, values in matchings.items():
                    writer.writerow(dict(scope=scope, variant=name, matching=matching, **values))
    atomic_json(args.output/'manifest.json', dict(common, episodes=names, status='complete', options=options,
        artifacts_sha256={name: sha(args.output/name) for name in ('metrics.json', 'summary.csv', 'frame_deltas.jsonl')}))
    print(json.dumps(dict(output=str(args.output), status='complete', all=combined['all']['metrics'],
                          validation=combined['validation']['metrics']), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
