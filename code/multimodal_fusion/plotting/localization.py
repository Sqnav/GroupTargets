"""Read-only plots of completed B0/B1/B2 localization artifacts.

GT is loaded only for display. Detection assignments reproduce the evaluation's
2-D IoU matching, and must reproduce its saved errors before a 3-D plot is made.
No model, checkpoint, training cache, radar volume, or Torch import is needed.
"""
import json
import os
from pathlib import Path

import numpy as np

from ..scripts.common import atomic_json, digest, sha_file


SCHEMA = 'fusion_localization_visualizations_v1'
MODELS = ('B0', 'B1', 'B2')
COLORS = {'B0': '#2478b4', 'B1': '#e68b21', 'B2': '#239764'}


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError(f'Invalid localization JSON: {path}') from error


def _rows(path):
    result = {}
    source = _read(path) if Path(path).suffix == '.json' else [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for row in source:
        key = (str(row['episode_id']), int(row['frame_idx']))
        if key in result:
            raise ValueError(f'Duplicate localization frame {key}: {path}')
        result[key] = row
    return result


def _figure():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(16, 7), dpi=130)
    FigureCanvasAgg(figure)
    return figure


def _sample(values, count, explicit=None, *, kind, result=None):
    values = sorted(values)
    if explicit is not None:
        if isinstance(explicit, str):
            explicit = [item.strip() for item in explicit.split(',') if item.strip()]
        selected = [str(v) if str(v).startswith('episode_') else f'episode_{int(v):06d}'
                    for v in explicit] if kind == 'episodes' else [int(v) for v in explicit]
        if len(set(selected)) != len(selected):
            raise ValueError(f'Duplicate localization {kind}: {selected}')
        unavailable = sorted(set(selected)-set(values))
        if unavailable:
            if result is None:
                raise ValueError(f'Unknown localization {kind}: {unavailable}')
            result['pending'].append(f'Selected {kind} have no completed Validation localization result: {unavailable}')
            result['missing'] += len(unavailable)
        return sorted(set(selected)&set(values))
    if int(count) <= 0:
        raise ValueError(f'plot_{kind} must be positive')
    if len(values) <= count:
        return values
    return [values[index] for index in np.unique(np.linspace(0, len(values)-1, int(count)).round().astype(int))]


def _artifact(root, marker, relative, sources):
    path = root / relative
    expected = marker.get('artifacts_sha256', {}).get(relative)
    if expected is None or not path.is_file() or sha_file(path) != expected:
        raise ValueError(f'Completed localization artifact is missing or changed: {path}')
    sources[str(path.resolve())] = expected
    return path


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else np.nan


def _draw_metrics(figure, metrics):
    axes = figure.subplots(1, 2)
    keys = ('position_rmse_m', 'position_mae_m', 'position_p95_m', 'depth_rmse_m')
    labels = ('3D RMSE', '3D MAE', '3D P95', 'Depth RMSE')
    for m, model in enumerate(MODELS):
        values = [_finite(metrics['models'][model]['overall'].get(key)) for key in keys]
        bars = axes[0].bar(np.arange(4)+(m-1)*.24, values, width=.24, color=COLORS[model], label=model)
        axes[0].bar_label(bars, labels=[f'{v:.2f}' if np.isfinite(v) else 'N/A' for v in values], fontsize=10, padding=3)
        success = [100*_finite(metrics['models'][model]['overall'].get(key)) for key in ('success_1m', 'success_3m')]
        bars = axes[1].bar(np.arange(2)+(m-1)*.24, success, width=.24, color=COLORS[model], label=model)
        axes[1].bar_label(bars, labels=[f'{v:.1f}%' if np.isfinite(v) else 'N/A' for v in success], fontsize=11, padding=3)
    axes[0].set(xticks=np.arange(4), xticklabels=labels, ylabel='Error (m)', title='Matched, valid members')
    axes[1].set(xticks=np.arange(2), xticklabels=('Error <= 1 m', 'Error <= 3 m'),
                ylabel='All-GT success (%)', ylim=(0, 112), title='Unmatched GT counts as failure')
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
        axis.legend(fontsize=11)
        axis.tick_params(labelsize=11)
    counts = ' | '.join(f"{m}: {metrics['models'][m]['overall'].get('matched_count', '?')}/"
                        f"{metrics['models'][m]['overall'].get('gt_count', '?')} matched/GT" for m in MODELS)
    figure.suptitle('Fusion localization: B0 visual / B1 independent / B2 shared evidence', fontsize=16)
    figure.text(.5, .025, 'Validation only. Fixed detection-to-GT 2-D IoU assignment; no 3-D reassignment.\n'+counts,
                ha='center', fontsize=11)
    figure.tight_layout(rect=(0, .08, 1, .94))


def _draw_training(figure, history, model):
    axes = figure.subplots(1, 2)
    epochs = [int(row['epoch']) for row in history]
    for axis, key, label in zip(axes, ('loss', 'position_rmse_m'), ('Loss', '3D RMSE (m)')):
        for split, color in (('train', '#2478b4'), ('validation', '#e68b21')):
            values = [_finite(row.get(split, {}).get(key)) for row in history]
            axis.plot(epochs, values, color=color, linewidth=2, label=split.upper())
        axis.set(xlabel='Epoch', ylabel=label, title=label)
        axis.grid(alpha=.25)
        axis.legend(fontsize=12)
        axis.tick_params(labelsize=11)
    figure.suptitle(f'{model}: saved training history', fontsize=17)
    figure.tight_layout(rect=(0, 0, 1, .94))


def _draw_timeline(figure, episode, evaluation, predictions):
    axes = figure.subplots(1, 2)
    curves = {}
    for model in MODELS:
        rows = sorted((key, row) for key, row in evaluation[model].items() if key[0] == episode)
        time, error = [], []
        for key, row in rows:
            time.append(float(predictions[model][key]['physical_time_s']))
            values = np.asarray(row['errors_m'], float)
            error.append(float(np.sqrt(np.mean(values**2))) if values.size else np.nan)
        curves[model] = (np.asarray(time), np.asarray(error))
        axes[0].plot(time, error, label=model, color=COLORS[model], linewidth=2)
    for other, color in (('B0', COLORS['B0']), ('B1', COLORS['B1'])):
        if np.array_equal(curves['B2'][0], curves[other][0]):
            axes[1].plot(curves['B2'][0], curves['B2'][1]-curves[other][1], label=f'B2 - {other}', color=color, linewidth=2)
    axes[0].set(ylabel='Matched-member 3D RMSE (m)', title='Per-frame error')
    axes[1].axhline(0, color='black', linewidth=1)
    axes[1].set(ylabel='RMSE difference (m)', title='Negative difference means improvement')
    for axis in axes:
        axis.set_xlabel('Physical time (s)')
        axis.grid(alpha=.25)
        axis.legend(fontsize=12)
        axis.tick_params(labelsize=11)
    figure.suptitle(f'{episode}: validation error over time', fontsize=17)
    figure.text(.5, .02, 'Saved evaluation errors; gaps mean no valid matched target. No temporal smoothing.', ha='center', fontsize=11)
    figure.tight_layout(rect=(0, .05, 1, .94))


def _load_display_sources(root, marker, data_root, visual_root, query_root, episode, sources):
    """Read just one sampled capture episode; never read ROI/weights/IQ."""
    from ..scripts.v2g import checked_index, verify_artifact
    from ..diagnostics.vision_geometry import SOURCE
    dataset = marker['binding']['datasets']['validation']
    if sha_file(SOURCE) != dataset['geometry_implementation_sha256']:
        raise ValueError('Original 2-D geometry/matching implementation changed since localization evaluation')
    sources[str(SOURCE.resolve())] = dataset['geometry_implementation_sha256']
    protocol_path = data_root / 'protocol.json'
    summary_path = query_root / 'summary.json'
    for path, expected in ((protocol_path, dataset['protocol_sha256']),
                           (summary_path, dataset['query_summary_sha256'])):
        if sha_file(path) != expected:
            raise ValueError(f'Localization display source version differs: {path}')
        sources[str(path.resolve())] = expected
    protocol, summary = _read(protocol_path), _read(summary_path)
    if summary.get('status') != 'complete':
        raise ValueError('D1 query summary is incomplete')
    capture = data_root / episode
    for filename in ('frames.jsonl', 'metadata.json'):
        path = capture / filename
        expected = protocol['episodes'][episode]['files'][filename]
        if sha_file(path) != expected:
            raise ValueError(f'Capture changed since publication: {path}')
        sources[str(path.resolve())] = expected
    truth = {}
    for line in (capture/'frames.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fid = int(row['frame_idx'])
        if fid in truth:
            raise ValueError('Duplicate capture frame')
        truth[fid] = row
    metadata = _read(capture/'metadata.json')
    detection = visual_root / 'detection/prediction_results/current'
    index = checked_index(detection)
    for relative in ('manifest.json', f'predictions/{episode}/frames.jsonl'):
        verify_artifact(detection, relative, index)
        sources[str((detection/relative).resolve())] = index[relative]
    sources[str((detection/'complete.json').resolve())] = sha_file(detection/'complete.json')
    manifest = _read(detection/'manifest.json')
    if manifest.get('binding', manifest)['phase_complete_sha256'] != summary['visual_profile']['frozen_predictions_sha256']:
        raise ValueError('Detection and localization frozen source differ')
    detections = {}
    for line in (detection/f'predictions/{episode}/frames.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fid = int(row['frame_idx'])
        if fid in detections:
            raise ValueError('Duplicate detection frame')
        detections[fid] = row
    return truth, metadata, detections, summary


def _frame_display(key, data_root, query_root, truth, metadata, detections, summary, evaluation, predictions, sources):
    from ..diagnostics.vision_geometry import match_boxes
    episode, fid = key
    query_path = query_root / 'rectangular' / episode / f'frame_{fid:05d}.json'
    record = _read(query_path)
    checksum = record.get('content_sha256')
    if record.get('schema') != 'visual_ray_radar_queries_v1' or digest({k:v for k,v in record.items() if k != 'content_sha256'}) != checksum:
        raise ValueError(f'Changed D1 query receipt: {query_path}')
    if (record['binding']['visual_profile'] != summary['visual_profile'] or
            record['binding']['config_sha256'] != digest(summary['config'])):
        raise ValueError('D1 frame and summary versions differ')
    if (record['episode_id'], int(record['frame_idx'])) != key or record['coordinate_frame'] != 'base_local':
        raise ValueError('D1 frame identity/coordinate mismatch')
    query_npz = query_path.with_suffix('.npz')
    if sha_file(query_npz) != record['npz_sha256']:
        raise ValueError('Changed D1 query arrays')
    sources[str(query_path.resolve())] = sha_file(query_path)
    sources[str(query_npz.resolve())] = record['npz_sha256']
    with np.load(query_npz, allow_pickle=False) as arrays:
        uids = arrays['detection_uids'].tolist()
        origins = arrays['ray_origin'].copy()
        directions = arrays['ray_direction'].copy()
    members = record['members']
    if uids != [member['detection_uid'] for member in members] or len(set(uids)) != len(uids):
        raise ValueError('D1 member UID mismatch')
    if origins.shape != (len(uids),3) or directions.shape != (len(uids),3) or not np.isfinite(origins).all() or not np.allclose(np.linalg.norm(directions,axis=1),1,atol=1e-6):
        raise ValueError('Invalid D1 rays')
    coord = record['coordinate_transform']
    origin, basis = np.asarray(coord['origin_ned'], float), np.asarray(coord['basis_columns_in_ned'], float)
    if origin.shape != (3,) or basis.shape != (3,3) or not np.isfinite(origin).all() or not np.allclose(basis.T@basis, np.eye(3), atol=1e-6):
        raise ValueError('Invalid base_local transform')
    extrinsics = data_root / episode / 'echoes/metadata.json'
    if sha_file(extrinsics) != coord['extrinsics_sha256']:
        raise ValueError('Base-local extrinsics changed')
    sources[str(extrinsics.resolve())] = coord['extrinsics_sha256']
    extrinsic_data = _read(extrinsics)
    if not np.allclose(extrinsic_data['station_position_ned_m'], origin, atol=1e-8) or not np.allclose(extrinsic_data['array_basis_in_ned'], basis, atol=1e-8):
        raise ValueError('D1 and capture radar coordinate transforms differ')
    group = truth[fid]['group']
    gt = (np.asarray(group['positions_ned'], float).reshape(-1,3)-origin)@basis
    if len(gt) != len(group['ids']) or not np.isfinite(gt).all():
        raise ValueError('Invalid GT positions')
    det_rows = detections[fid]['detections']
    by_uid = {row['detection_uid']: row for row in det_rows}
    if len(by_uid) != len(det_rows) or set(uids) != set(by_uid):
        raise ValueError('Detection/query population differs')
    pairs = match_boxes([by_uid[uid]['bbox_xyxy'] for uid in uids], group['bboxes_xywh'], .5)
    valid = np.asarray([member['localization_valid'] for member in members], bool)
    matches = {}
    for i, j in pairs:
        depth = (gt[j]-origins[i])@directions[i]
        if valid[i] and np.isfinite(depth) and depth > 0:
            matches[uids[i]] = j
    matched_uids = [uid for uid in uids if uid in matches]
    for model in MODELS:
        row, result = evaluation[model][key], predictions[model][key]
        if result['coordinate_frame'] != 'base_local' or result['detection_uids'] != uids:
            raise ValueError('Prediction coordinate/member population differs')
        if result['track_ids'] != [member['track_id'] for member in members]:
            raise ValueError('Prediction/query Track IDs differ')
        if row['matched_uids'] != matched_uids or int(row['gt_count']) != len(gt):
            raise ValueError('Saved evaluation and display 2-D matches differ; no 3-D rematching is allowed')
        predicted = np.asarray(result['position_3d'], np.float32).reshape(-1,3)
        errors = [float(np.linalg.norm(predicted[i]-np.asarray(gt[matches[uid]], np.float32)))
                  for i, uid in enumerate(uids) if uid in matches]
        if not np.allclose(errors, row['errors_m'], rtol=1e-4, atol=1e-3):
            raise ValueError('Saved evaluation error differs from displayed GT/prediction')
        if not np.isclose(result['physical_time_s'], fid*metadata['frame_interval_s'], rtol=0, atol=1e-6):
            raise ValueError('Prediction/capture physical time differs')
    return dict(gt=gt, gt_ids=group['ids'], matches=matches, uids=uids,
                missed_gt=[j for j in range(len(gt)) if j not in matches.values()],
                key=key, predictions={m:predictions[m][key] for m in MODELS},
                evaluation={m:evaluation[m][key] for m in MODELS})


def _draw_frame(figure, display):
    axis = figure.add_subplot(121, projection='3d')
    errors_axis = figure.add_subplot(122)
    gt, missed = display['gt'], display['missed_gt']
    axis.scatter(*gt.T, marker='x', s=65, c='black', label='GT (all members)', depthshade=False)
    if missed:
        axis.scatter(*gt[missed].T, marker='o', facecolors='none', edgecolors='#cf268b', s=160,
                     linewidths=2, label='Unmatched GT', depthshade=False)
    for point, gt_id in zip(gt, display['gt_ids']):
        axis.text(*point, ' GT '+str(gt_id).removeprefix('member_'), fontsize=10)
    points = [gt]
    for index, model in enumerate(MODELS):
        row = display['predictions'][model]
        pred = np.asarray(row['position_3d'], float).reshape(-1,3)
        valid = np.asarray(row['localization_valid'], bool) & np.isfinite(pred).all(axis=1)
        points.append(pred[valid])
        axis.scatter(*pred[valid].T, marker=('o','^','s')[index], s=45, c=COLORS[model], label=model, depthshade=False)
        for i, uid in enumerate(display['uids']):
            if valid[i] and uid in display['matches']:
                pair = np.vstack((gt[display['matches'][uid]], pred[i]))
                axis.plot(*pair.T, color=COLORS[model], linewidth=.9, alpha=.55)
            if model == 'B2' and valid[i]:
                axis.text(*pred[i], f" T{row['track_ids'][i]}", fontsize=9, color=COLORS[model])
        saved = display['evaluation'][model]
        mapping = dict(zip(saved['matched_uids'], saved['errors_m']))
        errors_axis.bar(np.arange(len(display['uids']))+(index-1)*.24,
                        [mapping.get(uid, np.nan) for uid in display['uids']], width=.24, color=COLORS[model], label=model)
    combined = np.concatenate(points)
    if len(combined):
        center = (combined.max(axis=0)+combined.min(axis=0))/2
        half = max(float(np.ptp(combined, axis=0).max())*.6, 1.)
        axis.set_xlim(center[0]-half, center[0]+half)
        axis.set_ylim(center[1]-half, center[1]+half)
        axis.set_zlim(center[2]-half, center[2]+half)
    axis.set_box_aspect((1,1,1))
    axis.set(xlabel='Base X (m)', ylabel='Base Y (m)', zlabel='Base Z (m)', title='Fixed detection-to-GT correspondence')
    axis.legend(fontsize=10, loc='upper left')
    ids = display['predictions']['B0']['track_ids']
    errors_axis.set(xticks=np.arange(len(ids)), xticklabels=[f'T{v}' for v in ids], ylabel='3D error (m)', xlabel='Prediction Track ID', title='Saved per-member evaluation error')
    errors_axis.tick_params(labelsize=11)
    errors_axis.grid(axis='y', alpha=.25)
    errors_axis.legend(fontsize=12)
    episode, fid = display['key']
    figure.suptitle(f"{episode} / frame {fid:05d} / {display['predictions']['B0']['physical_time_s']:.2f} s", fontsize=17)
    matched = len(display['matches'])
    figure.text(.5, .025, f"GT {len(gt)} | predictions {len(ids)} | matched {matched} | unmatched GT {len(missed)} | "
                f"unmatched/invalid predictions {len(ids)-matched}\n"
                'GT is display-only; labels T are predicted Track IDs. Unmatched predictions have no error bar.', ha='center', fontsize=11)
    figure.tight_layout(rect=(0, .08, 1, .94))


def render_localization(localization_root, destination, *, data_root, visual_root=None,
                        query_root=None, plot_episodes=5, plot_frames=3, episodes=None,
                        frames=None, check_only=False):
    """Render completed validation results; missing stages remain explicitly pending."""
    root, destination = Path(localization_root), Path(destination).resolve()
    visual_root = Path(visual_root) if visual_root is not None else root.parent.parent/'uav_vision'
    query_root = Path(query_root) if query_root is not None else root.parent/'radar_queries'
    data_root = Path(data_root)
    for source in (root, data_root, visual_root, query_root):
        source = source.resolve()
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError('Localization pictures must use a separate directory from their source data')
    result = dict(status='pending', images=[], reused=0, missing=0, pending=[])
    marker_path = root / 'complete.json'
    if not marker_path.is_file() or _read(marker_path).get('status') != 'complete':
        result['pending'].append('B0/B1/B2 localization has no completed result yet.')
        return result
    marker = _read(marker_path)
    base_sources = {str(marker_path.resolve()):sha_file(marker_path), str(Path(__file__).resolve()):sha_file(__file__)}
    metric_path = _artifact(root, marker, 'metrics.json', base_sources)
    metrics = _read(metric_path)
    if not all(model in metrics.get('models', {}) for model in MODELS):
        raise ValueError('Expected completed B0/B1/B2 localization metrics')
    evaluation, predictions = {}, {}
    for model in MODELS:
        evaluation[model] = _rows(_artifact(root, marker, f'{model}/evaluation_rows.json', base_sources))
        predictions[model] = _rows(_artifact(root, marker, f'{model}/validation_predictions.jsonl', base_sources))
        if set(evaluation[model]) != set(predictions[model]):
            raise ValueError(f'{model} prediction/evaluation frame coverage differs')
        for key, row in evaluation[model].items():
            if len(row['errors_m']) != len(row['matched_uids']) or not np.isfinite(row['errors_m']).all():
                raise ValueError(f'Invalid saved evaluation errors: {model} {key}')
    if any(set(evaluation[model]) != set(evaluation['B0']) for model in MODELS):
        raise ValueError('B0/B1/B2 validation frame populations differ')
    for key in evaluation['B0']:
        if any(evaluation[m][key]['matched_uids'] != evaluation['B0'][key]['matched_uids'] for m in MODELS):
            raise ValueError('B0/B1/B2 paired comparison uses different matched members')
        if any(evaluation[m][key]['gt_count'] != evaluation['B0'][key]['gt_count'] for m in MODELS):
            raise ValueError('B0/B1/B2 paired comparison uses different GT populations')
        time = predictions['B0'][key]['physical_time_s']
        if not np.isfinite(time) or any(not np.isclose(predictions[m][key]['physical_time_s'],time,rtol=0,atol=1e-8) for m in MODELS):
            raise ValueError('B0/B1/B2 physical frame times differ')

    checked_snapshots = {}

    def verify_sources(sources):
        for source, expected in sources.items():
            stat = Path(source).stat()
            snapshot = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, expected)
            if checked_snapshots.get(source) != snapshot:
                if sha_file(source) != expected:
                    raise ValueError(f'Localization input changed during visualization: {source}')
                checked_snapshots[source] = snapshot

    def emit(relative, sources, draw, info=None):
        path = destination / relative
        receipt = path.with_suffix('.json')
        binding = dict(schema=SCHEMA, sources=sources, plot=relative,
                       scope='validation', GT_used_for_prediction=False,
                       matching='original detection-to-GT 2-D IoU >= 0.5; no 3-D rematching', plot_info=info or {})
        if path.is_file() and receipt.is_file():
            saved = _read(receipt)
            if saved.get('binding') == binding and saved.get('png_sha256') == sha_file(path):
                result['images'].append(str(path))
                result['reused'] += 1
                return
        if check_only:
            result['missing'] += 1
            return
        # A producer replacing results during visualization must never result in
        # a plot being stamped with the old completion/source binding.
        verify_sources(sources)
        figure = _figure()
        draw(figure)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
        try:
            figure.savefig(tmp, format='png', dpi=130)
            verify_sources(sources)
            tmp.replace(path)
        finally:
            figure.clear()
            tmp.unlink(missing_ok=True)
        atomic_json(receipt, dict(schema=SCHEMA, binding=binding, png_sha256=sha_file(path)))
        result['images'].append(str(path))

    emit('metrics_overview.png', dict(base_sources), lambda fig:_draw_metrics(fig, metrics))
    for model in ('B1', 'B2'):
        relative = f'{model}/history.json'
        if relative not in marker.get('artifacts_sha256', {}):
            result['pending'].append(f'{model}: no saved training history.')
            continue
        sources = dict(base_sources)
        history = _read(_artifact(root, marker, relative, sources))
        if not history:
            result['pending'].append(f'{model}: empty training history.')
            continue
        emit(f'training/{model}.png', sources, lambda fig, h=history, m=model:_draw_training(fig, h, m))
    names = _sample({key[0] for key in evaluation['B0']}, plot_episodes, episodes, kind='episodes', result=result)
    if not names:
        result['pending'].append('No validation frames are available.')
    for episode in names:
        emit(f'timelines/{episode}.png', dict(base_sources),
             lambda fig, name=episode:_draw_timeline(fig, name, evaluation, predictions), dict(episode_id=episode))
        selected = _sample({key[1] for key in evaluation['B0'] if key[0] == episode}, plot_frames, frames, kind='frames', result=result)
        if not selected:
            continue
        needed = (data_root/'protocol.json', data_root/episode/'frames.jsonl', data_root/episode/'metadata.json',
                  data_root/episode/'echoes/metadata.json', query_root/'summary.json',
                  visual_root/'detection/prediction_results/current/complete.json')
        absent = [str(path) for path in needed if not path.is_file()]
        if absent:
            result['missing'] += len(selected)
            result['pending'].append(f'{episode}: 3-D GT display sources missing: '+', '.join(absent))
            continue
        sources = dict(base_sources)
        truth, metadata, detections, summary = _load_display_sources(root, marker, data_root, visual_root, query_root, episode, sources)
        for fid in selected:
            query_receipt = query_root/'rectangular'/episode/f'frame_{fid:05d}.json'
            if not query_receipt.is_file() or not query_receipt.with_suffix('.npz').is_file():
                result['missing'] += 1
                result['pending'].append(f'{episode}/{fid}: D1 source missing for GT display.')
                continue
            frame_sources = dict(sources)
            display = _frame_display((episode,fid), data_root, query_root, truth, metadata, detections,
                                     summary, evaluation, predictions, frame_sources)
            info = dict(episode_id=episode, frame_idx=fid, all_gt_count=len(display['gt']),
                        unmatched_gt_count=len(display['missed_gt']), matched_detection_uids=list(display['matches']))
            emit(f'frames/{episode}/frame_{fid:05d}.png', frame_sources, lambda fig, d=display:_draw_frame(fig,d), info)
    result['status'] = ('partial' if result['images'] else 'pending') if result['pending'] or result['missing'] else 'complete'
    return result
