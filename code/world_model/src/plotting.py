"""A small sample of actual fusion observations and separately labelled CV forecasts."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def equal_axes(axis, points):
    finite = np.asarray(points, float).reshape(-1, 3)
    finite = finite[np.isfinite(finite).all(-1)]
    if not len(finite):
        return
    low, high = finite.min(0), finite.max(0)
    middle = (high+low)/2
    radius = max(float((high-low).max())*.6, 2.)
    axis.set_xlim(middle[0]-radius, middle[0]+radius)
    axis.set_ylim(middle[1]-radius, middle[1]+radius)
    axis.set_zlim(middle[2]-radius, middle[2]+radius)
    axis.set_box_aspect((1, 1, 1))


def render_samples(output, episodes, per_episode, evaluator):
    if per_episode <= 0:
        return []
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/f'group_targets_world_plots_{os.getuid()}'))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import colormaps
    output = Path(output)
    paths = []
    for name in sorted(episodes):
        folder = output/'predictions'/name
        states = {r['frame_idx']: r for r in read_rows(folder/'states.jsonl')}
        forecasts = {r['origin_frame_idx']: r for r in read_rows(folder/'forecasts.jsonl')}
        labels = evaluator.labels_for_episode(name)
        label_ids = sorted(labels)
        eligible = lambda horizon: [fid for fid in sorted(forecasts)
                                    if len(label_ids)-label_ids.index(fid)-1 >= horizon]
        ids = eligible(10) or eligible(5) or sorted(forecasts) or sorted(states)
        indices = np.unique(np.linspace(0, len(ids)-1, min(per_episode, len(ids))).round().astype(int)) if ids else []
        for index in indices:
            fid = ids[index]
            state = states[fid]
            truth = labels[fid]
            figure = Figure(figsize=(16, 7), layout='constrained')
            FigureCanvasAgg(figure)
            left = figure.add_subplot(121, projection='3d')
            right = figure.add_subplot(122, projection='3d')
            gt = np.asarray(truth['positions_base_local'])
            if len(gt):
                left.scatter(*gt.T, marker='x', s=70, c='black', label='GT members (offline)')
            left_points = list(gt)
            right_points = []
            past = {uid: gid for old in sorted(labels) if old <= fid
                    for uid, gid in labels[old]['detection_uid_to_gt_id'].items()}
            futures = forecasts.get(fid, {}).get('predictions', [])
            for member in state['members']:
                identifier = member['world_track_id']
                color = colormaps['tab20']((int(identifier)-1) % 20)
                position = np.asarray(member['position_3d'], float)
                observed = (member.get('valid', False) and member['observed']
                            and position.shape == (3,) and np.isfinite(position).all())
                if observed:
                    left_points.append(position)
                    left.scatter(*position, color=color, marker='o', s=60)
                    left.text(*position, f' UAV{identifier}', fontsize=11, color=color)
                uid = member.get('detection_uid') or member.get('last_detection_uid')
                gid = past.get(uid)
                if observed and gid in truth['ids']:
                    target = gt[truth['ids'].index(gid)]
                    left.plot(*np.stack([position, target]).T, color=color, alpha=.6, linewidth=1.)
                trajectory = [position] if observed else []
                gt_trajectory = [gt[truth['ids'].index(gid)]] if gid in truth['ids'] else []
                for future in futures:
                    matches = [m for m in future['members'] if m['world_track_id'] == identifier]
                    if matches:
                        trajectory.append(matches[0]['position_3d'])
                    target = labels.get(future['frame_idx'])
                    if target is not None and gid in target['ids']:
                        gt_trajectory.append(target['positions_base_local'][target['ids'].index(gid)])
                trajectory = np.asarray(trajectory).reshape(-1, 3)
                right_points.extend(trajectory)
                if len(trajectory):
                    right.plot(*trajectory.T, color=color, linewidth=2, label=f'UAV{identifier}')
                    right.scatter(*trajectory[-1], color=color, marker='o', s=35)
                if gt_trajectory:
                    gt_trajectory = np.asarray(gt_trajectory)
                    right_points.extend(gt_trajectory)
                    right.plot(*gt_trajectory.T, color=color, linestyle='--', linewidth=1.5, alpha=.8)
            group = state['group']
            if group['valid']:
                left.scatter(*group['center'], color='red', marker='D', s=100, label='Estimated group center')
            if len(gt):
                left.scatter(*truth['center'], color='black', marker='+', s=130, label='GT group center')
            missing = sum(not m.get('observed', False) for m in state['members'])
            left.set_title(f'Raw observations t={state["physical_time_s"]:.2f}s | missing={missing}', fontsize=15)
            right.set_title('Raw CV baseline: solid forecast / dashed GT', fontsize=15)
            if not futures:
                right.text2D(.04, .9, 'Insufficient history for configured rollout', transform=right.transAxes, fontsize=12)
            for axis, points in ((left, left_points), (right, right_points)):
                axis.set_xlabel('base_local x (m)', fontsize=12)
                axis.set_ylabel('base_local y (m)', fontsize=12)
                axis.set_zlabel('base_local z (m)', fontsize=12)
                axis.tick_params(labelsize=10)
                equal_axes(axis, points)
                handles, _ = axis.get_legend_handles_labels()
                if handles:
                    axis.legend(fontsize=10, loc='upper left', ncol=1 if axis is left else 2)
            figure.suptitle(f'G1 HGMWM | {name} | frame {fid:05d} | GT is display/evaluation only', fontsize=16)
            relative = f'visualizations/{name}/frame_{fid:05d}.png'
            path = output/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, dpi=130)
            figure.clear()
            paths.append(relative)
    return paths
