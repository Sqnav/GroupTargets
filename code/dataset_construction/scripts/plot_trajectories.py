#!/usr/bin/env python3
"""Plot planned observer and group trajectories without simulator access.

AirSim NED X/Y are retained; the plotted height is -Z_NED. All positions and
trajectory lengths are measured in metres and the horizontal/vertical scales
are equal. Transition style follows the phase of its source observation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
from plan_preview_paths import check_real_path, commit_png, ensure_preview_directory, relocate_plan_preview
from runtime_layout import directory

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else directory(ROOT, path)


def read_trajectory(path: Path, source: str = "plan") -> dict:
    """Read a plan; retain the source argument for the planner's existing API."""
    if source != "plan":
        raise ValueError("Only planned trajectories are supported")
    document = json.loads(path.read_text())
    frames = document["frames"]
    metadata = document.get("metadata", {})
    if not frames:
        raise ValueError("Empty plan")

    observer = np.asarray([frame["observer_reference_ned"] for frame in frames], dtype=float)
    group = np.asarray([frame["group_positions_ned"] for frame in frames], dtype=float)
    if observer.shape != (len(frames), 3):
        raise ValueError("Observer positions must have shape (frames, 3)")
    if group.ndim != 3 or group.shape[0] != len(frames) or group.shape[2] != 3 or group.shape[1] < 1:
        raise ValueError("Group positions must have shape (frames, members, 3)")
    if not (np.isfinite(observer).all() and np.isfinite(group).all()):
        raise ValueError("Non-finite trajectory coordinates")

    frame_indices = np.asarray([frame["frame_idx"] for frame in frames], dtype=int)
    if np.any(np.diff(frame_indices) <= 0):
        raise ValueError("Frame indices must increase")
    phases = [frame.get("phase", "unknown") for frame in frames]
    labels = list(metadata.get("member_ids", metadata.get("group_ids", [])))
    if len(labels) != group.shape[1]:
        labels = [f"member_{index:02d}" for index in range(group.shape[1])]

    # Copy so conversion cannot modify the loaded plan.
    observer = observer.copy()
    group = group.copy()
    observer[:, 2] *= -1
    group[:, :, 2] *= -1
    return dict(observer=observer, group=group, phases=phases, labels=labels,
                frame_indices=frame_indices, metadata=metadata)


def transition_counts(trajectory: dict) -> dict:
    phases = trajectory["phases"][:-1]
    return {phase: phases.count(phase) for phase in sorted(set(phases))}


def add_path(ax, positions: np.ndarray, phases: list[str], color, width: float) -> None:
    if len(positions) > 1:
        segments = np.stack((positions[:-1], positions[1:]), axis=1)
        source_phases = np.asarray(phases[:-1])
        for phase in sorted(set(source_phases.tolist())):
            style = "--" if phase == "approach" else "-" if phase == "track" else ":"
            ax.add_collection3d(Line3DCollection(
                segments[source_phases == phase], colors=[color],
                linewidths=width, linestyles=style, alpha=.94))
    ax.scatter(*positions[0], color=[color], marker="o", s=38,
               edgecolors="white", linewidths=.65, depthshade=False, zorder=5)
    ax.scatter(*positions[-1], color=[color], marker="X", s=52,
               edgecolors="white", linewidths=.65, depthshade=False, zorder=6)


def plot_trajectory(trajectory: dict, episode: str, source: str, destination: Path) -> dict:
    if source != "plan":
        raise ValueError("Only planned trajectories are supported")
    observer, group = trajectory["observer"], trajectory["group"]
    counts = transition_counts(trajectory)
    frame_indices = trajectory["frame_indices"]
    fig = plt.figure(figsize=(13.5, 10), facecolor="white", layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    observer_color = "#172554"
    # Use tab20's saturated, well-separated entries for up to ten targets.
    palette = plt.get_cmap("tab20").colors
    colors = [palette[(2 * index + 2) % 20] for index in range(group.shape[1])]
    add_path(ax, observer, trajectory["phases"], observer_color, 2.7)
    handles = [Line2D([0], [0], color=observer_color, lw=2.7, label="Observer UAV")]
    for index, color in enumerate(colors):
        add_path(ax, group[:, index, :], trajectory["phases"], color, 1.65)
        handles.append(Line2D([0], [0], color=color, lw=1.9,
                              label=trajectory["labels"][index]))

    track_indices = [index for index, phase in enumerate(trajectory["phases"]) if phase == "track"]
    if track_indices:
        boundary = track_indices[0]
        ax.scatter(*observer[boundary], color=observer_color, marker="D", s=64,
                   edgecolors="white", linewidths=.9, depthshade=False, zorder=7)
        handles.append(Line2D([0], [0], color=observer_color, marker="D",
                              linestyle="None", label="Tracking entry"))
    handles.extend([
        Line2D([0], [0], color="#475569", lw=1.7, linestyle="--", label="Navigation"),
        Line2D([0], [0], color="#475569", lw=1.7, linestyle="-", label="Tracking"),
        Line2D([0], [0], color="#475569", marker="o", linestyle="None", label="Start"),
        Line2D([0], [0], color="#475569", marker="X", linestyle="None", label="End"),
    ])

    points = np.concatenate((observer, group.reshape(-1, 3)), axis=0)
    handover=trajectory['metadata'].get('radar_station',{}).get('handover')
    if handover:
        station_points=[]
        for station in handover['stations']:
            xyz=np.asarray(station['position_ned_m'],float)*[1.,1.,-1.]
            station_points.append(xyz)
            ax.scatter(*xyz,marker='^',s=95,color='#b91c1c',edgecolors='white',depthshade=False)
            ax.text(*xyz,station['station_id'],fontsize=9,color='#991b1b')
        points=np.concatenate((points,np.asarray(station_points)),axis=0)
        handles.append(Line2D([0],[0],color='#b91c1c',marker='^',linestyle='None',label='Fixed sensing stations'))
        for segment in handover['segments'][1:]:
            xyz=group[segment['start_frame']].mean(axis=0)
            ax.scatter(*xyz,marker='*',s=110,color='#b91c1c',edgecolors='white',depthshade=False)
        if len(handover['segments'])>1:
            handles.append(Line2D([0],[0],color='#b91c1c',marker='*',linestyle='None',label='Sensing handover'))
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    # A cube with equal box aspect preserves one-metre scale along every axis.
    half_span = max(float(np.max(high - low)) * .56, 5.)
    ax.set_xlim(center[0] - half_span, center[0] + half_span)
    ax.set_ylim(center[1] - half_span, center[1] + half_span)
    ax.set_zlim(center[2] - half_span, center[2] + half_span)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X / North (m)", labelpad=10)
    ax.set_ylabel("Y / East (m)", labelpad=10)
    ax.set_zlabel("Height = -Z_NED (m)", labelpad=10)
    ax.view_init(elev=24, azim=-58)
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.grid(True, alpha=.35)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((.965, .975, .99, 1.))
    detail = (f"{len(observer)} observations | frame indices {frame_indices[0]}-{frame_indices[-1]} | "
              f"{group.shape[1]} targets | navigation {counts.get('approach', 0)} actions, "
              f"tracking {counts.get('track', 0)} actions")
    if handover:
        detail+='\n'+' -> '.join(f"{s['station_id']}: frames {s['start_frame']}-{s['end_frame_exclusive']-1}" for s in handover['segments'])
    ax.set_title(f"{episode} - Planned 3D trajectories\n{detail}", fontsize=13, pad=20)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, .98),
              frameon=False, fontsize=9, handlelength=2.8)
    fig.text(.02, .012, "NED X/Y retained; height points upward. Equal metric axes. "
             "Dashed/solid segments use each transition's source phase.", fontsize=8, color="#475569")
    check_real_path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Render privately first: an existing different PNG is never overwritten.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".trajectory_plan_", suffix=".png", dir=destination.parent, delete=False) as handle:
            temporary = Path(handle.name)
        fig.savefig(temporary, dpi=170, facecolor="white", bbox_inches="tight")
        commit_png(temporary, destination)
    finally:
        plt.close(fig)
        if temporary is not None and temporary.exists():temporary.unlink()
    return dict(episode=episode, source="plan", output=str(destination),
                observations=len(observer), members=int(group.shape[1]),
                phase_actions=counts, frame_index_range=[int(frame_indices[0]), int(frame_indices[-1])])


def save_plan_preview(plan_path: Path, *, root: Path | None = None, output_dir: Path | None = None) -> dict:
    """Write official plan PNGs directly into their episode data folders."""
    root = ROOT if root is None else root
    episode = plan_path.stem
    canonical = directory(root, "plans") / f"{episode}.json"
    if output_dir is not None:
        output = output_dir / f"{episode}_plan.png"
    elif plan_path.absolute() != canonical.absolute():
        # An isolated diagnostic plan must never attach its plot to real data.
        output = plan_path.parent / "previews" / f"{episode}_plan.png"
    else:
        attached = relocate_plan_preview(root, episode, plan_path=plan_path)
        if attached["status"] in ("moved", "deduplicated", "already_present"):
            return dict(source="plan", **attached)
        output = ensure_preview_directory(root, episode)
    return plot_trajectory(read_trajectory(plan_path), episode, "plan", output)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", default=str(directory(ROOT,"plans")))
    parser.add_argument("--output-dir", help="Override default per-capture PNG locations with a flat output directory")
    parser.add_argument("--episode", action="append",
                        help="Episode directory/stem, repeat for multiple episodes")
    parser.add_argument("--plans-only", action="store_true",
                        help="Compatibility option; this command always draws plans only")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    plan_dir = resolve_path(args.plan_dir)
    output_dir = resolve_path(args.output_dir) if args.output_dir else None
    selected = set(args.episode or [])
    if any(Path(name).name != name or name in (".", "..") for name in selected):
        raise ValueError("--episode expects a directory name, not a path")
    jobs, errors, written = [], [], []
    for path in sorted(plan_dir.glob("episode_*.json")):
        if not selected or path.stem in selected:
            jobs.append((path.stem, path))
    matched = {episode for episode, _ in jobs}
    for name in sorted(selected - matched):
        errors.append(dict(episode=name, error="Requested episode has no matching plan"))
    for episode, path in jobs:
        try:
            written.append(save_plan_preview(path, output_dir=output_dir))
        except Exception as exc:
            errors.append(dict(episode=episode, source="plan", error=str(exc), input=str(path)))
    result = dict(written=written, errors=errors)
    print(json.dumps(result, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
