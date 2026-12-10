"""Isolated RGB-only low-score candidates for causal temporal experiments.

This runner freezes the existing detector and never touches the production ROI
cache or reads labels. Run one process per selected GPU; each episode is atomic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .dinov3_detector import DEFAULT_WEIGHTS, sha256
from .shared_observations import FrozenROIExtractor


PROJECT = Path(__file__).resolve().parents[3]
SCHEMA = "temporal_low_score_candidates_v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _atomic_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _episode_name(value):
    return f"episode_{int(str(value).removeprefix('episode_')):06d}"


def _validate(arrays):
    frames = arrays["frame_ids"]
    offsets = arrays["offsets"]
    boxes, scores, roi = (arrays[k] for k in ("boxes", "scores", "roi"))
    if offsets.shape != (len(frames) + 1,) or offsets[0] != 0:
        raise ValueError("Invalid candidate frame offsets")
    if np.any(np.diff(offsets) < 0) or np.any(np.diff(frames) <= 0):
        raise ValueError("Unordered candidate frames/offsets")
    n = int(offsets[-1])
    if boxes.shape != (n, 4) or scores.shape != (n,) or roi.shape != (n, 1024):
        raise ValueError("Invalid candidate shapes")
    if not all(np.isfinite(x).all() for x in (boxes, scores, roi)):
        raise ValueError("Nonfinite candidates")


def load_episode(path, expected_binding=None):
    """Load a validated cache; offsets delimit arrays for each frame ID."""
    path = Path(path)
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt.get("schema") != SCHEMA:
        raise ValueError("Unknown candidate cache schema")
    if expected_binding is not None and receipt.get("binding") != expected_binding:
        raise ValueError("Candidate cache binding differs")
    if receipt.get("sha256") != sha256(path):
        raise ValueError("Candidate cache checksum differs")
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    _validate(arrays)
    return arrays, receipt


def _compare_official(root, episode, frame, boxes, scores, high_threshold=.8):
    path = Path(root) / episode / (frame + ".npz")
    if not path.is_file():
        return dict(frame=frame, status="missing_official_cache")
    with np.load(path, allow_pickle=False) as saved:
        expected_boxes, expected_scores = saved["boxes"], saved["scores"]
    selected = scores >= high_threshold
    boxes, scores = boxes[selected], scores[selected]
    same_shape = expected_boxes.shape == boxes.shape and expected_scores.shape == scores.shape
    box_difference = float(np.max(np.abs(expected_boxes - boxes))) if same_shape and len(boxes) else 0.0
    score_difference = float(np.max(np.abs(expected_scores - scores))) if same_shape and len(scores) else 0.0
    return dict(frame=frame, status="compared", expected_count=len(expected_scores),
                actual_count=len(scores), same_shape=same_shape,
                max_box_difference_px=box_difference if same_shape else None,
                max_score_difference=score_difference if same_shape else None,
                agrees_within_tolerance=bool(same_shape and box_difference <= .02 and score_difference <= 1e-4),
                comparison_only=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--output", type=Path, required=True,
                        help="Dedicated experiment candidate cache directory")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--confidence", type=float, default=.3)
    parser.add_argument("--episodes", help="Comma-separated integer IDs or episode_000001 names")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=1000)
    parser.add_argument("--official-cache", type=Path,
                        help="Optional read-only comparison of first/middle/last high-score frames")
    parser.add_argument("--overwrite", action="store_true", help="Replace only differing experiment caches")
    args = parser.parse_args(argv)
    if not 0 <= args.confidence <= .8:
        parser.error("Confidence must be in [0,.8]")
    if args.end < args.start:
        parser.error("--end must be >= --start")
    names = sorted({_episode_name(v.strip()) for v in args.episodes.split(",") if v.strip()}) if args.episodes else [
        _episode_name(i) for i in range(args.start, args.end + 1)]
    output = args.output.resolve()
    official = PROJECT / "results/uav_vision/detection/frame_features_cache"
    if output == official.resolve() or official.resolve() in output.parents:
        parser.error("The experiment must not write into the production ROI cache")
    output.mkdir(parents=True, exist_ok=True)
    implementation_files = [Path(__file__), Path(__file__).with_name("shared_observations.py"),
                            Path(__file__).with_name("dinov3_detector.py"),
                            Path(__file__).with_name("dinov3_inference.py")]
    common = dict(schema=SCHEMA, confidence=args.confidence, weights_sha256=sha256(args.weights),
                  weights=str(args.weights.resolve()), source_sha256={p.name: sha256(p) for p in implementation_files},
                  input="RGB only", model_frozen=True, roi_dimension=1024)
    extractor = None
    started = time.monotonic()
    total_frames = new_frames = reused = 0
    for number, episode in enumerate(names, 1):
        paths = sorted((args.data_root / episode / "rgb").glob("frame_*.png"))
        if not paths:
            raise FileNotFoundError(f"No RGB frames in {args.data_root / episode / 'rgb'}")
        sources = [dict(name=p.name, sha256=sha256(p)) for p in paths]
        binding = dict(common, episode=episode, data_root=str(args.data_root.resolve()), rgb=sources)
        target = output / f"{episode}.npz"
        arrays = None
        if target.is_file() and target.with_suffix(".json").is_file():
            try:
                arrays, _ = load_episode(target, binding)
            except ValueError:
                if not args.overwrite:
                    raise
        if arrays is not None:
            reused += len(paths)
        else:
            if (target.exists() or target.with_suffix(".json").exists()) and not args.overwrite:
                raise ValueError(f"Incomplete/different experiment cache; use --overwrite: {target}")
            if extractor is None:
                extractor = FrozenROIExtractor(args.weights, args.device, args.confidence)
            frame_ids, offsets, all_boxes, all_scores, all_roi, comparisons = [], [0], [], [], [], []
            sample = {0, len(paths) // 2, len(paths) - 1}
            for index, path in enumerate(paths):
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                boxes, scores, roi = extractor(rgb)
                frame_ids.append(int(path.stem.removeprefix("frame_")))
                offsets.append(offsets[-1] + len(scores))
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_roi.append(roi)
                if args.official_cache is not None and index in sample:
                    comparisons.append(_compare_official(args.official_cache, episode, path.stem, boxes, scores))
            arrays = dict(frame_ids=np.asarray(frame_ids, np.int32), offsets=np.asarray(offsets, np.int64),
                          boxes=np.concatenate(all_boxes).astype(np.float32),
                          scores=np.concatenate(all_scores).astype(np.float32),
                          roi=np.concatenate(all_roi).astype(np.float32))
            _validate(arrays)
            temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
            try:
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, **arrays)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            _atomic_json(target.with_suffix(".json"), dict(schema=SCHEMA, binding=binding,
                binding_sha256=_digest(binding), sha256=sha256(target), frames=len(paths),
                candidates=len(arrays["scores"]), high_score_consistency=comparisons))
            new_frames += len(paths)
        total_frames += len(paths)
        elapsed = time.monotonic() - started
        print(json.dumps(dict(event="temporal_candidate_episode", episode=episode, completed=number,
            total=len(names), frames=total_frames, new_frames=new_frames, reused_frames=reused,
            elapsed_seconds=round(elapsed, 2), frames_per_second=round(total_frames / max(elapsed, 1e-6), 2))),
            flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
