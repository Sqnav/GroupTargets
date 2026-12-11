"""Causal GT windows from native GroupTargets captures, without model imports."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .geometry import camera_pose, pose_to_action, rotation_wxyz


def _inside(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Dataset path escapes data root: {path}")
    return path


def _episode_id(value):
    if isinstance(value, int) or str(value).isdigit():
        value = f"episode_{int(value):06d}"
    value = str(value)
    if not value or Path(value).name != value or value in (".", "..") or "\\" in value:
        raise ValueError(f"Invalid episode ID: {value!r}")
    return value


def _finite_vector(value, size):
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return vector if vector.shape == (size,) and np.isfinite(vector).all() else None


def _validate_frames(metadata):
    world = metadata.get("world_frame")
    if world is not None:
        declaration = str(world).lower()
        if "ned" not in declaration or any(unit in declaration for unit in ("centimet", "millimet", "feet")):
            raise ValueError("WAM requires world positions in NED metres")
    action_frame = metadata.get("action_frame")
    if action_frame is not None:
        declaration = str(action_frame).lower().replace("_", " ")
        if "source" not in declaration or "body" not in declaration:
            raise ValueError("WAM requires displacement in the source observer body frame")


def _body(row):
    value = row.get("observer") or {}
    position = _finite_vector(value.get("position_ned"), 3)
    quaternion = _finite_vector(value.get("orientation_wxyz"), 4)
    if position is None or quaternion is None:
        raise ValueError(f"Frame {row['frame_idx']} lacks a finite measured observer pose")
    return position, rotation_wxyz(quaternion)


def _camera(row, metadata):
    value = row.get("camera") or {}
    position = _finite_vector(value.get("camera_position_ned"), 3)
    quaternion = _finite_vector(value.get("camera_orientation_wxyz"), 4)
    if position is not None and quaternion is not None:
        return position, rotation_wxyz(quaternion)
    body_position, body_rotation = _body(row)
    mount = metadata.get("camera_orientation_body_wxyz")
    mount_rotation = None if mount is None else rotation_wxyz(mount)
    return camera_pose(body_position, body_rotation, metadata.get("camera_offset_body_m", [.46, 0., 0.]), mount_rotation)


def _actual_action(source, destination):
    action = pose_to_action(*_body(source), *_body(destination))
    recorded = source.get("realized_action")
    if recorded is not None:
        translation = _finite_vector(recorded.get("delta_body_m"), 3)
        yaw = recorded.get("delta_yaw_deg")
        if translation is None or not isinstance(yaw, (int, float)) or not np.isfinite(yaw):
            raise ValueError(f"Invalid realized_action at frame {source['frame_idx']}")
        yaw_error = (float(yaw)-action[3]+180.) % 360.-180.
        if not np.allclose(translation, action[:3], atol=.03, rtol=0.) or abs(yaw_error) > .1:
            raise ValueError(f"realized_action disagrees with measured poses at frame {source['frame_idx']}")
    return action


def _group(row):
    group = row.get("group", {})
    ids = [str(value) for value in group.get("ids", [])]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate member ID at frame {row['frame_idx']}")
    positions = group.get("positions_ned", [])
    boxes = group.get("bboxes_xywh", [])
    pixels = group.get("target_visible_pixels", row.get("target_visible_pixels", []))
    result = {}
    for index, identity in enumerate(ids):
        position = _finite_vector(positions[index], 3) if index < len(positions) else None
        box = _finite_vector(boxes[index], 4) if index < len(boxes) else None
        box_valid = box is not None and bool((box[2:] > 0.).all())
        visible = bool(pixels[index] > 0) if index < len(pixels) and pixels[index] is not None else box_valid
        result[identity] = dict(position=position, box=box if box_valid else None, visible=visible)
    return result


def _calibration(metadata):
    width, height = map(int, metadata.get("resolution", [1280, 720]))
    if min(width, height) <= 0:
        raise ValueError("Invalid source image resolution")
    fov = float(metadata.get("reported_camera_fov_deg", metadata.get("fov_deg", 90.)))
    if not 0. < fov < 180.:
        raise ValueError("Invalid camera FOV")
    focal = width/(2.*np.tan(np.deg2rad(fov)/2.))
    k = metadata.get("intrinsics", {})
    intrinsics = np.asarray([k.get("fx", focal), k.get("fy", focal),
                             k.get("cx", width/2.), k.get("cy", height/2.)], np.float32)
    if not np.isfinite(intrinsics).all() or np.any(intrinsics[:2] <= 0):
        raise ValueError("Invalid camera intrinsics")
    return (width, height), intrinsics


def _rgb_tensor(picture, image_size):
    """RGB ndarray HWC uint8/[0,1] or CHW tensor to normalized square RGB."""
    if isinstance(picture, torch.Tensor):
        result = picture.detach().float()
        if result.ndim != 3 or result.shape[0] != 3:
            raise ValueError("RGB tensor must have shape [3,H,W]")
        if picture.dtype == torch.uint8:
            result = result/255.
        result = torch.nn.functional.interpolate(result[None], size=(image_size, image_size), mode="bilinear", align_corners=False)[0]
    else:
        array = np.asarray(picture)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError("RGB array must have shape [H,W,3]")
        if array.dtype != np.uint8:
            if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
                raise ValueError("Floating RGB must be in [0,1]")
            array = np.rint(array*255.).astype(np.uint8)
        resized = Image.fromarray(array).resize((image_size, image_size), Image.Resampling.BILINEAR)
        result = torch.from_numpy(np.array(resized, dtype=np.float32).transpose(2, 0, 1).copy())/255.
    if not bool(torch.isfinite(result).all()) or bool(((result < 0) | (result > 1)).any()):
        raise ValueError("RGB must be finite and normalized to [0,1]")
    return result


def build_gt_inputs(history_frames, metadata, history_frames_count=10, horizon=8,
                    image_size=64, rgb_current=None, *, future_dt=None):
    """Build online inputs from observed rows only, without future labels/files.

    Rows may be native capture dictionaries or this module's compact cached rows.
    ``future_dt`` optionally supplies a known sampling plan (per-step seconds);
    absent a plan, the declared capture interval is used for every future step.
    """
    _validate_frames(metadata)
    total, horizon = int(history_frames_count), int(horizon)
    if total < 1 or horizon < 1 or image_size < 1 or not history_frames:
        raise ValueError("Positive window dimensions and nonempty history required")
    interval = float(metadata["frame_interval_s"])
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Invalid physical frame interval")
    rows = []
    last_seen = {}
    for raw in history_frames:
        frame_idx = raw.get("frame_idx")
        if isinstance(frame_idx, bool) or not isinstance(frame_idx, int) or frame_idx < 0:
            raise ValueError("History frame_idx must be a nonnegative integer")
        if rows and frame_idx <= rows[-1]["frame_idx"]:
            raise ValueError("History frames must be strictly chronological")
        row = dict(raw)
        row["time"] = frame_idx*interval
        if "members" not in raw:
            members = _group(raw)
            for member_id, member in members.items():
                member["velocity"] = None
                if member["position"] is not None:
                    if member_id in last_seen:
                        old_time, old_position = last_seen[member_id]
                        member["velocity"] = (member["position"]-old_position)/(row["time"]-old_time)
                    last_seen[member_id] = (row["time"], member["position"])
            row["members"] = members
        rows.append(row)
    start = max(0, len(rows)-total)
    history = rows[start:]
    member_ids = list(dict.fromkeys(member_id for row in history for member_id in row["members"]))
    if not member_ids:
        raise ValueError("No GT member IDs in observed history")
    count = len(member_ids)
    source_size, intrinsics = _calibration(metadata)
    width_height = np.asarray(source_size, np.float32)
    plan = np.full(horizon, interval, np.float32) if future_dt is None else np.asarray(future_dt, np.float32)
    if plan.shape != (horizon,) or not np.isfinite(plan).all() or np.any(plan <= 0):
        raise ValueError("future_dt must contain H positive per-step intervals")
    inputs = dict(position=np.zeros((total, count, 3), np.float32), velocity=np.zeros((total, count, 3), np.float32),
                  member_valid=np.zeros((total, count), bool), velocity_valid=np.zeros((total, count), bool),
                  boxes=np.zeros((total, count, 4), np.float32), box_valid=np.zeros((total, count), bool),
                  visibility=np.zeros((total, count), bool), history_valid=np.zeros(total, bool),
                  observer_position=np.zeros((total, 3), np.float32),
                  observer_rotation=np.tile(np.eye(3, dtype=np.float32), (total, 1, 1)),
                  camera_position=np.zeros((total, 3), np.float32),
                  camera_rotation=np.tile(np.eye(3, dtype=np.float32), (total, 1, 1)),
                  previous_action=np.zeros((total, 4), np.float32), previous_action_valid=np.zeros(total, bool),
                  history_time=np.zeros(total, np.float32), future_dt=plan.copy(),
                  intrinsics=intrinsics, image_size=width_height)
    offset = total-len(history)
    for h, row in enumerate(history, offset):
        inputs["history_valid"][h] = True
        inputs["history_time"][h] = row["time"]
        inputs["observer_position"][h], inputs["observer_rotation"][h] = _body(row)
        inputs["camera_position"][h], inputs["camera_rotation"][h] = _camera(row, metadata)
        source_index = start+h-offset
        if source_index > 0:
            inputs["previous_action"][h] = _actual_action(rows[source_index-1], row)
            inputs["previous_action_valid"][h] = True
        for j, member_id in enumerate(member_ids):
            member = row["members"].get(member_id)
            if member is None:
                continue
            if member["position"] is not None:
                inputs["position"][h, j] = member["position"]
                inputs["member_valid"][h, j] = True
            if member.get("velocity") is not None:
                inputs["velocity"][h, j] = member["velocity"]
                inputs["velocity_valid"][h, j] = True
            if member["box"] is not None:
                box = member["box"]
                inputs["boxes"][h, j] = np.r_[(box[:2]+box[2:]/2.)/width_height, box[2:]/width_height]
                inputs["box_valid"][h, j] = True
            inputs["visibility"][h, j] = member["visible"] and member["position"] is not None
    inputs = {key: torch.from_numpy(value) for key, value in inputs.items()}
    if rgb_current is not None:
        inputs["rgb_current"] = _rgb_tensor(rgb_current, int(image_size))
    return inputs, member_ids


class GTDataset(Dataset):
    """History/current GT in inputs; future GT is confined to labels.

    ``future_dt`` contains per-transition physical intervals. ``history_time``
    contains episode-relative physical seconds. Member slots are allocated from
    history/current IDs only, in first-observed order; future-only IDs are ignored.
    """

    def __init__(self, data_root, split_file, split="train", history_frames=10,
                 horizon=8, image_size=64, episodes=None,
                 max_windows_per_episode=None, load_rgb=True):
        self.data_root = Path(data_root).resolve()
        self.history_frames, self.horizon, self.image_size = int(history_frames), int(horizon), int(image_size)
        if min(self.history_frames, self.horizon, self.image_size) < 1:
            raise ValueError("history_frames, horizon and image_size must be positive")
        if max_windows_per_episode is not None and int(max_windows_per_episode) < 1:
            raise ValueError("max_windows_per_episode must be positive")
        self.load_rgb = bool(load_rgb)
        splits = json.loads(Path(split_file).read_text())
        groups = splits.get("splits", splits)
        if split not in groups:
            raise ValueError(f"Unknown split: {split}")
        memberships = {}
        normalized = {}
        for split_name, values in groups.items():
            if not isinstance(values, list):
                continue
            normalized[split_name] = [_episode_id(value) for value in values]
            if len(normalized[split_name]) != len(set(normalized[split_name])):
                raise ValueError(f"Duplicate episode in split {split_name}")
            for identity in normalized[split_name]:
                if identity in memberships:
                    raise ValueError(f"Episode {identity} overlaps splits {memberships[identity]} and {split_name}")
                memberships[identity] = split_name
        if split not in normalized:
            raise ValueError(f"Split {split} must contain a list of episode IDs")
        selected = normalized[split]
        if episodes is not None:
            requested = {_episode_id(value) for value in episodes}
            outside = requested-set(selected)
            if outside:
                raise ValueError(f"Requested episodes are outside {split}: {sorted(outside)}")
            selected = [value for value in selected if value in requested]
        self.episode_ids = selected
        self._episodes, self.windows = {}, []
        for identity in selected:
            directory = _inside(self.data_root / identity, self.data_root)
            metadata_path = _inside(directory / "metadata.json", self.data_root)
            frames_path = _inside(directory / "frames.jsonl", self.data_root)
            metadata = json.loads(metadata_path.read_text())
            _validate_frames(metadata)
            interval = float(metadata["frame_interval_s"])
            if not np.isfinite(interval) or interval <= 0:
                raise ValueError(f"Invalid physical frame interval in {identity}")
            (width, height), intrinsics = _calibration(metadata)
            rows = []
            with frames_path.open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    frame_idx = raw.get("frame_idx")
                    if isinstance(frame_idx, bool) or not isinstance(frame_idx, int) or frame_idx < 0:
                        raise ValueError(f"Invalid frame_idx in {identity}")
                    row = {key: raw.get(key) for key in ("frame_idx", "observer", "camera", "realized_action", "rgb_path")}
                    row["members"] = _group(raw)
                    row["time"] = frame_idx*interval
                    rows.append(row)
            rows.sort(key=lambda row: row["frame_idx"])
            if len({row["frame_idx"] for row in rows}) != len(rows):
                raise ValueError(f"Duplicate frame index in {identity}")
            last_seen = {}
            for row in rows:
                _body(row)
                _camera(row, metadata)
                for member_id, member in row["members"].items():
                    member["velocity"] = None
                    if member["position"] is not None:
                        if member_id in last_seen:
                            old_time, old_position = last_seen[member_id]
                            member["velocity"] = (member["position"]-old_position)/(row["time"]-old_time)
                        last_seen[member_id] = (row["time"], member["position"])
            keep_metadata = {key: metadata[key] for key in ("camera_offset_body_m", "camera_orientation_body_wxyz",
                "frame_interval_s", "resolution", "reported_camera_fov_deg", "fov_deg", "intrinsics", "world_frame", "action_frame") if key in metadata}
            self._episodes[identity] = dict(rows=rows, metadata=keep_metadata, directory=directory,
                                           image_size=(width, height), intrinsics=intrinsics)
            origins = list(range(max(0, len(rows)-self.horizon)))
            if max_windows_per_episode is not None and len(origins) > int(max_windows_per_episode):
                origins = np.linspace(0, len(origins)-1, int(max_windows_per_episode), dtype=int).tolist()
            self.windows.extend((identity, origin) for origin in origins)

    def __len__(self):
        return len(self.windows)

    def _rgb(self, episode, row):
        relative = row.get("rgb_path") or f"rgb/frame_{row['frame_idx']:05d}.png"
        if Path(relative).is_absolute():
            raise ValueError("RGB paths must be relative to their episode")
        path = _inside(episode["directory"] / relative, self.data_root)
        with Image.open(path) as picture:
            if picture.size != episode["image_size"]:
                raise ValueError(f"RGB dimensions differ from metadata: {path}")
            picture = picture.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            array = np.array(picture, dtype=np.float32)/255.
        return torch.from_numpy(array.transpose(2, 0, 1).copy())

    def __getitem__(self, index):
        identity, origin = self.windows[index]
        episode = self._episodes[identity]
        rows, total, horizon = episode["rows"], self.history_frames, self.horizon
        start = max(0, origin-total+1)
        history, future = rows[start:origin+1], rows[origin+1:origin+horizon+1]
        inputs, member_ids = build_gt_inputs(rows[:origin+1], episode["metadata"], total, horizon, self.image_size,
            future_dt=np.diff([rows[origin]["time"]]+[row["time"] for row in future]))
        count = len(member_ids)
        labels = dict(actions=np.zeros((horizon, 4), np.float32), action_valid=np.zeros(horizon, bool),
                      future_position=np.zeros((horizon, count, 3), np.float32), future_valid=np.zeros((horizon, count), bool))
        for step, row in enumerate(future):
            labels["actions"][step] = _actual_action(rows[origin+step], row)
            labels["action_valid"][step] = True
            for j, member_id in enumerate(member_ids):
                member = row["members"].get(member_id)
                if member is not None and member["position"] is not None:
                    labels["future_position"][step, j] = member["position"]
                    labels["future_valid"][step, j] = True
        labels = {key: torch.from_numpy(value) for key, value in labels.items()}
        if self.load_rgb:
            inputs["rgb_current"] = self._rgb(episode, rows[origin])
            labels["rgb_future"] = torch.stack([self._rgb(episode, row) for row in future])
        return dict(inputs=inputs, labels=labels,
                    metadata=dict(episode_id=identity, origin_frame_idx=rows[origin]["frame_idx"],
                                  member_ids=member_ids, history_frame_indices=[row["frame_idx"] for row in history],
                                  future_frame_indices=[row["frame_idx"] for row in future],
                                  action_frame="source observer body: forward/right/down, yaw degrees",
                                  world_frame="AirSim NED metres", dt_definition="per-step physical interval seconds"))


def collate_samples(samples):
    """Stack windows, zero-padding only the variable member dimension."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    maximum = max(len(sample["metadata"]["member_ids"]) for sample in samples)
    member_inputs = {"position", "velocity", "member_valid", "velocity_valid", "boxes", "box_valid", "visibility"}
    member_labels = {"future_position", "future_valid"}
    result = {"metadata": [sample["metadata"] for sample in samples]}
    for section, member_keys in (("inputs", member_inputs), ("labels", member_labels)):
        keys = set(samples[0][section])
        if any(set(sample[section]) != keys for sample in samples):
            raise ValueError("Batch samples have inconsistent tensor keys")
        result[section] = {}
        for key in samples[0][section]:
            values = []
            for sample in samples:
                value = sample[section][key]
                if key in member_keys and value.shape[1] < maximum:
                    padded = value.new_zeros((value.shape[0], maximum, *value.shape[2:]))
                    padded[:, :value.shape[1]] = value
                    value = padded
                values.append(value)
            result[section][key] = torch.stack(values)
    return result
