#!/usr/bin/env python3
"""Validate a City10 group-tracking dataset and write JSON reports only.

Reads completed episode folders only; never modifies images, frames, or metadata.
Commanded actions are checked for internal consistency, while realized actions
are independently checked against adjacent measured poses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from depth_io import read_depth
from plan_preview_paths import is_preview_only_output
from plan_validation import (motion_parameters,is_clear_approach,validate_clear_approach_geometry,
    is_unoccluded_approach,is_expert_follow,quaternion_distance_deg,capture_requires_depth)
from uav_assets import correction_from_metadata,motion_reference_positions

FRAME_SCHEMAS = ("city10_group_tracking_v5_frame_png", "city10_group_tracking_v6_distance_driven_frame_png",
                 "city10_group_clear_approach_v7_frame_png","city10_group_clear_approach_v8_frame_png",
                 "city10_group_expert_follow_v9_frame_png")
DISTANCE_SCHEMA = "city10_group_tracking_v6_distance_driven_frame_png"


def following_reference(metadata):
    if is_clear_approach(metadata) or is_expert_follow(metadata):return 'camera_to_group_center'
    key = "following_distance_reference" if metadata.get("schema_version") == DISTANCE_SCHEMA else "tracking_distance_reference"
    return metadata.get(key, "body_to_group_center")


def wrap_degrees(value):
    return (float(value) + 180.0) % 360.0 - 180.0


def rotation_matrix(quaternion_wxyz):
    w, x, y, z = np.asarray(quaternion_wxyz, dtype=float)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def world_to_body(delta, quaternion_wxyz):
    return rotation_matrix(quaternion_wxyz).T @ np.asarray(delta, dtype=float)


def relative_file(episode: Path, value: str) -> Path:
    path = (episode / value).resolve()
    if episode.resolve() not in path.parents:
        raise ValueError(f"Path escapes episode: {value}")
    return path


def read_frames(episode):
    with (episode / "frames.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finite_vector(value, shape):
    arr = np.asarray(value, dtype=float)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite shape {shape}, got {arr.shape}")
    return arr


def summary(values):
    vals = np.asarray(values, dtype=float)
    if not vals.size:
        return None
    return {"min": float(vals.min()), "median": float(np.median(vals)),
            "max": float(vals.max()), "mean": float(vals.mean())}



def validated_depth(path, metadata):
    """Read metric depth and distinguish encoded invalid/overflow pixels."""
    path = Path(path)
    depth = read_depth(path, metadata)
    if depth.ndim != 2:
        raise ValueError("Depth must be a 2D array")
    if depth.dtype != np.float32:
        raise ValueError(f"Decoded depth dtype {depth.dtype}, expected float32")
    valid = np.isfinite(depth) & (depth > 0)
    counts = {"invalid": 0, "saturated": 0, "total": int(depth.size)}
    if path.suffix.lower() == ".png":
        encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        counts["invalid"] = int((encoded == int(metadata.get("depth_invalid_value", 0))).sum())
        counts["saturated"] = int((encoded == int(metadata.get("depth_saturated_value", 65535))).sum())
        if not valid.any():
            raise ValueError("Depth PNG contains no valid in-range depth pixels")
        if int((~valid).sum()) != counts["invalid"] + counts["saturated"]:
            raise ValueError("Depth PNG has invalid decoded pixels outside declared sentinel codes")
    elif not valid.all():
        raise ValueError(f"{int((~valid).sum())} NPY depth pixels are nonfinite or nonpositive")
    return depth, counts


def direct_pose_frame_errors(frame, metadata, image_wh, target_count):
    """Check direct-pose visibility using measured render-camera geometry."""
    issues = []
    width, height = image_wh
    group = frame["group"]
    from uav_assets import validate_reference_frame
    try:validate_reference_frame(metadata,frame)
    except ValueError as exc:issues.append('Target reference mismatch: '+str(exc))
    if "member_asset_ids" in metadata:
        from uav_assets import ASSET_IDS
        assigned = metadata["member_asset_ids"]
        if len(assigned) != target_count or any(a not in ASSET_IDS for a in assigned):
            issues.append("Invalid per-member UAV asset IDs")
        if len(set(assigned)) != 1:
            issues.append("All group members must use the same UAV asset")
        if assigned and metadata.get("group_asset_id", assigned[0]) != assigned[0]:
            issues.append("Group asset ID differs from member IDs")
        if group.get("asset_ids") != assigned:
            issues.append("Frame UAV asset IDs differ from the episode assignment")
        if metadata.get("target_asset_names") != assigned:
            issues.append("Target asset names differ from per-member IDs")
        planned = metadata.get("planner_metadata", {}).get("member_asset_ids")
        if planned is not None and planned != assigned:
            issues.append("Captured UAV IDs differ from the frozen plan")
    from formation_spacing import validate_nearest_neighbours
    motion_targets=motion_reference_positions(metadata,frame)
    try:validate_nearest_neighbours(metadata,motion_targets,tolerance=.02)
    except ValueError as exc:issues.append(str(exc))
    if "map_boundary" in metadata:
        from map_boundary import validate_points_ned
        try:validate_points_ned([*motion_targets,frame["observer"]["position_ned"]],metadata["map_boundary"],tolerance=.02)
        except ValueError as exc:issues.append(str(exc))
    camera = frame["camera"]
    margin = float(metadata.get("fov_margin_px", 8))
    minimum_pixels = int(metadata.get("min_target_visible_pixels", 4))
    minimum_bbox = float(metadata.get("min_target_bbox_size_px", 0))
    if not np.isfinite(minimum_bbox) or minimum_bbox < 0:
        raise ValueError("min_target_bbox_size_px must be finite and nonnegative")
    tracking_start_frame = metadata["tracking_start_frame"]
    from plan_validation import is_fixed_speed_track
    if (isinstance(tracking_start_frame, bool) or not isinstance(tracking_start_frame, int)
            or tracking_start_frame < (0 if is_fixed_speed_track(metadata) else 1)):
        raise ValueError("tracking_start_frame is invalid for the trajectory mode")
    if not np.isfinite(margin) or margin < 8 or minimum_pixels < 4:
        raise ValueError("Direct-pose FOV margin must be >=8px and visibility threshold >=4px")
    required_phase = "track" if int(frame["frame_idx"]) >= tracking_start_frame else "approach"
    if frame["phase"] != required_phase or frame.get("planned_phase") != required_phase:
        issues.append("Actual/planned phase must follow tracking_start_frame; tracking cannot be relabelled")
    if "all_in_fov" not in group or not isinstance(group["all_in_fov"], bool):
        issues.append("group.all_in_fov must be an explicit boolean")
    if "all_visible" not in group or not isinstance(group["all_visible"], bool):
        issues.append("group.all_visible must be an explicit boolean")
    pixels = finite_vector(group["target_visible_pixels"], (target_count,))
    if frame.get("target_visible_pixels") is not None:
        if not np.array_equal(pixels, finite_vector(frame["target_visible_pixels"], (target_count,))):
            issues.append("Top-level and group per-target visible pixels disagree")
    resolved = pixels >= minimum_pixels
    if int(group["visible_count"]) != int(resolved.sum()):
        issues.append("visible_count disagrees with configured per-target pixel threshold")
    if group.get("all_visible") != bool(resolved.all()):
        issues.append("all_visible disagrees with per-target pixel counts")
    bboxes = group["bboxes_xywh"]
    if not isinstance(bboxes, list) or len(bboxes) != target_count:
        raise ValueError("group.bboxes_xywh must have one entry per target")
    projected = group["projected_uv"]
    if not isinstance(projected, list) or len(projected) != target_count:
        raise ValueError("group.projected_uv must have one entry per target")
    if "reported_camera_fov_deg" not in metadata:
        raise ValueError("Measured camera FOV is required as metadata.reported_camera_fov_deg")
    fov = float(metadata["reported_camera_fov_deg"])
    if not np.isfinite(fov) or not 0 < fov < 180:
        raise ValueError("reported_camera_fov_deg must be a finite horizontal FOV in (0,180)")
    focal = width / (2 * math.tan(math.radians(fov) / 2))
    camera_position = finite_vector(camera["camera_position_ned"], (3,))
    camera_quaternion = finite_vector(camera["camera_orientation_wxyz"], (4,))
    if abs(np.linalg.norm(camera_quaternion) - 1) > 2e-3:
        raise ValueError("Actual camera quaternion is not normalized")
    targets = finite_vector(group["positions_ned"], (target_count, 3))
    local = (targets - camera_position) @ rotation_matrix(camera_quaternion)
    is_tracking = frame["phase"] == "track" or is_clear_approach(metadata) or is_expert_follow(metadata)
    if is_tracking and (not group.get("all_in_fov") or not group.get("all_visible") or not resolved.all()):
        issues.append("Every tracking frame must resolve all group targets and declare all_in_fov/all_visible")
    for index, (xyz_camera, uv, box) in enumerate(zip(local, projected, bboxes)):
        if xyz_camera[0] <= 0:
            if uv is not None:
                issues.append(f"Target {index}: target behind camera must have null projected_uv")
            if is_tracking:
                issues.append(f"Target {index}: behind actual render camera while tracking")
        else:
            expected = np.array([width / 2 + focal * xyz_camera[1] / xyz_camera[0],
                                 height / 2 + focal * xyz_camera[2] / xyz_camera[0]])
            actual_uv = finite_vector(uv, (2,))
            if np.linalg.norm(actual_uv - expected) > 2:
                issues.append(f"Target {index}: projected_uv differs from actual render-camera projection by >2px")
            if is_tracking and not (margin <= expected[0] <= width - margin and
                                    margin <= expected[1] <= height - margin):
                issues.append(f"Target {index}: projected center violates tracking FOV margin")
        if box is None:
            if is_tracking:
                issues.append(f"Target {index}: missing tracking segmentation bbox")
            continue
        x, y, box_width, box_height = finite_vector(box, (4,))
        if box_width <= 0 or box_height <= 0:
            issues.append(f"Target {index}: invalid segmentation bbox")
        if is_tracking and (box_width < minimum_bbox or box_height < minimum_bbox):
            issues.append(f"Target {index}: tracking segmentation bbox is below {minimum_bbox:g}px minimum size")
        if is_tracking and not (x >= margin and y >= margin and
                                x + box_width <= width - margin and
                                y + box_height <= height - margin):
            issues.append(f"Target {index}: segmentation bbox violates {margin:g}px tracking image margin")
        if is_unoccluded_approach(metadata):
            policy=metadata['visibility_policy']
            if max(box_width,box_height)<policy['min_bbox_long_side_px'] or box_width*box_height<policy['min_bbox_area_px']:
                issues.append(f'Target {index}: actual segmentation bbox violates joint clarity limits')
    if is_unoccluded_approach(metadata):
        from group_visibility import evaluate_group_visibility,validate_visibility_contract
        validate_visibility_contract(metadata['target_reference'],metadata['visibility_geometry_contract'])
        actual=evaluate_group_visibility(camera_position,camera_quaternion/np.linalg.norm(camera_quaternion),
            targets,group['orientations_wxyz'],metadata['target_reference'],width=width,height=height,
            hfov_deg=fov,policy=metadata['visibility_policy'])
        if not actual['accepted']:
            issues.append('Actual complete mesh visibility failed: '+str(actual['failure']))
        saved=group.get('occlusion_validation',{})
        if (group.get('group_occlusion_free') is not True or saved.get('group_occlusion_free') is not True
                or saved.get('accepted') is not True or saved.get('version')!=actual.get('version')):
            issues.append('Missing or inconsistent per-frame unoccluded geometry evidence')
        for key in ('minimum_member_projection_gap_px','minimum_fov_margin_px',
                    'minimum_projected_bbox_short_side_px','minimum_projected_bbox_long_side_px'):
            if key not in saved or key not in actual or not np.isclose(float(saved[key]),float(actual[key]),atol=1e-5,rtol=1e-7):
                issues.append('Saved visibility geometry differs from independent projection: '+key)
    return issues



def azimuth_in_ned(value, coordinate_system=None):
    """Normalize declared planner XYZ azimuths; undeclared legacy angles are NED."""
    angle = float(value)
    if not math.isfinite(angle) or not -math.pi <= angle <= math.pi:
        raise ValueError("Azimuth must be finite and within [-pi,pi]")
    if coordinate_system in (None, "AirSim NED", "NED"):
        return angle
    if coordinate_system == "planner XYZ":
        # Planner [x,y,z] maps to AirSim NED [x,-y,-z].
        return -angle
    raise ValueError(f"Unsupported azimuth coordinate system: {coordinate_system!r}")


def randomized_pose_metadata_errors(metadata, frames, target_count):
    """Check sampled scenarios, independently of measured motion and images."""
    if is_expert_follow(metadata):
        return expert_follow_metadata_errors(metadata,frames,target_count)
    if is_clear_approach(metadata):
        return clear_approach_metadata_errors(metadata,frames,target_count)
    issues = []
    station=metadata.get('planner_metadata',{}).get('radar_station',{})
    if 'handover' in station:
        from station_ground import validate_handover,station_for_frame
        try:
            validate_handover(station,len(frames),check_sources=False)
            for index,frame in enumerate(frames):
                if frame.get('station_id')!=station_for_frame(station,index,len(frames))['station_id']:
                    issues.append(f'Frame {index}: sensing station differs from the frozen handover plan')
        except (ValueError,KeyError,TypeError) as exc:
            issues.append('Invalid captured sensing handover: '+str(exc))
    if not ("initial_distance_m" in metadata or "tracking_distance_m" in metadata):
        return issues
    distance_driven = metadata.get("schema_version") == DISTANCE_SCHEMA
    following_key = "following_camera_distance_m" if distance_driven else "tracking_distance_m"
    required = ["group_size", "initial_distance_m", following_key,
                "initial_observer_azimuth_rad", "group_structure", "motion_mode", "uniform_sampling"]
    if distance_driven:
        required += ["tracking_path_length_m", "tracking_transition_count", "navigation_path_length_m"]
    missing = [key for key in required if key not in metadata]
    if missing:
        return ["Randomized scenario metadata missing: " + ", ".join(missing)]
    if float(metadata.get("min_target_bbox_size_px", 0)) < 2:
        issues.append("Randomized tracking requires min_target_bbox_size_px >= 2")
    reference = following_reference(metadata)
    if reference not in ("body_to_group_center", "camera_to_group_center"):
        issues.append("tracking_distance_reference must be body_to_group_center or camera_to_group_center")
    if distance_driven and reference != "camera_to_group_center":
        issues.append("Distance-driven following distance must use camera_to_group_center")
    if reference == "camera_to_group_center":
        maximum = float(metadata.get("tracking_max_behind_angle_deg", 90.))
        if not np.isfinite(maximum) or not 0 < maximum <= 90:
            issues.append("tracking_max_behind_angle_deg must be finite in (0,90]")
    size = metadata["group_size"]
    if isinstance(size, bool) or not isinstance(size, int) or size != target_count or not 5 <= size <= 10:
        issues.append("Randomized group_size must equal measured member count and be an integer in [5,10]")
    structures = ["line", "v", "ring", "grid", "staggered_3d"]
    motions = ["straight", "turn", "mixed"]
    if metadata["group_structure"] not in structures:
        issues.append("Randomized group_structure is not a supported formation")
    if metadata["motion_mode"] not in motions:
        issues.append("Randomized motion_mode must be straight, turn, or mixed")
    initial = float(metadata["initial_distance_m"])
    following = float(metadata[following_key])
    movement = motion_parameters(metadata)
    initial_bounds = movement["initial_distance_bounds_m"]
    if not np.isfinite(initial) or not initial_bounds[0] <= initial <= initial_bounds[1]:
        issues.append(f"initial_distance_m must be within the frozen {initial_bounds} metres")
    if not np.isfinite(following) or following <= 0 or (not distance_driven and not 100 <= following <= 200):
        issues.append(f"{following_key} must be finite and " + ("positive" if distance_driven else "within [100,200] metres"))
    if distance_driven and abs(following-movement["following_camera_distance_m"]) > 1e-9:
        issues.append("following_camera_distance_m differs from the frozen per-episode selection")
    azimuth = float(metadata["initial_observer_azimuth_rad"])
    if not np.isfinite(azimuth) or not -math.pi <= azimuth <= math.pi:
        issues.append("initial_observer_azimuth_rad must be finite and within [-pi,pi]")
    azimuth_frame = metadata.get("initial_observer_azimuth_coordinate_system",
        metadata.get("planner_metadata", {}).get("initial_observer_azimuth_coordinate_system"))
    try:
        azimuth_ned = azimuth_in_ned(azimuth, azimuth_frame)
    except (TypeError, ValueError) as exc:
        issues.append(f"initial_observer_azimuth_rad: {exc}")
        azimuth_ned = float("nan")
    if distance_driven:
        transitions = metadata["tracking_transition_count"]
        length = float(metadata["tracking_path_length_m"])
        length_values = movement["tracking_path_length_values_m"]
        track_step = movement["tracking_step_m"]
        transition_values = [int(round(value/track_step)) for value in length_values]
        if type(transitions) is not int or transitions not in transition_values:
            issues.append("tracking_transition_count must follow the frozen length choices and tracking step")
        if (not np.isfinite(length) or not any(abs(length-value)<=1e-9 for value in length_values) or
                abs(length - float(transitions)*track_step) > 1e-9):
            issues.append("tracking_path_length_m must use a frozen length choice and equal tracking_step_m*tracking_transition_count")
        if "length_sampling" in metadata or "tracking_distance_m" in metadata:
            issues.append("Distance-driven schema must not retain independent length_sampling or old tracking_distance_m")
        if not isinstance(metadata.get("length_derivation"), dict):
            issues.append("Distance-driven schema requires length_derivation metadata")
        start = metadata.get("tracking_start_frame")
        if type(start) is int:
            expected_count = start + transitions + 1
            if len(frames) != expected_count or metadata.get("planned_frame_count") != expected_count:
                issues.append("Distance-driven frame count must equal navigation transitions + tracking_path_length_m/tracking_step_m + 1")
            if abs(float(metadata["navigation_path_length_m"])-start*movement["navigation_step_m"]) > 1e-9:
                issues.append("navigation_path_length_m must equal tracking_start_frame*navigation_step_m")
    declared = metadata["uniform_sampling"]
    if not isinstance(declared, dict):
        issues.append("uniform_sampling must record the distributions as a dictionary")
    else:
        frozen_sampling = metadata.get("planner_metadata", {}).get("uniform_sampling")
        if frozen_sampling is not None and frozen_sampling != declared:
            issues.append("uniform_sampling differs from the frozen planner sampling specification")
        fixed_counts = metadata.get("group_size_policy")=="fixed_per_formation"
        if fixed_counts:
            from formation_counts import validate_fixed_count
            try:validate_fixed_count(metadata,metadata["group_structure"],target_count)
            except ValueError as exc:issues.append(str(exc))
            expected_size={"distribution":"deterministic_given_formation","mapping":metadata.get("formation_member_counts")}
            if declared.get("group_size") != expected_size:
                issues.append("uniform_sampling.group_size must record the fixed formation-to-count mapping")
        expected_discrete = {
            "group_structure": ("categorical_uniform", structures),
            "motion_mode": ("categorical_uniform", motions)}
        if not fixed_counts:expected_discrete["group_size"]=("discrete_uniform",list(range(5,11)))
        for key, (distribution, values) in expected_discrete.items():
            specification = declared.get(key, {})
            actual_values = specification.get("values") if isinstance(specification, dict) else None
            if (not isinstance(specification, dict) or specification.get("distribution") != distribution or
                    not isinstance(actual_values, list) or len(actual_values) != len(values) or set(actual_values) != set(values)):
                issues.append(f"uniform_sampling.{key} must declare {distribution} over {values}")
        from formation_spacing import validate_metadata as validate_spacing_metadata,sampling_metadata as spacing_sampling_metadata,declared_legacy_bounds
        fixed_spacing = metadata.get("formation_spacing_policy") is not None
        expected_continuous = {"initial_distance_m": tuple(initial_bounds),
            "initial_observer_azimuth_rad": (-math.pi,math.pi)}
        if movement["version"] != "legacy_distance_driven_v1":
            camera_sampling = declared.get("following_camera_distance_m", {})
            effective = movement.get("following_camera_effective_bounds_m", movement["following_camera_distance_bounds_m"])
            if (not isinstance(camera_sampling, dict) or camera_sampling.get("scope") != "episode" or
                    camera_sampling.get("constant_within_episode") is not True):
                issues.append("Following camera distance must be sampled once per episode and fixed within it")
            else:
                try:
                    if (not np.allclose([float(camera_sampling["low"]),float(camera_sampling["high"])],effective,rtol=0,atol=1e-9)
                            or not effective[0]<=following<=effective[1]):
                        issues.append("Following camera sample differs from its frozen effective interval")
                    if "following_camera_effective_bounds_m" in movement:
                        if (camera_sampling.get("distribution") != "visibility_constrained_uniform" or
                                not np.allclose([float(camera_sampling["nominal_low"]),float(camera_sampling["nominal_high"])],
                                    movement["following_camera_distance_bounds_m"],rtol=0,atol=1e-9) or
                                camera_sampling.get("visibility_basis") != movement.get("following_visibility_basis")):
                            issues.append("Following camera sampling must retain its frozen visibility constraint and nominal interval")
                    elif camera_sampling.get("distribution") != "continuous_uniform":
                        issues.append("Following camera sampling differs from the frozen motion policy")
                except (KeyError,TypeError,ValueError):
                    issues.append("Invalid frozen following camera sampling interval")
        if fixed_spacing:
            try:validate_spacing_metadata(metadata)
            except ValueError as exc:issues.append(str(exc))
            if declared.get("formation_spacing_m")!=dict(distribution='constant',value=5.,meaning='nearest-neighbor centre distance'):
                issues.append("uniform_sampling.formation_spacing_m must declare constant nearest-neighbor centre distance 5m")
        else:
            try:expected_continuous["formation_spacing_m"]=declared_legacy_bounds(metadata)
            except ValueError as exc:issues.append(str(exc))
        if not distance_driven:
            expected_continuous["tracking_distance_m"] = (100.,200.)
        for key, bounds in expected_continuous.items():
            specification = declared.get(key, {})
            try:
                correct = (isinstance(specification, dict) and specification.get("distribution") == "continuous_uniform" and
                    abs(float(specification["low"])-bounds[0]) < 1e-9 and abs(float(specification["high"])-bounds[1]) < 1e-9)
            except (KeyError, TypeError, ValueError):
                correct = False
            if not correct:
                issues.append(f"uniform_sampling.{key} must declare continuous_uniform bounds {bounds}")
        if distance_driven:
            declared_length = False
            for key, values in (("tracking_path_length_m", movement["tracking_path_length_values_m"]),
                                ("tracking_transition_count", transition_values)):
                if key not in declared:
                    continue
                declared_length = True
                specification = declared[key]
                if (not isinstance(specification, dict) or specification.get("distribution") != "discrete_uniform" or
                        specification.get("values") != values):
                    issues.append(f"uniform_sampling.{key} must declare discrete_uniform over {values}")
            if not declared_length:
                issues.append("uniform_sampling must declare discrete-uniform tracking path length or transition count")
            if "tracking_distance_m" in declared:
                issues.append("Distance-driven uniform_sampling must not sample old tracking_distance_m")
    scenario = metadata.get("planner_metadata", {}).get("scenario_spec")
    if scenario is not None:
        if not isinstance(scenario, dict):
            issues.append("planner_metadata.scenario_spec must be a dictionary")
        else:
            fields = {"group_size":"member_count", "group_structure":"formation_type", "motion_mode":"motion_mode",
                "initial_distance_m":"initial_distance_m"}
            if distance_driven:
                fields.update(tracking_path_length_m="tracking_path_length_m", tracking_transition_count="tracking_transition_count")
                if "following_camera_distance_m" in scenario:
                    fields["following_camera_distance_m"] = "following_camera_distance_m"
                for key in ("navigation_step_m","tracking_step_m","target_step_m","frame_interval_s","following_body_distance_m"):
                    if key in scenario:
                        fields[key] = key
            else:
                fields["tracking_distance_m"] = "tracking_distance_m"
            for top_key, plan_key in fields.items():
                if plan_key not in scenario or scenario[plan_key] != metadata[top_key]:
                    issues.append(f"{top_key} differs from the planner scenario specification")
            try:
                planned_azimuth = azimuth_in_ned(scenario["observer_initial_azimuth_rad"],
                    scenario.get("observer_initial_azimuth_coordinate_system"))
                difference = math.atan2(math.sin(planned_azimuth-azimuth_ned),
                                        math.cos(planned_azimuth-azimuth_ned))
                same_azimuth = math.isfinite(difference) and abs(difference) <= 1e-9
            except (KeyError, TypeError, ValueError) as exc:
                issues.append(f"Planner observer_initial_azimuth_rad: {exc}")
                same_azimuth = False
            if not same_azimuth:
                issues.append("initial_observer_azimuth_rad differs from the planner scenario specification")
            spacing = float(scenario.get("formation_spacing_m", float("nan")))
            if metadata.get("formation_spacing_policy") is not None:
                from formation_spacing import POLICY,GEOMETRY_VERSION,SPACING_M
                if not np.isfinite(spacing) or abs(spacing-SPACING_M)>1e-9 or scenario.get("formation_spacing_policy")!=POLICY or scenario.get("formation_geometry_version")!=GEOMETRY_VERSION:
                    issues.append("Planner formation_spacing_m must use fixed nearest-neighbor 5m geometry")
            else:
                from formation_spacing import declared_legacy_bounds
                try:
                    low,high=declared_legacy_bounds(metadata)
                    if not np.isfinite(spacing) or not low<=spacing<=high:
                        issues.append(f"Planner formation_spacing_m must be in declared [{low:g},{high:g}] metres")
                except ValueError as exc:issues.append(str(exc))
    first = frames[0]
    position = finite_vector(first["observer"]["position_ned"], (3,))
    center = motion_reference_positions(metadata,first).mean(axis=0)
    if abs(np.linalg.norm(position-center)-initial) > .05:
        issues.append("Initial measured group-center range differs from initial_distance_m by >0.05m")
    offset = position-center
    measured_azimuth = math.degrees(math.atan2(offset[1],offset[0]))
    if not math.isfinite(azimuth_ned) or abs(wrap_degrees(measured_azimuth-math.degrees(azimuth_ned))) > .05:
        issues.append("Initial measured observer azimuth differs from its declared sample by >0.05deg")
    facing = math.degrees(math.atan2(-offset[1],-offset[0]))
    if abs(wrap_degrees(float(first["observer"]["yaw_deg"])-facing)) > .05:
        issues.append("Initial observer yaw must point toward the group center (tolerance 0.05deg)")
    start = metadata.get("tracking_start_frame")
    if isinstance(start,bool) or not isinstance(start,int) or not 1 <= start < len(frames):
        issues.append("tracking_start_frame must select a noninitial frame within the episode")
    return issues


def expert_follow_metadata_errors(metadata,frames,target_count):
    """Validate the new variable-step expert contract, never legacy fixed following."""
    issues=[]
    try:
        from plan_validation import validate_expert_follow_geometry
        from formation_counts import validate_fixed_count
        from formation_spacing import validate_nearest_neighbours
        motion_parameters(metadata);capture_requires_depth(metadata)
        if metadata.get('schema_version')!='city10_group_expert_follow_v9_frame_png':
            raise ValueError('Expert capture schema mismatch')
        planner=metadata.get('planner_metadata',{})
        for key in ('motion_policy','expert_follow_policy','expert_goal','expert_success','required_qualified_track_frames','training_phases',
                    'scene_family_id','visibility_policy','visibility_geometry_contract','target_reference'):
            if key not in metadata or metadata[key]!=planner.get(key):
                raise ValueError('Expert capture/plan mismatch: '+key)
        validate_fixed_count(metadata,metadata.get('group_structure'),target_count)
        group=np.asarray([r['group']['positions_ned'] for r in frames],float)
        observer=np.asarray([r['observer']['position_ned'] for r in frames],float)
        validate_nearest_neighbours(metadata,group,tolerance=.02)
        validate_expert_follow_geometry(group,observer,metadata,frames,position_tolerance=.02)
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        issues.append('Expert-follow metadata/geometry: '+str(exc))
    return issues


def render_quality_evidence_errors(metadata,frames,episode):
    """Check capture-time exact-mask metrics bound to unchanged RGB and policy.

    Segmentation is deliberately not retained. This checks the source-bound
    capture certificate; it does not claim to recompute masks from RGB alone.
    """
    from group_visibility import render_quality_policy,render_quality_policy_digest,RENDER_MEASUREMENT_VERSION
    issues=[]
    try:
        policy=render_quality_policy(metadata)
        planned=render_quality_policy(metadata.get('planner_metadata',{}))
        if policy!=planned:raise ValueError('Captured render policy differs from planned policy')
        if policy is None:return issues
        if not policy['enabled']:
            if metadata.get('render_quality_summary',{}).get('status')!='explicitly_disabled':
                raise ValueError('Disabled render policy cannot claim successful qualification')
            return issues
        summary=metadata.get('render_quality_summary',{})
        if (summary.get('status')!='passed' or summary.get('checked_frames')!=len(frames)
                or summary.get('metrics_calibrated') is not False):
            raise ValueError('Missing complete, explicitly uncalibrated render qualification')
        if not isinstance(metadata.get('capture_render_settings'),dict) or not metadata['capture_render_settings']:
            raise ValueError('Render qualification is missing actual camera settings')
        digest=render_quality_policy_digest(policy)
        for row in frames:
            evidence=row.get('render_quality',{})
            measurement=evidence.get('measurement_version')
            if measurement not in (None,RENDER_MEASUREMENT_VERSION):
                raise ValueError('Unknown render-quality measurement version')
            if (evidence.get('accepted') is not True or evidence.get('policy_sha256')!=digest
                    or len(evidence.get('targets',[]))!=metadata['group_size']
                    or evidence.get('failed_instance_ids')!=[] or evidence.get('calibrated') is not False
                    or evidence.get('calibration_status')!=policy['calibration_status']):
                raise ValueError('Incomplete render qualification at frame '+str(row['frame_idx']))
            identities=metadata['segmentation_ids']
            counts=row['group']['target_visible_pixels'];boxes=row['group']['bboxes_xywh']
            if not len(identities)==len(counts)==len(boxes)==metadata['group_size']:
                raise ValueError('Render qualification instance inventory mismatch')
            for target,identity,count,box in zip(evidence['targets'],identities,counts,boxes):
                if (target.get('accepted') is not True or target.get('failures')!=[]
                        or target.get('instance_id')!=identity or target.get('instance_pixels')!=count
                        or target.get('bbox_xywh')!=box):
                    raise ValueError('Render qualification does not match its instance labels')
                minimums={'instance_pixels':'minimum_instance_pixels','boundary_pixels':'minimum_boundary_pixels',
                    'background_pixels':'minimum_background_pixels','boundary_coverage':'minimum_boundary_coverage',
                    'boundary_contrast_fraction':'minimum_boundary_contrast_fraction'}
                maximums={'joint_underexposed_fraction':'maximum_joint_underexposed_fraction',
                    'joint_overexposed_fraction':'maximum_joint_overexposed_fraction'}
                if any(not np.isfinite(target[key]) or target[key]<policy[limit] for key,limit in minimums.items()):
                    raise ValueError('Accepted render metrics are below their frozen thresholds')
                if any(not np.isfinite(target[key]) or not 0<=target[key]<=policy[limit] for key,limit in maximums.items()):
                    raise ValueError('Accepted render exposure metrics violate their frozen thresholds')
                if measurement==RENDER_MEASUREMENT_VERSION:
                    outer=target['outer_boundary_pixels'];supported=target['outer_boundary_supported_pixels']
                    all_supported=target['boundary_supported_pixels'];total=target['boundary_pixels']
                    if (any(type(v) is not int for v in (outer,supported,all_supported,total))
                            or not policy['minimum_boundary_pixels']<=supported<=outer<=total
                            or not supported<=all_supported<=total
                            or not np.isclose(target['boundary_coverage'],supported/outer,rtol=0,atol=1e-12)
                            or not np.isclose(target['all_boundary_coverage'],all_supported/total,rtol=0,atol=1e-12)):
                        raise ValueError('External silhouette support certificate is inconsistent')
            if evidence.get('rgb_sha256')!=hashlib.sha256(relative_file(episode,row['rgb_path']).read_bytes()).hexdigest():
                raise ValueError('RGB changed after render qualification at frame '+str(row['frame_idx']))
    except (ValueError,KeyError,TypeError,OSError) as exc:
        issues.append('Render qualification: '+str(exc))
    return issues


def clear_approach_metadata_errors(metadata,frames,target_count):
    """No constant-following or fixed-template assumptions for the new policy."""
    issues=[]
    from formation_counts import validate_fixed_count
    from formation_spacing import validate_metadata,validate_nearest_neighbours
    try:
        motion_parameters(metadata)
        capture_requires_depth(metadata)
        validate_fixed_count(metadata,metadata.get('group_structure'),target_count)
        validate_metadata(metadata)
        if metadata.get('clear_visibility_required_all_frames') is not True:
            raise ValueError('Clear-approach captures must declare all-frame clarity validation')
        expected_schema=('city10_group_clear_approach_v8_frame_png' if is_unoccluded_approach(metadata)
                         else 'city10_group_clear_approach_v7_frame_png')
        if metadata.get('schema_version')!=expected_schema:
            raise ValueError('Clear-approach capture schema mismatch')
        planner=metadata.get('planner_metadata',{})
        for key in ('motion_policy','group_structure','formation_spacing_m','formation_spacing_policy',
                    'formation_geometry_version','initial_distance_m','camera_termination_distance_m',
                    'observer_initial_height_agl_m','tracking_start_frame','training_phases',
                    'min_target_bbox_size_px','min_target_visible_pixels'):
            if key not in metadata or metadata.get(key)!=planner.get(key):
                raise ValueError('Clear-approach capture/plan mismatch: '+key)
        if is_unoccluded_approach(metadata):
            for key in ('scene_family_id','dataset_split_policy','training_sampling_policy','visibility_policy',
                        'visibility_geometry_contract','clarity_calibration','formation_axis_scales'):
                if key not in metadata or metadata[key]!=planner.get(key):
                    raise ValueError('Unoccluded capture/plan mismatch: '+key)
        group=np.asarray([f['group']['positions_ned'] for f in frames],float)
        observer=np.asarray([f['observer']['position_ned'] for f in frames],float)
        validate_nearest_neighbours(metadata,group,tolerance=.02)
        validate_clear_approach_geometry(group,observer,metadata,frames,position_tolerance=.02)
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        issues.append('Clear-approach metadata/geometry: '+str(exc))
    return issues


def direct_pose_action_errors(action, following, pos, quat, yaw, measured_xyz, measured_yaw, metadata, phase):
    """Verify a pose command, its fixed displacement and measured next state."""
    issues = []
    commanded_xyz = finite_vector(action["delta_body_m"], (3,))
    target = finite_vector(action["target_position_ned"], (3,))
    target_yaw = float(action["target_yaw_deg"])
    commanded_yaw = float(action["delta_yaw_deg"])
    declared_step = float(action["translation_step_m"])
    if not np.isfinite([target_yaw, commanded_yaw, declared_step]).all():
        raise ValueError("Direct-pose command contains a nonfinite yaw or displacement")
    frame_mode = metadata.get("schema_version") in FRAME_SCHEMAS
    if not frame_mode and "actual_dt_s" not in action:
        issues.append("Legacy direct-pose action requires actual_dt_s")
    movement = motion_parameters(metadata)
    for key in ("navigation_step_m", "tracking_step_m", "target_step_m"):
        expected = movement[key]
        value = float(metadata[key])
        if not np.isfinite(value) or abs(value - expected) > 1e-9:
            issues.append(f"Direct-pose {key} must be {expected:g} metres")
    expert=is_expert_follow(metadata)
    fixed=expert and movement.get('observer_step_policy')=='fixed_speed_norm'
    if expert and not fixed and metadata.get('allow_stationary_actions') is not True:
        issues.append('Expert variable-step actions must explicitly allow stationary candidates')
    if (not expert or fixed) and metadata.get("allow_stationary_actions") is not False:
        issues.append("Direct-pose stationary actions are forbidden; allow_stationary_actions must be false")
    if action.get("stage") != phase:
        issues.append("Action stage must match the source frame phase")
    commanded_norm = float(np.linalg.norm(commanded_xyz))
    measured_norm = float(np.linalg.norm(measured_xyz))
    required = commanded_norm if expert and not fixed else movement["navigation_step_m"] if phase == "approach" else movement["tracking_step_m"]
    if expert:
        if commanded_norm>movement['expert_follow_policy']['observer_max_speed_m_s']*movement['frame_interval_s']+.02:
            issues.append('Expert action exceeds the observer speed limit')
        if not fixed and abs(declared_step-commanded_norm)>1e-6:
            issues.append('Expert translation_step_m must be the commanded displacement norm')
    if abs(commanded_norm - required) > .02:
        issues.append(f"Commanded displacement {commanded_norm:.6g}m violates {phase} {required:g}m step")
    if abs(measured_norm - required) > .02:
        issues.append(f"Measured displacement {measured_norm:.6g}m violates {phase} {required:g}m step")
    if frame_mode:
        # This field is the nominal phase step. The actual command starts at
        # the measured (float-precision) pose and targets the next planned pose;
        # its norm is checked independently above, with the motion tolerance.
        if abs(declared_step - required) > (1e-6 if expert else 1e-9):
            issues.append(f"translation_step_m must declare the {phase} {required:g}m step")
    elif declared_step < 0 or abs(declared_step - commanded_norm) > 1e-4:
        issues.append("translation_step_m disagrees with the command displacement")
    target_delta = world_to_body(target - pos, quat)
    position_error = float(np.linalg.norm(commanded_xyz - target_delta))
    yaw_error = abs(wrap_degrees(commanded_yaw - wrap_degrees(target_yaw - yaw)))
    if position_error > 1e-4 or yaw_error > 1e-3:
        issues.append("Command delta disagrees with target_position_ned / target_yaw_deg")
    if np.linalg.norm(commanded_xyz - measured_xyz) > .02:
        issues.append("Measured body displacement differs from the direct-pose command by >0.02m")
    measured_target = finite_vector(following["observer"]["position_ned"], (3,))
    if np.linalg.norm(measured_target - target) > .02:
        issues.append("Next observer position differs from direct-pose target by >0.02m")
    if abs(wrap_degrees(measured_yaw - commanded_yaw)) > .02:
        issues.append("Measured yaw increment differs from direct-pose command by >0.02deg")
    if abs(wrap_degrees(float(following["observer"]["yaw_deg"]) - target_yaw)) > .02:
        issues.append("Next observer yaw differs from direct-pose target by >0.02deg")
    if is_unoccluded_approach(metadata):
        from scipy.spatial.transform import Rotation
        target_q=finite_vector(action['target_orientation_wxyz'],(4,))
        next_q=finite_vector(following['observer']['orientation_wxyz'],(4,))
        if quaternion_distance_deg(target_q,next_q)>.05:
            issues.append('Measured next full attitude differs from commanded target')
        expected_relative=Rotation.from_matrix(rotation_matrix(quat).T@rotation_matrix(target_q)).as_quat()[[3,0,1,2]]
        if quaternion_distance_deg(action['delta_orientation_body_wxyz'],expected_relative)>1e-3:
            issues.append('Commanded body-frame orientation delta differs from its full target attitude')
    return issues, position_error, yaw_error


def validate_episode(episode, args, preview_dir=None):
    """Validate saved observations; preview_dir is accepted but unused."""
    result: dict[str, Any] = {"episode": episode.name, "path": str(episode),
                              "errors": [], "warnings": []}
    errors, warnings = result["errors"], result["warnings"]
    def error(msg):
        if len(errors) < 50:
            errors.append(msg)
    if is_preview_only_output(episode):
        error("Only the planned trajectory preview exists; image capture has not started")
        result["passed"] = False
        return result, []
    try:
        frames = read_frames(episode)
        metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    except Exception as exc:
        error(f"Cannot read episode: {exc}")
        result["passed"] = False
        return result, []
    correction=None
    correction_plan=None
    try:
        correction=correction_from_metadata(metadata)
        if correction is not None:
            from plan_validation import validate_plan
            correction_plan=json.loads(Path(metadata['plan_file']).read_text())
            validate_plan(correction_plan)
            source_bytes=Path(correction['source_plan_path']).read_bytes()
            if hashlib.sha256(source_bytes).hexdigest()!=correction['source_plan_sha256']:
                raise ValueError('Archived source plan SHA256 differs from the correction contract')
            source_plan=json.loads(source_bytes)
            source_plan_path=Path(correction['source_plan_path'])
            if source_plan_path.parent.name!='plans' or source_plan_path.name!=episode.name+'.json':
                raise ValueError('Correction source plan must use the authenticated plans/episode layout')
            source_episode=source_plan_path.parent.parent/'data'/episode.name
            source_metadata_bytes=(source_episode/'metadata.json').read_bytes()
            source_frame_bytes=(source_episode/'frames.jsonl').read_bytes()
            if hashlib.sha256(source_metadata_bytes).hexdigest()!=correction['source_metadata_sha256']:
                raise ValueError('Archived source capture metadata SHA256 differs from correction contract')
            if hashlib.sha256(source_frame_bytes).hexdigest()!=correction['source_frames_sha256']:
                raise ValueError('Archived source capture frame SHA256 differs from correction contract')
            source_metadata=json.loads(source_metadata_bytes)
            source_rows=[json.loads(line) for line in source_frame_bytes.splitlines() if line.strip()]
            if source_metadata.get('planner_metadata')!=source_plan['metadata'] or len(source_rows)!=len(frames):
                raise ValueError('Authenticated original capture and plan do not belong together')
            from uav_assets import reference_from_metadata
            if reference_from_metadata(source_plan['metadata']) is not None:
                raise ValueError('Image-preserving correction must authenticate a legacy actor-origin source plan')
            if motion_parameters(source_plan['metadata'])!=motion_parameters(correction_plan['metadata']):
                raise ValueError('Correction changed the original frozen movement policy')
            scenario=dict(correction_plan['metadata'].get('scenario_spec',{}))
            scenario.pop('target_reference',None)
            if scenario!=source_plan['metadata'].get('scenario_spec',{}):
                raise ValueError('Correction changed the original frozen scenario specification')
            if correction_plan['metadata']!=metadata.get('planner_metadata'):
                raise ValueError('Corrected capture planner metadata differs from its derived plan')
            if (correction_plan['metadata'].get('reference_center_correction')!=correction or
                    correction_plan['metadata'].get('target_reference')!=metadata.get('target_reference') or
                    len(correction_plan['frames'])!=len(frames) or len(source_plan['frames'])!=len(frames)):
                raise ValueError('Corrected capture and plan references, sources or frame counts differ')
            immutable_rows=('frame_idx','sim_timestamp_ns','phase','planned_phase','observer','camera',
                'action','collision','rgb_path','depth_path','target_visible_pixels','observer_reference_ned')
            immutable_groups=('ids','asset_ids','actor_names','bboxes_xywh','target_visible_pixels','visible_count','all_visible')
            preserved_images=0
            for index,(frame,planned,source_frame,source_row) in enumerate(zip(frames,correction_plan['frames'],source_plan['frames'],source_rows)):
                origins=motion_reference_positions(metadata,frame)
                desired=motion_reference_positions(correction_plan['metadata'],planned,source='plans')
                if not np.array_equal(origins,np.asarray(source_row['group']['positions_ned'],float)):
                    raise ValueError(f'Frame {index}: correction changed authenticated measured actor origins')
                if any(frame.get(key)!=source_row.get(key) for key in immutable_rows):
                    raise ValueError(f'Frame {index}: correction changed an immutable observation or command')
                if any(frame['group'].get(key)!=source_row['group'].get(key) for key in immutable_groups):
                    raise ValueError(f'Frame {index}: correction changed an immutable instance annotation')
                if not np.array_equal(desired,np.asarray(source_frame['group_positions_ned'],float)):
                    raise ValueError(f'Frame {index}: preserved planned origins differ from authenticated source')
                if any(planned.get(key)!=source_frame.get(key) for key in
                        ('frame_idx','phase','observer_reference_ned','observer_yaw_rad','target_yaw_rad')):
                    raise ValueError(f'Frame {index}: correction changed original observer pose or target command')
                if origins.shape!=desired.shape or np.any(np.linalg.norm(origins-desired,axis=1)>.02):
                    raise ValueError(f'Frame {index}: preserved actor origins differ from original plan by >0.02m')
                commanded=float(frame['group']['orientation_command_yaw_rad'])
                expected=float(planned.get('target_yaw_rad',planned['observer_yaw_rad']))
                if abs(wrap_degrees(math.degrees(commanded-expected)))>1e-7:
                    raise ValueError(f'Frame {index}: inferred target orientation differs from frozen plan command')
                for key in ('rgb_path','depth_path'):
                    original=relative_file(source_episode,source_row[key])
                    retained=relative_file(episode,frame[key])
                    before,after=original.stat(),retained.stat()
                    same_inode=(before.st_dev,before.st_ino,before.st_size)==(after.st_dev,after.st_ino,after.st_size)
                    if not same_inode and hashlib.sha256(original.read_bytes()).digest()!=hashlib.sha256(retained.read_bytes()).digest():
                        raise ValueError(f'Frame {index}: correction changed preserved {key} bytes')
                    preserved_images+=1
            result['reference_center_correction']=correction
            result['correction_source_sha256_verified']=['plan','metadata','frames']
            result['preserved_image_files_verified']=preserved_images
            result['motion_constraints_reference']='legacy_actor_origin'
            result['map_envelope_reference']='legacy_actor_origin'
            result['geometric_center_following_distance_is_frozen_constant']=False
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        error('Reference-center correction: '+str(exc))
        result['passed']=False
        return result,frames
    direct_pose = metadata.get("capture_mode") == "direct_pose_fixed_step" or metadata.get("schema") == "city10_group_tracking_v3_pose_png"
    frame_mode = metadata.get("schema_version") in FRAME_SCHEMAS
    distance_driven = metadata.get("schema_version") == DISTANCE_SCHEMA
    try:
        requires_depth=capture_requires_depth(metadata)
        if not requires_depth and any((episode/name).exists() for name in ('depth','depth_preview')):
            raise ValueError('RGB-only capture must not contain depth/depth-preview directories')
    except ValueError as exc:
        error('Capture modalities: '+str(exc));result['passed']=False
        return result,frames
    result['depth_required']=requires_depth
    result['capture_modalities']=metadata.get('capture_modalities',['rgb','depth','segmentation'])
    result["capture_mode"] = metadata.get("capture_mode", "legacy_velocity")
    result["motion_unit"] = "metres_per_frame"
    movement = None
    if direct_pose:
        try:
            movement = motion_parameters(metadata)
            result["frozen_motion_parameters"] = movement
        except (ValueError, KeyError, TypeError) as exc:
            error("Frozen motion parameters: "+str(exc))
            result["passed"] = False
            return result, frames
    if frame_mode:
        if metadata.get("motion_unit") != "metres_per_frame":
            error("Frame schema requires motion_unit=metres_per_frame")
        for obsolete in ("nominal_dt_s", "nominal_duration_s", "tracking_start_s"):
            if obsolete in metadata:
                error(f"Frame schema must not define {obsolete}")
        planned = metadata.get("planned_frame_count")
        if isinstance(planned, bool) or not isinstance(planned, int) or planned != len(frames):
            error("Completed frame schema must contain exactly planned_frame_count observations")
        result["planned_frame_count"] = planned
        if metadata.get("frame_indexed") is not True:
            error("Frame schema requires frame_indexed=true")
        if metadata.get("planned_transition_count") != len(frames)-1 or metadata.get("transition_count") != len(frames)-1:
            error("Frame schema transition counts must equal observation count minus one")
    track_started = False
    result["frame_count"] = len(frames)
    result["collection_status"] = metadata.get("status")
    if metadata.get("status") != "complete":
        error(f"Collection metadata status is {metadata.get('status')!r}: {metadata.get('failure')}")
    if metadata.get("frame_count") != len(frames):
        error("Metadata frame_count does not equal frames.jsonl line count")
    for issue in render_quality_evidence_errors(metadata,frames,episode):error(issue)
    if metadata.get('render_quality_policy') is not None:
        result['render_quality_validation']='capture-time exact-mask metrics, policy and RGB hashes verified; segmentation not retained'
        result['render_quality_calibrated']=False
    if len(frames) < 2:
        error("At least two frames are required")
        result["passed"] = False
        return result, frames
    try:
        from plan_validation import validate_observer_detectability_geometry,validate_station_sampling_geometry
        geometry=validate_observer_detectability_geometry(
            [frame['group']['positions_ned'] for frame in frames],
            [frame['observer']['position_ned'] for frame in frames],metadata)
        if geometry is not None:result['observer_detectability_geometry']=geometry
        sampling=validate_station_sampling_geometry(metadata,frames)
        if sampling is not None:result['station_sampling_geometry']=sampling
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        error('Actual observer detectability geometry: '+str(exc))
    ids = frames[0].get("group", {}).get("ids", [])
    n = len(ids)
    result["target_ids"] = ids
    result["target_count"] = n
    if not n or len(set(ids)) != n:
        error("Initial group IDs are empty or not unique")
    randomized_pose = direct_pose and ("initial_distance_m" in metadata or "tracking_distance_m" in metadata)
    if randomized_pose:
        try:
            for issue in randomized_pose_metadata_errors(metadata, frames, n):
                error(issue)
        except (KeyError, TypeError, ValueError) as exc:
            error(f"Randomized scenario metadata: {exc}")
        result["randomized_scenario"] = {key: metadata.get(key) for key in
            ("group_size", "group_structure", "motion_mode", "initial_distance_m",
             "tracking_distance_m", "following_camera_distance_m", "tracking_path_length_m", "tracking_transition_count",
             "initial_observer_azimuth_rad", "tracking_start_frame", "following_distance_reference") if key in metadata}
    times, observer_xyz, target_xyz, distances = [], [], [], []
    motion_target_xyz=[]
    track_distances, visible_counts, finite_fracs = [], [], []
    track_camera_distances = []
    track_motion_distances,track_motion_camera_distances=[],[]
    depth_invalid_counts, depth_saturated_counts, depth_total_pixels = [], [], 0
    target_pixels, depth_samples, actual_dt, command_dt_error = [], [], [], []
    realized_xyz_errors, realized_yaw_errors = [], []
    target_step_lengths = []
    command_xyz_errors, command_yaw_errors = [], []
    camera_position_errors, render_skews = [], []
    rgb_hashes = []
    previous_image_stamps = None
    camera_offset = np.asarray(metadata.get("camera_offset_body_m", [.46, 0, 0]), dtype=float)
    image_sizes = set()
    collisions = 0
    for i, frame in enumerate(frames):
        try:
            if type(frame["frame_idx"]) is not int or frame["frame_idx"] != i:
                error(f"Frame {i}: frame_idx is {frame['frame_idx']}")
            if frame_mode:
                if "t_sim_s" in frame or "frame_time_s" in frame:
                    error(f"Frame {i}: frame schema must not include elapsed or nominal time fields")
                t = float(i)
                stamp = int(frame["sim_timestamp_ns"])
                if stamp <= 0 or (i and stamp <= int(frames[i-1]["sim_timestamp_ns"])):
                    error(f"Frame {i}: raw simulator timestamps must increase strictly")
            else:
                t = float(frame["t_sim_s"])
                if not np.isfinite(t):
                    raise ValueError("Invalid legacy simulation timestamp")
            times.append(t)
            pos = finite_vector(frame["observer"]["position_ned"], (3,))
            quat = finite_vector(frame["observer"]["orientation_wxyz"], (4,))
            yaw = float(frame["observer"]["yaw_deg"])
            if not np.isfinite(yaw) or abs(np.linalg.norm(quat) - 1) > 2e-3:
                error(f"Frame {i}: nonfinite yaw or quaternion is not normalized")
            if i == 0 and "observer_initial_height_agl_m" in metadata:
                from plan_validation import validate_observer_constraints
                validate_observer_constraints([pos], [math.radians(yaw)], metadata, position_tolerance=.02)
            camera = frame["camera"]
            stamp_keys=('rgb_timestamp_ns','depth_timestamp_ns') if requires_depth else ('rgb_timestamp_ns','segmentation_timestamp_ns')
            image_stamps = [int(camera[k]) for k in stamp_keys]
            if not requires_depth:
                if any(key in frame for key in ('depth_path','depth_preview_path')) or 'depth_timestamp_ns' in camera:
                    error(f'Frame {i}: RGB-only record must not contain depth artifacts or timestamps')
                if (len(set(image_stamps))!=1 or camera.get('render_timestamp_skew_ns')!=0):
                    error(f'Frame {i}: RGB and segmentation are not synchronized at the paused pose')
            if any(stamp <= 0 for stamp in image_stamps):
                error(f"Frame {i}: image timestamps must be positive")
            if previous_image_stamps is not None and any(current <= prev for current, prev in zip(image_stamps, previous_image_stamps)):
                error(f"Frame {i}: requested image modality timestamps are not strictly increasing")
            previous_image_stamps = image_stamps
            expected_camera = pos + rotation_matrix(quat) @ camera_offset
            cam_error = float(np.linalg.norm(finite_vector(camera["camera_position_ned"], (3,)) - expected_camera))
            camera_position_errors.append(cam_error)
            if cam_error > .2:
                error(f"Frame {i}: camera position differs from observer plus camera offset by {cam_error:.3f}m")
            render_skews.append(int(camera.get("render_timestamp_skew_ns", abs(image_stamps[0]-image_stamps[1]))))
            group = frame["group"]
            if group["ids"] != ids:
                error(f"Frame {i}: target identities or order changed")
            if "actor_names" in group and (len(group["actor_names"]) != n or
                    len(set(group["actor_names"])) != n):
                error(f"Frame {i}: actor_names must contain one unique actor per target")
            targets = finite_vector(group["positions_ned"], (n, 3))
            motion_targets=finite_vector(motion_reference_positions(metadata,frame),(n,3))
            motion_center=motion_targets.mean(axis=0)
            center = finite_vector(group["center_ned"], (3,))
            if np.linalg.norm(center - targets.mean(axis=0)) > 1e-3:
                error(f"Frame {i}: group center does not equal mean member position")
            observer_xyz.append(pos)
            target_xyz.append(targets)
            motion_target_xyz.append(motion_targets)
            if randomized_pose and following_reference(metadata) == "camera_to_group_center":
                motion = finite_vector(group["motion_direction_ned"], (3,))
                motion_norm = float(np.linalg.norm(motion))
                if abs(motion_norm-1.) > 1e-3:
                    error(f"Frame {i}: group.motion_direction_ned must be a unit vector")
                if i+1 < len(frames):
                    neighbor_center = finite_vector(frames[i+1]["group"]["center_ned"], (3,))
                    center_step = neighbor_center-center
                else:
                    neighbor_center = finite_vector(frames[i-1]["group"]["center_ned"], (3,))
                    center_step = center-neighbor_center
                center_step_norm = float(np.linalg.norm(center_step))
                if center_step_norm <= 1e-9 or motion_norm <= 1e-9:
                    error(f"Frame {i}: group motion direction requires nonzero actual group-center displacement")
                else:
                    cosine = float(np.dot(motion,center_step)/(motion_norm*center_step_norm))
                    motion_error = math.degrees(math.acos(float(np.clip(cosine,-1.,1.))))
                    if motion_error > .05:
                        error(f"Frame {i}: group.motion_direction_ned disagrees with actual adjacent group-center displacement by >0.05deg")
            distance = float(np.linalg.norm(center-pos))
            motion_distance=float(np.linalg.norm(motion_center-pos))
            distances.append(distance)
            if direct_pose and track_started and frame["phase"] != "track":
                error(f"Frame {i}: tracking phase regressed to approach")
            if frame["phase"] == "track":
                track_started = True
                track_distances.append(distance)
                camera_position = finite_vector(camera["camera_position_ned"], (3,))
                camera_distance = float(np.linalg.norm(center-camera_position))
                motion_camera_distance=float(np.linalg.norm(motion_center-camera_position))
                track_camera_distances.append(camera_distance)
                track_motion_distances.append(motion_distance)
                track_motion_camera_distances.append(motion_camera_distance)
                if randomized_pose and not is_expert_follow(metadata):
                    use_camera = following_reference(metadata) == "camera_to_group_center"
                    reference_range = motion_camera_distance if use_camera else motion_distance
                    following_key = "following_camera_distance_m" if distance_driven else "tracking_distance_m"
                    if abs(reference_range - float(metadata[following_key])) > .05:
                        error(f"Frame {i}: measured tracking range differs from {following_key} by >0.05m")
                    if distance_driven and abs(motion_distance-movement["following_body_distance_m"]) > .05:
                        error(f"Frame {i}: measured body tracking range differs from the frozen camera distance plus offset by >0.05m")
                    if use_camera:
                        annotated_range = float(group["camera_group_distance_m"])
                        if not np.isfinite(annotated_range) or abs(annotated_range-camera_distance) > .01:
                            error(f"Frame {i}: camera_group_distance_m differs from measured camera range by >0.01m")
                        direction = finite_vector(group["motion_direction_ned"], (3,))
                        if camera_distance <= 1e-9:
                            error(f"Frame {i}: camera cannot coincide with group center")
                        else:
                            alignment = float(np.dot(center-camera_position, direction) / camera_distance)
                            angle = math.degrees(math.acos(float(np.clip(alignment, -1., 1.))))
                            declared_angle = float(group["behind_angle_deg"])
                            if not np.isfinite(declared_angle) or abs(declared_angle-angle) > .05:
                                error(f"Frame {i}: behind_angle_deg differs from measured camera/group motion geometry")
                            maximum = float(metadata.get("tracking_max_behind_angle_deg", 90.))
                            constraint_alignment=float(np.dot(motion_center-camera_position,direction)/motion_camera_distance)
                            constraint_angle=math.degrees(math.acos(float(np.clip(constraint_alignment,-1.,1.))))
                            if constraint_alignment <= 0 or constraint_angle > maximum + .05:
                                error(f"Frame {i}: tracking camera must remain behind group motion within {maximum:g}deg")
            if frame["phase"] not in ("approach", "track"):
                error(f"Frame {i}: unrecognized phase {frame['phase']!r}")
            if bool(frame["collision"]["has_collided"]):
                collisions += 1
            if "visible_count" in group:
                visible_counts.append(int(group["visible_count"]))
                if not 0 <= visible_counts[-1] <= n:
                    error(f"Frame {i}: visible target count outside [0, group size]")
            pixels = frame.get("target_visible_pixels", group.get("target_visible_pixels"))
            if pixels is not None:
                pixels = finite_vector(pixels, (n,))
                target_pixels.append(pixels)
                if (pixels < 0).any():
                    error(f"Frame {i}: negative target pixel count")
                if not direct_pose and "visible_count" in group and int(group["visible_count"]) != int((pixels >= 4).sum()):
                    error(f"Frame {i}: visible_count disagrees with per-target pixel threshold >=4")
            rgb = cv2.imread(str(relative_file(episode, frame["rgb_path"])), cv2.IMREAD_COLOR)
            depth=None
            if requires_depth:depth, depth_counts = validated_depth(relative_file(episode, frame['depth_path']), metadata)
            if rgb is None:
                raise ValueError("RGB cannot be decoded")
            rgb_hashes.append(hashlib.blake2b(rgb.tobytes(), digest_size=16).hexdigest())
            if requires_depth and (depth.ndim != 2 or depth.shape != rgb.shape[:2]):
                raise ValueError(f"RGB/depth size mismatch: {rgb.shape}/{depth.shape}")
            image_sizes.add((rgb.shape[1], rgb.shape[0]))
            if direct_pose:
                for issue in direct_pose_frame_errors(frame, metadata, (rgb.shape[1], rgb.shape[0]), n):
                    error(f"Frame {i}: {issue}")
            if requires_depth:
                valid = np.isfinite(depth) & (depth > 0)
                finite_fracs.append(float(valid.mean()))
                depth_invalid_counts.append(depth_counts['invalid'])
                depth_saturated_counts.append(depth_counts['saturated'])
                depth_total_pixels += depth_counts['total']
                if frame.get('depth_preview_path'):
                    preview = cv2.imread(str(relative_file(episode, frame['depth_preview_path'])), cv2.IMREAD_UNCHANGED)
                    if preview is None or preview.shape != rgb.shape or preview.dtype != np.uint8:
                        raise ValueError('Depth preview must be an RGB-sized uint8 color PNG')
                sampled = depth[::16, ::16]
                depth_samples.extend(sampled[np.isfinite(sampled) & (sampled > 0)].tolist())
            action = frame.get("action")
            realized = frame.get("realized_action")
            if i == len(frames) - 1:
                if action is not None or realized is not None:
                    error("Final frame action and realized_action must both be null")
                continue
            if action is None or realized is None:
                error(f"Frame {i}: nonterminal action/realized_action missing")
                continue
            following = frames[i+1]
            if frame_mode:
                for name, transition in (("action", action), ("realized_action", realized)):
                    if type(transition.get("transition_frames")) is not int or transition["transition_frames"] != 1:
                        error(f"Frame {i}: {name}.transition_frames must equal one")
                    if "dt_s" in transition or "actual_dt_s" in transition:
                        error(f"Frame {i}: frame schema {name} must not define durations")
            else:
                dt = float(following["t_sim_s"]) - t
                actual_dt.append(dt)
                timestamp_dt = (int(following["sim_timestamp_ns"]) - int(frame["sim_timestamp_ns"])) / 1e9
                if dt <= 0 or timestamp_dt <= 0:
                    error(f"Frame {i}: legacy timestamps are not strictly increasing")
                if abs(dt - timestamp_dt) > 1e-4:
                    error(f"Frame {i}: legacy elapsed time and timestamp intervals disagree")
            measured_xyz = world_to_body(
                np.asarray(following["observer"]["position_ned"]) - pos, quat)
            measured_yaw = wrap_degrees(float(following["observer"]["yaw_deg"]) - yaw)
            if abs(measured_yaw) > float(metadata.get("max_observer_yaw_step_deg", 30.))+.02:
                error(f"Frame {i}: observer yaw change exceeds per-frame limit")
            xyz_error = float(np.linalg.norm(measured_xyz - finite_vector(realized["delta_body_m"], (3,))))
            realized_yaw = float(realized["delta_yaw_deg"])
            if not np.isfinite(realized_yaw):
                raise ValueError("Realized yaw must be finite")
            yaw_error = abs(wrap_degrees(measured_yaw - realized_yaw))
            realized_xyz_errors.append(xyz_error)
            realized_yaw_errors.append(yaw_error)
            if xyz_error > 1e-4 or yaw_error > 1e-3:
                error(f"Frame {i}: realized action mismatch (XYZ {xyz_error:.6g}m, yaw {yaw_error:.6g}deg)")
            if is_unoccluded_approach(metadata):
                from scipy.spatial.transform import Rotation
                next_q=finite_vector(following['observer']['orientation_wxyz'],(4,))
                expected_q=Rotation.from_matrix(rotation_matrix(quat).T@rotation_matrix(next_q)).as_quat()[[3,0,1,2]]
                if quaternion_distance_deg(realized['delta_orientation_body_wxyz'],expected_q)>1e-3:
                    error(f'Frame {i}: realized full-attitude delta differs from measured poses')
            if not frame_mode:
                cmd_dt = float(action["dt_s"])
                if not np.isfinite(cmd_dt) or cmd_dt <= 0:
                    error(f"Frame {i}: legacy action duration must be positive finite")
                command_dt_error.append(abs(dt - cmd_dt))
                if "actual_dt_s" in action and (not np.isfinite(float(action["actual_dt_s"])) or abs(float(action["actual_dt_s"])-dt) > 1e-5):
                    error(f"Frame {i}: legacy actual_dt_s does not match timestamps")
                if "dt_s" in realized and (not np.isfinite(float(realized["dt_s"])) or abs(float(realized["dt_s"])-dt) > 1e-5):
                    error(f"Frame {i}: legacy realized duration does not match timestamps")
            if direct_pose:
                issues, cmd_xyz_error, cmd_yaw_error = direct_pose_action_errors(
                    action, following, pos, quat, yaw, measured_xyz, measured_yaw, metadata, frame["phase"])
                next_targets = finite_vector(motion_reference_positions(metadata,following), (n, 3))
                target_steps = np.linalg.norm(next_targets - motion_targets, axis=1)
                target_step_lengths.append(target_steps)
                if (np.abs(target_steps - movement["target_step_m"]) > .02).any():
                    issues.append("Every group member must move the frozen target step between adjacent frames (tolerance 0.02m)")
                for issue in issues:
                    error(f"Frame {i}: {issue}")
            else:
                commanded_xyz = finite_vector(action["delta_body_m"], (3,))
                command_velocity = finite_vector(action["velocity_world_m_s"], (3,))
                if not np.isfinite([float(action["delta_yaw_deg"]), float(action["yaw_rate_deg_s"])]).all():
                    error(f"Frame {i}: command yaw increment/rate is not finite")
                cmd_xyz_error = float(np.linalg.norm(commanded_xyz - world_to_body(command_velocity*cmd_dt, quat)))
                cmd_yaw_error = abs(float(action["delta_yaw_deg"]) - float(action["yaw_rate_deg_s"]) * cmd_dt)
                if cmd_xyz_error > 1e-4 or cmd_yaw_error > 1e-3:
                    error(f"Frame {i}: command increment is inconsistent with velocity/rate and duration")
            command_xyz_errors.append(cmd_xyz_error)
            command_yaw_errors.append(cmd_yaw_error)
        except Exception as exc:
            error(f"Frame {i}: {type(exc).__name__}: {exc}")
    result["image_sizes_wh"] = sorted(image_sizes)
    result["unique_rgb_frame_count"] = len(set(rgb_hashes))
    result["consecutive_identical_rgb_frame_count"] = sum(a == b for a, b in zip(rgb_hashes, rgb_hashes[1:]))
    if len(set(rgb_hashes)) < 2:
        error("RGB is unchanged throughout the episode")
    elif result["consecutive_identical_rgb_frame_count"] > .2 * len(rgb_hashes):
        warnings.append("More than 20% of successive RGB images are byte-identical")
    if len(image_sizes) != 1:
        error("Image dimensions are inconsistent")
    track_indices = [i for i, f in enumerate(frames) if f.get("phase") == "track"]
    result["track_frame_count"] = len(track_indices)
    if frame_mode and metadata.get("track_frame_count") != len(track_indices):
        error("Frame schema track_frame_count differs from recorded tracking observations")
    result["transition_frame_count"] = max(0, len(frames)-1)
    result["phase_frame_counts"] = {phase: sum(f.get("phase") == phase for f in frames)
                                    for phase in ("approach", "track")}
    from plan_validation import is_fixed_speed_track
    if not result["phase_frame_counts"]["approach"] and not is_fixed_speed_track(metadata):
        error("No approach phase")
    if not is_clear_approach(metadata) and len(track_indices) < args.min_track_frames:
        error(f"Tracking observations {len(track_indices)} are below required {args.min_track_frames} frames")
    if is_clear_approach(metadata):
        result['clear_approach_frames']=len(frames)
        result['tracking_tail_required']=False
        result['all_frame_clarity_required']=True
    if is_expert_follow(metadata):
        result['expert_follow_validation']='variable-step 4D pose expert; task condition explicitly recorded'
        result['expert_goal']=metadata.get('expert_goal')
        result['expert_success']=metadata.get('expert_success')
        result['required_qualified_track_frames']=metadata.get('required_qualified_track_frames')
        result['all_frame_clarity_required']=True
    result["collision_frame_count"] = collisions
    if collisions:
        error(f"Collision reported in {collisions} frames")
    result["group_center_range_m"] = summary(distances)
    result["track_group_center_range_m"] = summary(track_distances)
    result["track_camera_group_center_range_m"] = summary(track_camera_distances)
    if correction is not None:
        result['legacy_actor_origin_track_body_range_m']=summary(track_motion_distances)
        result['legacy_actor_origin_track_camera_range_m']=summary(track_motion_camera_distances)
    result["following_distance_reference" if distance_driven else "tracking_distance_reference"] = following_reference(metadata)
    if len(target_xyz) == len(frames):
        target_path = np.linalg.norm(np.diff(np.asarray(target_xyz), axis=0), axis=2).sum(axis=0)
        result["target_path_lengths_m"] = dict(zip(ids, target_path.tolist()))
        if (target_path < args.min_target_path_m).any():
            error("One or more targets did not move through the required minimum path length")
    if len(observer_xyz) == len(frames):
        result["observer_path_length_m"] = float(np.linalg.norm(np.diff(observer_xyz, axis=0), axis=1).sum())
    if direct_pose and target_step_lengths:
        result["target_displacement_per_step_m"] = {
            target_id: summary(np.asarray(target_step_lengths)[:, index]) for index, target_id in enumerate(ids)}
        result["max_target_step_error_m"] = float(np.max(np.abs(np.asarray(target_step_lengths) - movement["target_step_m"])))
    if distance_driven:
        try:
            start = int(metadata["tracking_start_frame"])
            planned_length = float(metadata["tracking_path_length_m"])
            planned_transitions = int(metadata["tracking_transition_count"])
            result["tracking_path_length_m"] = planned_length
            result["tracking_transition_count"] = max(0,len(frames)-1-start)
            if len(track_indices) != planned_transitions+1:
                error("Distance-driven tracking observations must equal tracking_transition_count+1")
            if len(observer_xyz) == len(frames):
                observer_path = np.asarray(observer_xyz)
                navigation_length = float(np.linalg.norm(np.diff(observer_path[:start+1],axis=0),axis=1).sum())
                tracking_length = float(np.linalg.norm(np.diff(observer_path[start:],axis=0),axis=1).sum())
                result["navigation_path_length_m"] = navigation_length
                result["actual_tracking_path_length_m"] = tracking_length
                if abs(navigation_length-float(metadata["navigation_path_length_m"])) > .05:
                    error("Measured navigation path differs from navigation_path_length_m by >0.05m")
                if abs(tracking_length-planned_length) > .05:
                    error("Measured observer tracking path differs from tracking_path_length_m by >0.05m")
            if len(motion_target_xyz) == len(frames):
                target_lengths = np.linalg.norm(np.diff(np.asarray(motion_target_xyz)[start:],axis=0),axis=2).sum(axis=0)
                result["target_tracking_path_lengths_m"] = dict(zip(ids,target_lengths.tolist()))
                if correction is not None:
                    center_lengths=np.linalg.norm(np.diff(np.asarray(target_xyz)[start:],axis=0),axis=2).sum(axis=0)
                    result['geometric_center_tracking_path_lengths_m']=dict(zip(ids,center_lengths.tolist()))
                if (np.abs(target_lengths-planned_length) > .05).any():
                    error("Measured target tracking path differs from tracking_path_length_m by >0.05m")
        except (KeyError,TypeError,ValueError) as exc:
            error(f"Distance-driven length verification: {exc}")
    result["realized_position_consistency_error_m"] = summary(realized_xyz_errors)
    result["realized_yaw_consistency_error_deg"] = summary(realized_yaw_errors)
    result["command_position_consistency_error_m"] = summary(command_xyz_errors)
    result["command_yaw_consistency_error_deg"] = summary(command_yaw_errors)
    result["camera_position_consistency_error_m"] = summary(camera_position_errors)
    result['rgb_depth_segmentation_render_timestamp_skew_ns' if requires_depth else 'rgb_segmentation_render_timestamp_skew_ns'] = summary(render_skews)
    result["depth_positive_finite_fraction"] = summary(finite_fracs)
    result["depth_invalid_pixel_count"] = summary(depth_invalid_counts)
    result["depth_saturated_pixel_count"] = summary(depth_saturated_counts)
    result["depth_invalid_pixel_total"] = int(sum(depth_invalid_counts))
    result["depth_saturated_pixel_total"] = int(sum(depth_saturated_counts))
    if depth_total_pixels:
        result["depth_invalid_pixel_fraction"] = sum(depth_invalid_counts) / depth_total_pixels
        result["depth_saturated_pixel_fraction"] = sum(depth_saturated_counts) / depth_total_pixels
    if depth_samples:
        result["depth_sample_quantiles_m"] = dict(zip(["p0", "p50", "p95", "p99", "p100"],
                                                np.percentile(depth_samples, [0, 50, 95, 99, 100]).tolist()))
        result["depth_sample_fraction_ge_1km"] = float(np.mean(np.asarray(depth_samples) >= 1000))
    meta_text = json.dumps(metadata).lower()
    result["depthperspective_declared_in_metadata"] = "depthperspective" in meta_text
    if not requires_depth:
        for key in list(result):
            if key.startswith('depth_') and key!='depth_required' or key=='depthperspective_declared_in_metadata':
                result.pop(key)
        result['depth_validation']='not_applicable_explicit_rgb_segmentation_only'
    elif "depthperspective" not in meta_text:
        warnings.append("Metadata does not explicitly declare DepthPerspective; physical units cannot be inferred from an array alone")
    if visible_counts:
        result["visible_target_count"] = summary(visible_counts)
        result["fraction_frames_with_any_visible_target"] = float(np.mean(np.asarray(visible_counts) > 0))
        if len(visible_counts) != len(frames):
            error("Visibility annotation missing on some frames")
        invisible_fraction = float(np.mean(np.asarray(visible_counts) < args.min_visible_targets))
        result["fraction_frames_below_min_visible_targets"] = invisible_fraction
        if invisible_fraction > args.max_invisible_fraction:
            error(f"Targets visible below minimum in {invisible_fraction:.1%} of frames")
    else:
        warnings.append("Target visibility annotations unavailable; visibility is not validated")
    if target_pixels:
        result["target_visible_pixel_count"] = {target_id: summary(np.asarray(target_pixels)[:, i])
                                               for i, target_id in enumerate(ids)}
        result["target_visible_frame_fraction"] = dict(zip(ids, (np.asarray(target_pixels) >= 4).mean(axis=0).tolist()))
        if (np.asarray(target_pixels).max(axis=0) < 4).any():
            error("One or more group members are never visibly resolved (at least four segmentation pixels)")
        if len(target_pixels) == len(frames) and track_indices:
            track_pixels = np.asarray(target_pixels)[track_indices]
            result["target_visible_track_frame_fraction"] = dict(zip(ids, (track_pixels >= 4).mean(axis=0).tolist()))
            longest_invisible = np.zeros(n)
            current_invisible = np.zeros(n)
            previous_track_index = None
            for index in track_indices:
                if previous_track_index is not None and index != previous_track_index + 1:
                    current_invisible[:] = 0
                current_invisible = np.where(np.asarray(target_pixels[index]) < 4, current_invisible+1, 0)
                longest_invisible = np.maximum(longest_invisible, current_invisible)
                previous_track_index = index
            result["target_longest_track_invisibility_frames"] = dict(zip(ids, longest_invisible.tolist()))
            if (longest_invisible > args.max_target_invisible_frames).any():
                error(f"One or more targets are invisible for more than {args.max_target_invisible_seconds:g}s while tracking")
    result["passed"] = not errors
    return result, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[1]
    from runtime_layout import directory
    parser.add_argument("--data-dir", type=Path, default=directory(project, "data"))
    parser.add_argument("--report-dir", type=Path, default=directory(project, "reports"))
    parser.add_argument("--preview-dir", type=Path, default=None,
                        help="Compatibility option; ignored (validation creates no previews)")
    parser.add_argument("--episode", action="append", help="Episode folder to validate; repeat to select several")
    parser.add_argument("--no-progress", action="store_true", help="Disable validation progress")
    parser.add_argument("--no-preview", action="store_true",
                        help="Compatibility option; previews are always disabled")
    parser.add_argument("--min-track-frames", type=int, default=10)
    parser.add_argument("--min-target-path-m", type=float, default=0.2)
    parser.add_argument("--min-visible-targets", type=int, default=1)
    parser.add_argument("--max-invisible-fraction", type=float, default=0.15)
    parser.add_argument("--max-target-invisible-frames", type=int, default=10)
    parser.add_argument("--depth-clip-m", type=float, default=100.0,
                        help="Compatibility option; ignored (validation creates no previews)")
    args = parser.parse_args()
    episodes = [args.data_dir / name for name in args.episode] if args.episode else sorted(args.data_dir.glob("episode_*"))
    if args.episode:
        missing = [str(path) for path in episodes if not path.is_dir()]
        if missing:
            parser.error("Missing episode directories: " + ", ".join(missing))
    episodes = [p for p in episodes if p.is_dir()]
    skipped_previews = []
    if not args.episode:
        skipped_previews = [p for p in episodes if is_preview_only_output(p)]
        skipped_paths = set(skipped_previews)
        episodes = [p for p in episodes if p not in skipped_paths]
    if skipped_previews:
        tqdm.write(f"Skipped {len(skipped_previews)} planned-preview-only episode directories: "
                   "image capture has not started; these do not count as validated episodes")
    report = {"data_dir": str(args.data_dir.resolve()), "episodes": [],
              "skipped_preview_only_episode_count": len(skipped_previews),
              "skipped_preview_only_episodes": [p.name for p in skipped_previews],
              "skipped_preview_only_reason": "Only a valid planned trajectory PNG exists; image capture has not started",
              "conventions": {"position": "shared world NED metres", "body_delta": "full observer-body forward/right/down metres (R(q)^T)",
                              "depth": "v8 RGB/segmentation-only captures omit depth; legacy declared depth remains decoded and checked in metres",
                              "action": "mode-aware commands: legacy velocity/rate integration or phase-specific direct target poses (navigation 10m, tracking 5m; targets 5m)",
                              "realized_action": "adjacent-pose measured motion"}}
    args.report_dir.mkdir(parents=True, exist_ok=True)
    for episode in tqdm(episodes, desc="Validate datasets", unit="episode",
                        dynamic_ncols=True, disable=args.no_progress):
        result, _ = validate_episode(episode, args)
        report["episodes"].append(result)
        (args.report_dir / f"{episode.name}_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        tqdm.write(f"{episode.name}: {'PASS' if result['passed'] else 'FAIL'}; "
                   f"{result.get('frame_count', 0)} frames; {len(result['errors'])} errors; {len(result['warnings'])} warnings")
    report["passed"] = bool(episodes) and all(x["passed"] for x in report["episodes"])
    report["episode_count"] = len(episodes)
    report["frame_count"] = sum(x.get("frame_count", 0) for x in report["episodes"])
    if not episodes:
        report["reason"] = ("No captured episodes to validate; only planned trajectory previews were found"
                            if skipped_previews else "No episode directories to validate")
        print(report["reason"] + "; dataset validation did not pass")
    report_path = args.report_dir / "dataset_validation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

