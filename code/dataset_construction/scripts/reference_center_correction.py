"""Pure label correction for preserved images and measured actor trajectories.

No dataset, image, archive or IQ is written here.  Target orientations in the
legacy captures were not measured: their fixed, frozen plan commands are used
explicitly to derive the new reference point.  Callers must authenticate the
original file bytes before supplying the source SHA256 values.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from uav_assets import (_asset_reference, reference_from_metadata,
                        reference_offset_ned, required_radius)


VERSION = "preserve_images_v1"
MOTION_REFERENCE = "legacy_actor_origin"
ORIENTATION_SOURCE = "frozen_plan_command_not_measured"


def _sha(value, name):
    if (not isinstance(value, str) or len(value) != 64 or
            any(character not in "0123456789abcdef" for character in value)):
        raise ValueError(name + " must be a lowercase SHA256")
    return value


def _finite(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(name + " has invalid shape or nonfinite values")
    return result


def _rotation(quaternion):
    q = _finite(quaternion, (4,), "wxyz quaternion")
    if np.linalg.norm(q) < 1e-12:
        raise ValueError("Cannot rotate with a zero quaternion")
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _command_yaws(frames):
    values = np.asarray([frame.get("target_yaw_rad", frame.get("observer_yaw_rad"))
                         for frame in frames], dtype=float)
    if values.shape != (len(frames),) or not np.isfinite(values).all():
        raise ValueError("Every legacy frame needs a finite target yaw command")
    changes = np.angle(np.exp(1j * (values - values[0])))
    if np.any(np.abs(changes) > 1e-10):
        raise ValueError("Preserving legacy motion requires one constant target yaw")
    return values


def _directions(centres):
    delta = np.diff(centres, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError("Target centre motion must remain nonstationary")
    direction = delta / lengths[:, None]
    return np.concatenate([direction, direction[-1:]], axis=0)


def _project(points, camera, width, height, hfov, margin):
    origin = _finite(camera["camera_position_ned"], (3,), "Camera position")
    local = np.einsum("ij,nj->ni", _rotation(camera["camera_orientation_wxyz"]).T,
                      points-origin, optimize=False)
    focal = width / (2 * math.tan(math.radians(hfov) / 2))
    pixels = []
    inside = True
    for forward, right, down in local:
        if forward <= 0:
            pixels.append(None)
            inside = False
            continue
        u = width/2 + focal*right/forward
        v = height/2 + focal*down/forward
        pixels.append([float(u), float(v)])
        inside = inside and margin <= u <= width-margin and margin <= v <= height-margin
    return pixels, bool(inside)


def _stats(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Geometric-centre statistics require finite samples")
    return dict(count=len(values), minimum=float(values.min()), maximum=float(values.max()),
                mean=float(values.mean()), standard_deviation=float(values.std()),
                initial=float(values[0]), final=float(values[-1]))


def _metrics(body_distances, camera_distances, behind_angles, start, metadata):
    result = dict(position_reference=metadata["target_reference"]["schema"],
                  source="preserved_actual_capture",
                  motion_reference=MOTION_REFERENCE, tracking_start_frame=start,
                  strict_fixed_center_following_claimed=False,
                  observer_to_group_center_m=_stats(body_distances),
                  camera_to_group_center_m=_stats(camera_distances),
                  tracking_observer_to_group_center_m=_stats(body_distances[start:]),
                  tracking_camera_to_group_center_m=_stats(camera_distances[start:]),
                  tracking_behind_angle_deg=_stats(behind_angles[start:]))
    for key, values in (("following_camera_distance_m", camera_distances),
                        ("following_body_distance_m", body_distances)):
        if key in metadata:
            frozen = float(metadata[key])
            result["legacy_"+key] = frozen
            result["maximum_tracking_deviation_from_legacy_"+key] = float(
                np.max(np.abs(np.asarray(values[start:])-frozen)))
    if "initial_distance_m" in metadata:
        result["legacy_initial_distance_m"] = float(metadata["initial_distance_m"])
        result["initial_distance_change_from_legacy_m"] = float(
            body_distances[0]-float(metadata["initial_distance_m"]))
    return result


def _preserve_legacy_evidence(metadata):
    """Keep old RF passes as historical evidence, never as a new-point pass."""
    evidence = copy.deepcopy(metadata.get("reference_center_legacy_evidence", {}))
    for key in ("observer_detectability_acceptance", "joint_planning",
                "reference_center_rf_qualification"):
        if key in metadata:
            evidence[key] = metadata.pop(key)
    if evidence:
        metadata["reference_center_legacy_evidence"] = evidence
    metadata["reference_center_rf_qualification"] = dict(
        status="pending_regenerated_iq", target_position_reference=metadata["target_reference"]["schema"],
        interpretation="Legacy FFT acceptance does not certify the corrected target reference")


def correct_capture(plan, metadata, rows, *, source_plan_path, source_plan_sha256,
                    source_metadata_sha256, source_frames_sha256, derived_plan_path=None):
    """Return ``(new_plan, new_metadata, new_rows, summary)`` without mutation.

    The source is a complete legacy capture whose original actor coordinates,
    images, camera/observer poses, timestamps, commands and instance boxes stay
    unchanged.  Only derived target reference labels and geometry are rebuilt.
    ``derived_plan_path`` optionally points a staged validation at its new plan;
    otherwise the existing canonical ``metadata.plan_file`` is preserved.
    """
    if not isinstance(plan, dict) or not isinstance(metadata, dict) or not isinstance(rows, list):
        raise ValueError("Require plan/metadata objects and actual frame rows")
    if reference_from_metadata(plan.get("metadata", {})) is not None or reference_from_metadata(metadata) is not None:
        raise ValueError("Only legacy actor-origin captures can be corrected")
    if "reference_center_correction" in metadata or "reference_center_correction" in plan.get("metadata", {}):
        raise ValueError("Reference-centre correction must not be applied twice")
    if not isinstance(source_plan_path, (str, Path)) or not str(source_plan_path):
        raise ValueError("An authenticated source plan path is required")
    source_hashes = dict(source_plan_sha256=_sha(source_plan_sha256, "source_plan_sha256"),
                         source_metadata_sha256=_sha(source_metadata_sha256, "source_metadata_sha256"),
                         source_frames_sha256=_sha(source_frames_sha256, "source_frames_sha256"))
    old_plan_metadata = plan["metadata"]
    frames = plan.get("frames")
    if (not isinstance(frames, list) or len(rows) < 2 or len(frames) != len(rows) or
            metadata.get("status") != "complete" or metadata.get("frame_count") != len(rows)):
        raise ValueError("Require matching complete plan and actual capture frame counts")
    if metadata.get("planner_metadata") != old_plan_metadata:
        raise ValueError("Capture does not contain this exact frozen plan metadata")
    if metadata.get("seed") != old_plan_metadata.get("seed"):
        raise ValueError("Capture and frozen plan seeds differ")
    if ("scenario_spec" in metadata and
            metadata["scenario_spec"] != old_plan_metadata.get("scenario_spec")):
        raise ValueError("Capture and frozen plan scenario specifications differ")
    ids = old_plan_metadata.get("member_ids")
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError("Require unique frozen member IDs")
    count = len(ids)
    assets = old_plan_metadata.get("member_asset_ids")
    if (not isinstance(assets, list) or len(assets) != count or len(set(assets)) != 1 or
            metadata.get("member_asset_ids") != assets):
        raise ValueError("Require one frozen asset model and identical capture assignments")
    scale = old_plan_metadata.get("target_scale_multiplier")
    if metadata.get("target_scale_multiplier") != scale:
        raise ValueError("Frozen capture and plan scales differ")
    reference = _asset_reference(assets[0], scale)
    required = required_radius(assets, scale, reference=reference) + .10
    if required > float(old_plan_metadata.get("target_bounding_radius_m", 0.)) + 1e-12:
        raise ValueError("New full-mesh envelope exceeds the frozen planning radius")
    yaws = _command_yaws(frames)
    actual_origins = []
    planned_origins = []
    for index, (frame, row) in enumerate(zip(frames, rows)):
        if (type(frame.get("frame_idx")) is not int or type(row.get("frame_idx")) is not int or
                frame["frame_idx"] != index or row["frame_idx"] != index):
            raise ValueError("Plan and capture frame indices must match contiguously")
        group = row.get("group", {})
        if group.get("ids") != ids or group.get("asset_ids") != assets:
            raise ValueError("Captured target identities or assets differ from the frozen plan")
        if group.get("position_reference") not in (None, ""):
            raise ValueError("Legacy group positions must not declare another reference")
        planned = _finite(frame.get("group_positions_ned"), (count, 3), "Planned actor origins")
        actual = _finite(group.get("positions_ned"), (count, 3), "Measured actor origins")
        if np.any(np.linalg.norm(actual-planned, axis=1) > .02):
            raise ValueError("Measured target origins differ from the frozen plan by more than 2cm")
        planned_origins.append(planned)
        actual_origins.append(actual)
    actual_origins = np.asarray(actual_origins)
    planned_origins = np.asarray(planned_origins)
    offsets = np.asarray([reference_offset_ned(reference, float(yaw)) for yaw in yaws])
    actual_positions = actual_origins + offsets[:, None, :]
    planned_positions = planned_origins + offsets[:, None, :]
    actual_centres = actual_positions.mean(axis=1)
    planned_centres = planned_positions.mean(axis=1)
    actual_directions = _directions(actual_centres)
    planned_directions = _directions(planned_centres)
    correction = dict(version=VERSION, motion_reference=MOTION_REFERENCE,
                      orientation_source=ORIENTATION_SOURCE, source_plan_path=str(source_plan_path),
                      **source_hashes, target_reference_schema=reference["schema"],
                      images_and_observer_unchanged=True, legacy_constraints_reference=MOTION_REFERENCE)
    new_plan = copy.deepcopy(plan)
    new_metadata = copy.deepcopy(metadata)
    new_rows = copy.deepcopy(rows)
    new_plan_metadata = new_plan["metadata"]
    for value in (new_plan_metadata, new_metadata):
        value["target_reference"] = copy.deepcopy(reference)
        value["reference_center_correction"] = copy.deepcopy(correction)
        value["target_orientation_source"] = ORIENTATION_SOURCE
        if "scenario_spec" in value:
            value["scenario_spec"]["target_reference"] = copy.deepcopy(reference)
        if isinstance(value.get("map_boundary"), dict):
            value["map_boundary"]["envelope_reference"] = MOTION_REFERENCE
        if isinstance(value.get("quality"), dict):
            value["quality"]["position_reference"] = MOTION_REFERENCE
        _preserve_legacy_evidence(value)
    if "center_altitude_m" in new_plan_metadata:
        new_plan_metadata.setdefault("reference_center_legacy_evidence", {})["center_altitude_m"] = (
            new_plan_metadata["center_altitude_m"])
        new_plan_metadata["center_altitude_m"] = float(-planned_centres[0, 2])
    new_metadata["target_bounding_radius_m"] = old_plan_metadata["target_bounding_radius_m"]
    if derived_plan_path is not None:
        new_metadata["plan_file"] = str(derived_plan_path)
    elif "plan_file" not in new_metadata:
        new_metadata["plan_file"] = str(source_plan_path)
    start = int(metadata["tracking_start_frame"])
    if not 0 <= start < len(rows):
        raise ValueError("Tracking start frame is outside the captured sequence")
    width, height = map(int, metadata["resolution"])
    hfov = float(metadata.get("reported_camera_fov_deg", metadata.get("fov_deg", 90.)))
    margin = float(metadata.get("fov_margin_px", 8.))
    if width <= 0 or height <= 0 or not 0 < hfov < 180 or not math.isfinite(margin) or margin < 0:
        raise ValueError("Invalid frozen camera geometry")
    body_distances = []
    camera_distances = []
    behind_angles = []
    observer_positions = []
    for index, (frame, row) in enumerate(zip(new_plan["frames"], new_rows)):
        frame["group_actor_origins_ned"] = planned_origins[index].tolist()
        frame["group_positions_ned"] = planned_positions[index].tolist()
        frame["group_center_ned"] = planned_centres[index].tolist()
        frame["group_motion_direction_ned"] = planned_directions[index].tolist()
        yaw = float(yaws[index])
        quaternion = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        group = row["group"]
        group.update(positions_ned=actual_positions[index].tolist(),
                     actor_origins_ned=actual_origins[index].tolist(),
                     orientations_wxyz=[quaternion.copy() for _ in ids],
                     orientation_source=ORIENTATION_SOURCE, orientation_command_yaw_rad=yaw,
                     position_reference=reference["schema"], center_ned=actual_centres[index].tolist(),
                     motion_direction_ned=actual_directions[index].tolist())
        group["projected_uv"], group["all_in_fov"] = _project(
            actual_positions[index], row["camera"], width, height, hfov, margin)
        observer = _finite(row["observer"]["position_ned"], (3,), "Observer position")
        camera = _finite(row["camera"]["camera_position_ned"], (3,), "Camera position")
        body_distance = float(np.linalg.norm(actual_centres[index]-observer))
        camera_distance = float(np.linalg.norm(actual_centres[index]-camera))
        if camera_distance <= 1e-12:
            raise ValueError("Camera coincides with corrected group centre")
        cosine = float(np.dot(camera-actual_centres[index], actual_directions[index])/camera_distance)
        behind = math.degrees(math.acos(float(np.clip(-cosine, -1., 1.))))
        row["group_distance_m"] = body_distance
        group["camera_group_distance_m"] = camera_distance
        group["behind_angle_deg"] = behind
        body_distances.append(body_distance)
        camera_distances.append(camera_distance)
        behind_angles.append(behind)
        observer_positions.append(observer)
    for index, row in enumerate(new_rows):
        if index+1 == len(new_rows):
            row["realized_action"] = None
            continue
        current = row["observer"]
        following = new_rows[index+1]["observer"]
        delta = np.asarray(following["position_ned"])-np.asarray(current["position_ned"])
        row["realized_action"] = dict(
            delta_body_m=(_rotation(current["orientation_wxyz"]).T@delta).tolist(),
            delta_yaw_deg=math.degrees(_wrap(math.radians(following["yaw_deg"]-current["yaw_deg"]))),
            transition_frames=1)
    metrics = _metrics(body_distances, camera_distances, behind_angles, start, new_metadata)
    new_metadata["geometric_center_metrics"] = metrics
    new_plan_metadata["geometric_center_metrics"] = copy.deepcopy(metrics)
    from plan_validation import validate_observer_detectability_geometry
    planned_observers = [frame["observer_reference_ned"] for frame in new_plan["frames"]]
    plan_geometry = validate_observer_detectability_geometry(
        planned_positions, planned_observers, new_plan_metadata, planning=True)
    if plan_geometry is not None:
        new_plan_metadata["observer_detectability_geometry"] = plan_geometry
    new_metadata["planner_metadata"] = copy.deepcopy(new_plan_metadata)
    actual_geometry = validate_observer_detectability_geometry(
        actual_positions, observer_positions, new_metadata)
    if actual_geometry is not None:
        new_metadata["observer_detectability_geometry"] = actual_geometry
    for index, row in enumerate(new_rows):
        geometry = validate_observer_detectability_geometry(
            actual_positions[index], observer_positions[index], new_metadata, check_cpi=False)
        if geometry is None:
            row.pop("observer_detectability_geometry", None)
        else:
            row["observer_detectability_geometry"] = geometry
    reference_from_metadata(new_metadata)
    immutable_row_fields = ("observer", "camera", "action", "sim_timestamp_ns", "rgb_path", "depth_path")
    immutable_group_fields = ("ids", "asset_ids", "actor_names", "bboxes_xywh", "target_visible_pixels",
                              "visible_count", "all_visible")
    for old, new in zip(rows, new_rows):
        if any(old.get(key) != new.get(key) for key in immutable_row_fields):
            raise AssertionError("Correction changed an immutable observer/image/action field")
        if any(old["group"].get(key) != new["group"].get(key) for key in immutable_group_fields):
            raise AssertionError("Correction changed an immutable instance/image field")
    summary = dict(version=VERSION, frame_count=len(rows), target_count=count, asset_id=assets[0],
                   target_reference=copy.deepcopy(reference), source=copy.deepcopy(correction),
                   constant_target_yaw_rad=float(yaws[0]), offset_ned_m=offsets[0].tolist(),
                   offset_distance_m=float(np.linalg.norm(offsets[0])),
                   geometric_center_metrics=copy.deepcopy(metrics),
                   frames_with_corrected_centers_in_fov=sum(row["group"]["all_in_fov"] for row in new_rows),
                   tracking_frames_with_corrected_centers_in_fov=sum(
                       row["group"]["all_in_fov"] for row in new_rows[start:]),
                   image_file_rewrites=0, observer_trajectory_changed=False,
                   frozen_motion_parameters_changed=False, requires_iq_regeneration=True,
                   rf_qualification="pending_regenerated_iq", orientation_source=ORIENTATION_SOURCE,
                   immutable_row_fields=list(immutable_row_fields),
                   immutable_group_fields=list(immutable_group_fields),
                   dependencies=dict(reference_table_sha256=reference["table_sha256"],
                                     source_uasset_sha256=reference["source_uasset_sha256"],
                                     source_uexp_sha256=reference["source_uexp_sha256"],
                                     selection_sha256=reference["selection_sha256"]))
    return new_plan, new_metadata, new_rows, summary
