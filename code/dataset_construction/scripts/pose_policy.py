#!/usr/bin/env python3
"""Obstacle, FOV and line-of-sight checks for pre-generated trajectories.

Positions are AirSim world NED. Distance-field queries use planner XYZ [x,-y,-z].
This module only evaluates supplied poses and never starts or controls AirSim.
"""
from __future__ import annotations
import math
import numpy as np


class DistanceField:
    def __init__(self, path):
        self.path = str(path)
        self.grid = np.load(path, mmap_mode="r")
        meta = np.load(str(path).replace(".npy", "_meta.npy"), allow_pickle=True).item()
        self.minimum = np.asarray(meta["min_xyz"], dtype=float)
        self.resolution = float(meta["resolution"])
        self.maximum = np.asarray(meta["max_xyz"], dtype=float)

    def distances(self, points):
        points = np.asarray(points, dtype=float)
        shape = points.shape[:-1]
        idx = np.floor((points.reshape(-1, 3)-self.minimum)/self.resolution).astype(int)
        valid = np.all((idx >= 0) & (idx < np.asarray(self.grid.shape)), axis=1)
        result = np.zeros(len(idx), dtype=float)
        q = idx[valid]
        result[valid] = self.grid[q[:, 0], q[:, 1], q[:, 2]]
        return result.reshape(shape)


class PosePolicy:
    def __init__(self, udf_path=None, *, field=None, step_m=5.0, allow_hold=True,
                 width=640, height=640, hfov_deg=90.0, vfov_deg=None,
                 margin_px=8.0, target_radius_m=1.5, camera_offset_body=(.46, 0., 0.),
                 clearance_m=5.0, los_clearance_m=3.0,
                 min_track_distance_m=7.0, max_track_distance_m=25.0):
        # allow_hold remains accepted for existing callers; only supplied poses are checked.
        if field is None and udf_path is None:
            raise ValueError("An obstacle distance field is required")
        self.field = field if field is not None else DistanceField(udf_path)
        self.step_m = float(step_m)
        self.width, self.height = int(width), int(height)
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = (float(vfov_deg) if vfov_deg is not None else
                         math.degrees(2*math.atan(math.tan(math.radians(hfov_deg)/2)*height/width)))
        self.margin_px = float(margin_px)
        self.target_radius_m = float(target_radius_m)
        self.camera_offset_body = np.asarray(camera_offset_body, dtype=float)
        self.clearance_m = float(clearance_m)
        self.los_clearance_m = float(los_clearance_m)
        self.min_track_distance_m = float(min_track_distance_m)
        self.max_track_distance_m = float(max_track_distance_m)
        if self.step_m <= 0 or not (0 < self.hfov_deg < 180 and 0 < self.vfov_deg < 180):
            raise ValueError("Invalid step or FOV")
        if not 0 <= self.margin_px < min(width, height)/2 or self.target_radius_m < 0:
            raise ValueError("Invalid margin or target radius")
        self.fx = width/(2*math.tan(math.radians(self.hfov_deg)/2))
        self.fy = height/(2*math.tan(math.radians(self.vfov_deg)/2))

    def _distances(self, positions_ned):
        return self.field.distances(np.asarray(positions_ned)*np.array([1., -1., -1.]))

    @staticmethod
    def _input(current_position_ned, group_positions_ned, reference_position_ned=None):
        p = np.asarray(current_position_ned, dtype=float)
        g = np.asarray(group_positions_ned, dtype=float)
        ref = None if reference_position_ned is None else np.asarray(reference_position_ned, dtype=float)
        if p.shape != (3,) or g.ndim != 2 or g.shape[1] != 3 or len(g) == 0:
            raise ValueError("Expected position (3,) and target positions (N,3)")
        if not np.isfinite(p).all() or not np.isfinite(g).all() or (ref is not None and (ref.shape != (3,) or not np.isfinite(ref).all())):
            raise ValueError("Nonfinite or malformed pose input")
        return p, g, ref

    def _evaluate_many(self, candidates, current, group, tracking):
        candidates = np.asarray(candidates, dtype=float).reshape(-1, 3)
        center = group.mean(axis=0)
        bearing = center[None, :]-candidates
        yaw = np.arctan2(bearing[:, 1], bearing[:, 0])
        forward = np.stack([np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))], axis=1)
        right = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))], axis=1)
        camera = candidates + forward*self.camera_offset_body[0] + right*self.camera_offset_body[1]
        camera[:, 2] += self.camera_offset_body[2]
        rel = group[None, :, :]-camera[:, None, :]
        depth = np.sum(rel*forward[:, None, :], axis=-1)
        lateral = np.sum(rel*right[:, None, :], axis=-1)
        vertical = rel[:, :, 2]
        radius = self.target_radius_m
        denominator = depth-radius
        # Conservative projected box enclosing the target's radius-m bounding ball.
        safe_denominator = np.maximum(denominator, 1e-12)
        extent_u = self.fx*(np.abs(lateral)+radius)/safe_denominator
        extent_v = self.fy*(np.abs(vertical)+radius)/safe_denominator
        border = np.minimum(self.width/2-extent_u, self.height/2-extent_v)
        fov = np.all((denominator > 0) & (border >= self.margin_px), axis=1)
        center_distance = np.linalg.norm(bearing, axis=1)
        range_ok = ((center_distance >= self.min_track_distance_m) &
                    (center_distance <= self.max_track_distance_m)) if tracking else np.ones(len(yaw), dtype=bool)
        alpha = np.linspace(0, 1, max(2, int(math.ceil(self.step_m/.5))+1))
        chord = current[None, None, :]*(1-alpha[None, :, None])+candidates[:, None, :]*alpha[None, :, None]
        path_clearance = self._distances(chord).min(axis=1)
        endpoint_clearance = self._distances(candidates)
        viable = fov & range_ok & (path_clearance >= self.clearance_m) & (endpoint_clearance >= self.clearance_m)
        los_clearance = np.full(len(candidates), -np.inf)
        indices = np.flatnonzero(viable)
        if len(indices):
            ray_length = np.linalg.norm(group[None, :, :]-camera[indices, None, :], axis=-1)
            nsamples = max(2, int(math.ceil(float(ray_length.max())/.5))+1)
            a = np.linspace(0., 1., nsamples)
            rays = camera[indices, None, None, :]*(1-a[None, None, :, None])+group[None, :, None, :]*a[None, None, :, None]
            los_clearance[indices] = self._distances(rays).min(axis=(1, 2))
        viable &= los_clearance >= self.los_clearance_m
        return dict(accepted=viable, yaw_rad=yaw, all_targets_in_fov=fov,
                    group_distance_m=center_distance, minimum_fov_margin_px=border.min(axis=1),
                    minimum_camera_forward_depth_m=depth.min(axis=1),
                    minimum_path_clearance_m=path_clearance,
                    endpoint_clearance_m=endpoint_clearance,
                    minimum_los_clearance_m=los_clearance)

    def evaluate_pose(self, position_ned, group_positions_ned, *,
                      current_position_ned=None, tracking=False):
        """Evaluate full-group FOV, distance, chord clearance and each target LOS."""
        position, group, _ = self._input(position_ned, group_positions_ned)
        current = position if current_position_ned is None else np.asarray(current_position_ned, dtype=float)
        result = self._evaluate_many(position[None, :], current, group, tracking)
        return {key: (bool(value[0]) if value.dtype == bool else float(value[0])) for key, value in result.items()}
