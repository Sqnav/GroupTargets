"""Small NED geometry primitives shared by the GT WAM and its controller.

Rotations map body (forward, right, down) coordinates into world NED. Camera
coordinates use the same axis convention. Functions accept NumPy arrays or
Torch tensors; tensor operations remain differentiable.
"""
from __future__ import annotations

import numpy as np
import torch


def _tensor(value):
    return isinstance(value, torch.Tensor)


def _array(value, like=None):
    if _tensor(like):
        return torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if _tensor(value):
        return value if value.is_floating_point() else value.float()
    return np.asarray(value, dtype=float)


def rotation_wxyz(quaternion):
    """Convert normalized-or-normalizable wxyz quaternions to rotation matrices."""
    q = _array(quaternion)
    if q.shape[-1:] != (4,):
        raise ValueError("Expected a wxyz quaternion (..., 4)")
    if _tensor(q):
        norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        if not bool(torch.isfinite(q).all()) or bool((norm <= 1e-12).any()):
            raise ValueError("Quaternion must be finite and nonzero")
        q = q / norm
        w, x, y, z = q.unbind(-1)
        stack = lambda values: torch.stack(values, dim=-1)
    else:
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        if not np.isfinite(q).all() or np.any(norm <= 1e-12):
            raise ValueError("Quaternion must be finite and nonzero")
        q = q / norm
        w, x, y, z = np.moveaxis(q, -1, 0)
        stack = lambda values: np.stack(values, axis=-1)
    return stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                  2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                  2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))).reshape(q.shape[:-1] + (3, 3))


def yaw_from_rotation(rotation):
    r = _array(rotation)
    return torch.atan2(r[..., 1, 0], r[..., 0, 0]) if _tensor(r) else np.arctan2(r[..., 1, 0], r[..., 0, 0])


def wrap_angle(angle):
    if _tensor(angle):
        return torch.atan2(torch.sin(angle), torch.cos(angle))
    return np.arctan2(np.sin(angle), np.cos(angle))


def action_to_pose(position, rotation, action):
    """Apply source-body displacement and world yaw degrees, without a dt factor.

    World-z yaw left multiplication changes yaw while retaining source roll and
    pitch. Translation is always evaluated using the source rotation.
    """
    like = next((v for v in (position, rotation, action) if _tensor(v)), None)
    p, r, a = (_array(v, like) for v in (position, rotation, action))
    if p.shape[-1:] != (3,) or r.shape[-2:] != (3, 3) or a.shape[-1:] != (4,):
        raise ValueError("Expected position (...,3), rotation (...,3,3), action (...,4)")
    translated = p + (r @ a[..., :3, None])[..., 0]
    angle = a[..., 3] * (np.pi / 180.)
    if _tensor(a):
        c, s = torch.cos(angle), torch.sin(angle)
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        rz = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), dim=-1)
    else:
        c, s = np.cos(angle), np.sin(angle)
        zero, one = np.zeros_like(c), np.ones_like(c)
        rz = np.stack((c, -s, zero, s, c, zero, zero, zero, one), axis=-1)
    rz = rz.reshape(a.shape[:-1] + (3, 3))
    return translated, rz @ r


def pose_to_action(position, rotation, next_position, next_rotation):
    """Measured adjacent poses to source-body metres and wrapped yaw degrees."""
    like = next((v for v in (position, rotation, next_position, next_rotation) if _tensor(v)), None)
    p, r, p1, r1 = (_array(v, like) for v in (position, rotation, next_position, next_rotation))
    rt = r.transpose(-1, -2) if _tensor(r) else np.swapaxes(r, -1, -2)
    displacement = (rt @ (p1-p)[..., None])[..., 0]
    yaw = wrap_angle(yaw_from_rotation(r1)-yaw_from_rotation(r)) * (180. / np.pi)
    if _tensor(displacement):
        return torch.cat((displacement, yaw[..., None]), dim=-1)
    return np.concatenate((displacement, yaw[..., None]), axis=-1)


def camera_pose(position, rotation, offset_body_m=(.46, 0., 0.), camera_rotation_body=None):
    """Transform the known rigid camera mount from an observer body pose."""
    like = next((v for v in (position, rotation) if _tensor(v)), None)
    p, r, offset = (_array(v, like) for v in (position, rotation, offset_body_m))
    camera_position = p + (r @ offset[..., None])[..., 0]
    camera_rotation = r if camera_rotation_body is None else r @ _array(camera_rotation_body, like)
    return camera_position, camera_rotation


def project_points(points, camera_position, camera_rotation, intrinsics):
    """Return pixel uv, forward depth, and a finite/in-front validity mask.

    Points have shape (..., N, 3); camera and intrinsics may carry the same batch
    dimensions. Image-bound checks are intentionally left to the caller.
    """
    like = next((v for v in (points, camera_position, camera_rotation, intrinsics) if _tensor(v)), None)
    points, p, r, k = (_array(v, like) for v in (points, camera_position, camera_rotation, intrinsics))
    local = ((points-p[..., None, :])[..., None, :] @ r[..., None, :, :])[..., 0, :]
    depth = local[..., 0]
    if _tensor(local):
        valid = torch.isfinite(local).all(-1) & (depth > 1e-6)
        denominator = depth.clamp_min(1e-6)
        uv = torch.stack((k[..., None, 0]*local[..., 1]/denominator+k[..., None, 2],
                          k[..., None, 1]*local[..., 2]/denominator+k[..., None, 3]), dim=-1)
    else:
        valid = np.isfinite(local).all(-1) & (depth > 1e-6)
        denominator = np.maximum(depth, 1e-6)
        uv = np.stack((k[..., None, 0]*local[..., 1]/denominator+k[..., None, 2],
                       k[..., None, 1]*local[..., 2]/denominator+k[..., None, 3]), axis=-1)
    return uv, depth, valid
