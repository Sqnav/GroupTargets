"""Causal GT-state geometric action selection, without a learned world model.

Camera coordinates follow AirSim: x forward, y right, z down. Actions are
body-frame displacements (metres) followed by a NED-yaw increment (degrees).
Projection scores are in-frame proxies; they do not predict scene occlusion.
"""
from dataclasses import dataclass, fields
import math

import torch


@dataclass(frozen=True)
class PlannerConfig:
    speed_m_s: float = 5.0
    max_yaw_rate_deg_s: float = 10.0
    target_distance_m: float | None = None
    minimum_distance_m: float = 1.0
    member_radius_m: float = 0.5
    fov_margin: float = 0.06
    fov_weight: float = 12.0
    center_weight: float = 0.5
    distance_weight: float = 2.0
    smoothness_weight: float = 0.05
    yaw_weight: float = 0.01
    horizon_discount: float = 0.95

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name == 'target_distance_m':
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'{field.name} must be finite')
            if value < 0:
                raise ValueError(f'{field.name} must be nonnegative')
        if min(self.speed_m_s, self.max_yaw_rate_deg_s, self.minimum_distance_m, self.member_radius_m) <= 0:
            raise ValueError('Physical speed, yaw rate, distance and radius must be positive')
        if self.target_distance_m is not None and self.target_distance_m < self.minimum_distance_m:
            raise ValueError('target_distance_m must be at least minimum_distance_m')
        if not 0 <= self.fov_margin < .5 or not 0 < self.horizon_discount <= 1:
            raise ValueError('Invalid FOV margin or horizon discount')


def _yaw(degrees):
    angle = degrees * (math.pi / 180.)
    c, s = angle.cos(), angle.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), -1).reshape(*degrees.shape, 3, 3)


def _mv(rotation, vector):
    return torch.matmul(rotation, vector.unsqueeze(-1)).squeeze(-1)


def _finite(value, description):
    if not torch.isfinite(value).all():
        raise ValueError(f'{description} must be finite')


class GroupObservationPlanner:
    """Normalize and score every candidate using current states and causal CV.

    No future-position or label payload is consulted. The goal cohort contains
    all current ``member_valid`` slots, including currently invisible members.
    Missing velocity means a stationary *target prediction*, not a zero action.
    """

    def __init__(self, config=None):
        self.config = config if isinstance(config, PlannerConfig) else PlannerConfig(**(config or {}))

    def _state(self, inputs, horizon, device, dtype):
        def tensor(key, shape=None, boolean=False):
            result = torch.as_tensor(inputs[key], device=device, dtype=torch.bool if boolean else dtype)
            if shape is not None and tuple(result.shape) != tuple(shape):
                raise ValueError(f'{key} must have shape {tuple(shape)}')
            return result

        position = tensor('position')
        if position.ndim != 4 or position.shape[-1] != 3:
            raise ValueError('position must have shape [B,T,N,3]')
        b, t, n, _ = position.shape
        if min(b, t, n, horizon) < 1:
            raise ValueError('A nonempty batch, history, member cohort and horizon are required')
        history_valid = tensor('history_valid', (b, t), True)
        if not history_valid.any(-1).all():
            raise ValueError('Each batch item requires a valid current history frame')
        index = torch.arange(t, device=device).expand(b, t).masked_fill(~history_valid, -1).amax(-1)
        batch = torch.arange(b, device=device)

        def current(key, trailing, boolean=False):
            return tensor(key, (b, t, *trailing), boolean)[batch, index]

        valid = current('member_valid', (n,), True)
        if not valid.any(-1).all():
            bad = torch.nonzero(~valid.any(-1)).flatten().cpu().tolist()
            raise ValueError(f'No valid current members in batch items {bad}')
        p = position[batch, index]
        _finite(p[valid], 'Valid member positions')
        p = torch.where(valid[..., None], p, torch.zeros_like(p))
        vv = current('velocity_valid', (n,), True) & valid
        velocity = current('velocity', (n, 3))
        _finite(velocity[vv], 'Valid member velocities')
        velocity = torch.where(vv[..., None], velocity, torch.zeros_like(velocity))
        body = current('observer_position', (3,))
        rotation = current('observer_rotation', (3, 3))
        camera = current('camera_position', (3,))
        camera_rotation = current('camera_rotation', (3, 3))
        for name, value in (('Observer position', body), ('Camera position', camera),
                            ('Observer rotation', rotation), ('Camera rotation', camera_rotation)):
            _finite(value, name)
        eye = torch.eye(3, dtype=dtype, device=device).expand(b, 3, 3)
        for name, value in (('Observer', rotation), ('Camera', camera_rotation)):
            if not torch.allclose(value.transpose(-1, -2) @ value, eye, atol=1e-4, rtol=1e-4) or not torch.allclose(torch.linalg.det(value), torch.ones(b, device=device, dtype=dtype), atol=1e-4, rtol=1e-4):
                raise ValueError(f'{name} rotation must be a proper rotation to NED')
        offset = _mv(rotation.transpose(-1, -2), camera - body)
        mount = rotation.transpose(-1, -2) @ camera_rotation
        intrinsics = tensor('intrinsics', (b, 4))
        size = tensor('image_size', (b, 2))
        _finite(intrinsics, 'Intrinsics'); _finite(size, 'Image size')
        if (intrinsics[:, :2] <= 0).any() or (size <= 0).any():
            raise ValueError('Focal lengths and image dimensions must be positive')
        dt = tensor('future_dt')
        if dt.ndim != 2 or dt.shape[0] != b or dt.shape[1] < horizon:
            raise ValueError('future_dt must provide [B,H] physical intervals')
        dt = dt[:, :horizon]
        _finite(dt, 'Future time intervals')
        if (dt <= 0).any():
            raise ValueError('Future time intervals must be positive')
        times = tensor('history_time', (b, t))
        _finite(times[history_valid], 'History times')
        previous_dt = dt[:, 0].clone()
        for item in range(b):
            stamps = times[item, history_valid[item]]
            if len(stamps) > 1:
                if (stamps.diff() <= 0).any():
                    raise ValueError('Valid history times must strictly increase')
                previous_dt[item] = stamps[-1] - stamps[-2]
        previous = current('previous_action', (4,))
        _finite(previous, 'Previous actions')
        previous_rate = previous / previous_dt[:, None]
        weight = valid.to(dtype) / valid.sum(-1, keepdim=True)
        center = (p * weight[..., None]).sum(1)
        mean_velocity = (velocity * weight[..., None]).sum(1)
        distance = torch.linalg.vector_norm(center - camera, dim=-1)
        mean_range = (torch.linalg.vector_norm(p - camera[:, None], dim=-1) * weight).sum(-1)
        distance = torch.where(distance > 1e-5, distance, mean_range)
        desired = distance.clamp_min(self.config.minimum_distance_m)
        if self.config.target_distance_m is not None:
            desired = torch.full_like(desired, self.config.target_distance_m)

        # Infer a local apparent extent from current boxes only. Unknown boxes
        # use a fixed physical radius, not a future image or a GT asset extent.
        boxes = current('boxes', (n, 4))
        box_valid = current('box_valid', (n,), True) & valid
        _finite(boxes[box_valid], 'Valid boxes')
        if (boxes[..., 2:][box_valid] <= 0).any():
            raise ValueError('Valid boxes must have positive normalized width and height')
        camera_point = _mv(camera_rotation.transpose(-1, -2)[:, None], p - camera[:, None])
        depth = camera_point[..., 0]
        extent = boxes[..., 2:] * size[:, None] * depth[..., None] / (2 * intrinsics[:, None, :2])
        usable_box = box_valid & (depth > 1e-4)
        extent = torch.where(usable_box[..., None], extent, torch.full_like(extent, self.config.member_radius_m))
        extent = extent.clamp_min(.05)
        return dict(position=p, velocity=velocity, valid=valid, weight=weight, body=body,
                    rotation=rotation, offset=offset, mount=mount, camera=camera,
                    intrinsics=intrinsics, size=size, dt=dt, previous_rate=previous_rate,
                    center=center, mean_velocity=mean_velocity, desired=desired, extent=extent)

    def _normalize(self, candidates, dt):
        _finite(candidates, 'Candidate actions')
        # Normalize direction after rescaling, so large finite proposals do not
        # overflow their norm and silently become zero displacements.
        scale = candidates[..., :3].abs().amax(-1, keepdim=True)
        if (scale == 0).any():
            raise ValueError('Every candidate step needs a nonzero translation direction; stationary actions are unsupported')
        direction = candidates[..., :3] / scale
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        displacement = direction * (self.config.speed_m_s * dt[:, None, :, None])
        limit = self.config.max_yaw_rate_deg_s * dt[:, None]
        yaw = torch.maximum(torch.minimum(candidates[..., 3], limit), -limit)
        return torch.cat((displacement, yaw[..., None]), -1)

    @torch.no_grad()
    def plan(self, inputs, candidates):
        candidates = torch.as_tensor(candidates)
        if candidates.ndim != 4 or candidates.shape[-1] != 4 or min(candidates.shape[:3]) < 1:
            raise ValueError('candidates must have nonempty shape [B,K,H,4]')
        if not candidates.is_floating_point():
            candidates = candidates.float()
        if candidates.dtype not in (torch.float32, torch.float64):
            candidates = candidates.float()
        b, k, horizon, _ = candidates.shape
        state = self._state(inputs, horizon, candidates.device, candidates.dtype)
        if state['body'].shape[0] != b:
            raise ValueError('Candidate batch and input batch differ')
        actions = self._normalize(candidates, state['dt'])
        body = state['body'][:, None].expand(-1, k, -1).clone()
        rotation = state['rotation'][:, None].expand(-1, k, -1, -1).clone()
        elapsed = actions.new_zeros(b)
        margins, coverage, distances, centers = [], [], [], []
        body_positions, camera_positions, camera_rotations = [], [], []
        for step in range(horizon):
            body = body + _mv(rotation, actions[:, :, step, :3])
            rotation = _yaw(actions[:, :, step, 3]) @ rotation
            camera = body + _mv(rotation, state['offset'][:, None])
            camera_rotation = rotation @ state['mount'][:, None]
            elapsed = elapsed + state['dt'][:, step]
            target = state['position'] + elapsed[:, None, None] * state['velocity']
            relative = target[:, None] - camera[:, :, None]
            point = _mv(camera_rotation.transpose(-1, -2)[:, :, None], relative)
            depth = point[..., 0]
            safe_depth = depth.clamp_min(1e-3)
            focal = state['intrinsics'][:, None, None, :2]
            principal = state['intrinsics'][:, None, None, 2:]
            uv = focal * point[..., 1:] / safe_depth[..., None] + principal
            half = focal * state['extent'][:, None] / safe_depth[..., None]
            lower = (uv - half) / state['size'][:, None, None]
            upper = (uv + half) / state['size'][:, None, None]
            margin = torch.cat((lower, 1 - upper), -1).amin(-1)
            margin = torch.where(depth > 1e-3, margin, -1 - depth.abs() / state['desired'][:, None, None])
            margin = margin.clamp(-10, .5)
            valid = state['valid'][:, None]
            margins.append(margin.masked_fill(~valid, float('inf')).amin(-1))
            coverage.append(((margin >= 0) & valid).sum(-1) / state['valid'].sum(-1)[:, None])
            # Extent bounds center the entire established cohort, not only its
            # mean member, while the worst-member margin prevents edge sacrifice.
            lo = lower.masked_fill(~valid[..., None], float('inf')).amin(-2)
            hi = upper.masked_fill(~valid[..., None], -float('inf')).amax(-2)
            centers.append(((.5 * (lo + hi) - .5).clamp(-10, 10).square()).mean(-1))
            target_center = (target * state['weight'][..., None]).sum(1)
            distances.append(torch.linalg.vector_norm(target_center[:, None] - camera, dim=-1))
            body_positions.append(body); camera_positions.append(camera); camera_rotations.append(camera_rotation)
        margin = torch.stack(margins, -1)
        covered = torch.stack(coverage, -1)
        distance = torch.stack(distances, -1)
        temporal = self.config.horizon_discount ** torch.arange(horizon, device=actions.device, dtype=actions.dtype)
        temporal = temporal / temporal.sum()
        fov = (torch.relu(self.config.fov_margin - margin).square() * temporal).sum(-1)
        center = (torch.stack(centers, -1) * temporal).sum(-1)
        distance_cost = ((distance.clamp_min(1e-3) / state['desired'][:, None, None]).log().square() * temporal).sum(-1)
        rates = actions / state['dt'][:, None, :, None]
        previous = torch.cat((state['previous_rate'][:, None, None].expand(-1, k, -1, -1), rates[:, :, :-1]), 2)
        units = actions.new_tensor([self.config.speed_m_s] * 3 + [self.config.max_yaw_rate_deg_s])
        smooth = (((rates - previous) / units).square().mean(-1) * temporal).sum(-1)
        yaw_cost = ((rates[..., 3] / self.config.max_yaw_rate_deg_s).square() * temporal).sum(-1)
        components = dict(fov=fov, center=center, distance=distance_cost, smoothness=smooth, yaw=yaw_cost)
        cost = (self.config.fov_weight * fov + self.config.center_weight * center +
                self.config.distance_weight * distance_cost + self.config.smoothness_weight * smooth + self.config.yaw_weight * yaw_cost)
        _finite(cost, 'Candidate costs')
        scores = -cost
        selected = scores.argmax(-1)
        batch = torch.arange(b, device=actions.device)
        chosen = actions[batch, selected]
        metrics = []
        for item in range(b):
            index = int(selected[item])
            metrics.append(dict(selected_index=index, score=float(scores[item, index]),
                                worst_fov_margin=float(margin[item, index].amin()),
                                mean_in_frame_fraction=float(covered[item, index].mean()),
                                target_distance_m=float(state['desired'][item]),
                                mean_distance_m=float(distance[item, index].mean()),
                                valid_member_count=int(state['valid'][item].sum()),
                                prediction='causal_current_state_constant_velocity',
                                visibility_semantics='geometric_in_frame_proxy_not_occlusion'))
        return dict(actions=chosen, first_action=chosen[:, 0], selected_index=selected,
                    scores=scores, candidate_actions=actions, cost_components=components, metrics=metrics,
                    worst_member_margin=margin, in_frame_fraction=covered,
                    observer_positions=torch.stack(body_positions, 2),
                    camera_positions=torch.stack(camera_positions, 2),
                    camera_rotations=torch.stack(camera_rotations, 2))

    @torch.no_grad()
    def feedback_candidates(self, inputs, horizon):
        """Seven deterministic CV-follow/orbit candidates at the configured speed."""
        position = torch.as_tensor(inputs['position'])
        dtype = position.dtype if position.dtype in (torch.float32, torch.float64) else torch.float32
        state = self._state(inputs, horizon, position.device, dtype)
        b = state['body'].shape[0]
        gains = position.new_tensor([[0., 0.], [.35, 0.], [.75, 0.], [.35, .5], [.35, -.5], [.75, 1.], [.75, -1.]], dtype=dtype)
        k = len(gains)
        body = state['body'][:, None].expand(-1, k, -1).clone()
        rotation = state['rotation'][:, None].expand(-1, k, -1, -1).clone()
        elapsed = torch.zeros(b, device=position.device, dtype=dtype)
        result = []
        for step in range(horizon):
            dt = state['dt'][:, step]
            elapsed = elapsed + dt
            center = state['center'] + elapsed[:, None] * state['mean_velocity']
            camera = body + _mv(rotation, state['offset'][:, None])
            delta = center[:, None] - camera
            distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
            direction = delta / distance.clamp_min(1e-6)
            tangent = torch.stack((-direction[..., 1], direction[..., 0], torch.zeros_like(direction[..., 0])), -1)
            tangent_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
            tangent = torch.where(tangent_norm > 1e-5, tangent / tangent_norm.clamp_min(1e-6), rotation[..., :, 1])
            world_velocity = (state['mean_velocity'][:, None] + gains[None, :, :1] *
                              (distance - state['desired'][:, None, None]) * direction +
                              gains[None, :, 1:] * self.config.speed_m_s * tangent)
            norm = torch.linalg.vector_norm(world_velocity, dim=-1, keepdim=True)
            world_velocity = torch.where(norm > 1e-5, world_velocity / norm.clamp_min(1e-6), tangent) * self.config.speed_m_s
            displacement = world_velocity * dt[:, None, None]
            local = _mv(rotation.transpose(-1, -2), displacement)
            body = body + displacement
            shifted_camera = body + _mv(rotation, state['offset'][:, None])
            toward = center[:, None] - shifted_camera
            forward = (rotation @ state['mount'][:, None])[..., :, 0]
            error = torch.atan2(toward[..., 1], toward[..., 0]) - torch.atan2(forward[..., 1], forward[..., 0])
            error = torch.atan2(error.sin(), error.cos()) * (180. / math.pi)
            limit = self.config.max_yaw_rate_deg_s * dt[:, None]
            yaw = torch.maximum(torch.minimum(error, limit), -limit)
            result.append(torch.cat((local, yaw[..., None]), -1))
            rotation = _yaw(yaw) @ rotation
        return torch.stack(result, 2)


def feedback_candidates(inputs, horizon, config=None):
    """Convenience entry point for the deterministic planner baseline."""
    return GroupObservationPlanner(config).feedback_candidates(inputs, horizon)
