"""Small recurrent G2 dynamics with LOMO peers and no future observations.

Inputs are raw fusion observations and causal finite differences, never GT or
filtered/imputed positions. B=batch, T=history, N=origin
members, H=forecast length. Training uses T=10/H=5; the identical recurrence
runs H=10 at evaluation without teacher forcing. Member slots retain their
origin identity and no new members are introduced during a forecast.
"""
import torch
from torch import nn
from .contracts import GROUP_CONTRACT, MOTION_CONTRACT


INPUT_CONTRACT = 'raw_fusion_history_fixed_cohort_motion_masks_v3'
FORECAST_INITIALIZATION = (
    'last actual observation in history; valid velocity/acceleration propagate '
    'it to the origin using the elapsed physical time, exclusively as a forecast '
    'initialization; never a current observation or a GRU history sample'
)


def mlp(size, hidden, output=None):
    return nn.Sequential(nn.Linear(size, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden if output is None else output))


def clean(value):
    return torch.nan_to_num(value, nan=0., posinf=0., neginf=0.)


def features(value):
    finite = torch.isfinite(value)
    safe = torch.where(finite, value, torch.zeros_like(value))
    safe = torch.sign(safe) * torch.log1p(safe.abs())
    return torch.cat((safe.clamp(-20., 20.), finite.to(value.dtype)), -1)


def six(matrix):
    return torch.stack((matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2],
                        matrix[..., 0, 1], matrix[..., 0, 2], matrix[..., 1, 2]), -1)


def masked_softmax(score, valid):
    score = score.masked_fill(~valid, -torch.finfo(score.dtype).max)
    weights = torch.softmax(score, -1) * valid.to(score.dtype)
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


def cohort_state(position, velocity, hidden, valid, reliability, velocity_valid):
    """Arithmetic physical moments of a fixed cohort; confidence only pools features."""
    weight = valid.to(position.dtype)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1.)
    safe_position = torch.where(valid[..., None], position, torch.zeros_like(position))
    center = torch.einsum('bn,bnc->bc', weight, safe_position)
    motion_valid = valid & velocity_valid
    complete_velocity = valid.any(-1) & ((~valid) | motion_valid).all(-1)
    safe_velocity = torch.where(motion_valid[..., None], velocity, torch.zeros_like(velocity))
    speed = torch.einsum('bn,bnc->bc', weight, safe_velocity) * complete_velocity[..., None]
    feature_weight = weight * reliability.clamp(.05, 1.)
    feature_weight = feature_weight / feature_weight.sum(-1, keepdim=True).clamp_min(1e-12)
    pooled = torch.einsum('bn,bnc->bc', feature_weight, hidden)
    relative = (safe_position - center[:, None]) * valid[..., None]
    spread = torch.einsum('bn,bni,bnj->bij', weight, relative, relative)
    return weight, center, speed, pooled, spread


def peer_motion(value, pair_valid, reliability, motion_valid):
    """Unknown motion contributes neither a value nor weight to the denominator."""
    support = pair_valid & motion_valid[:, None, :]
    weight = support.to(value.dtype) * reliability[:, None, :].clamp(.05, 1.)
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
    safe = torch.where(motion_valid[..., None], value, torch.zeros_like(value))
    return torch.einsum('bij,bjc->bic', weight, safe), support.sum(-1)


class HierarchicalDynamicsNetwork(nn.Module):
    """Translation-equivariant, member-permutation-equivariant GRU dynamics.

    Required observation-only inputs:
      position/velocity/acceleration: [B,T,N,3]
      position_covariance: [B,T,N,3,3]
      member_valid/velocity_valid/observed/member_alive/reliability/age_s: [B,T,N]
      history_dt: [B,T], first entry may be zero
      future_dt: [B,H], strictly positive physical seconds
    Optional acceleration_valid, relation_context [B,T,N,14],
    relation_context_valid [B,T,N], member_slot_valid [B,N].

    member_valid/observed denote actual observations; member_alive only retains
    a missing identity. Missing samples never update the history GRU. The last
    true sample anchors each member and its physical age is propagated before
    forecasting, without inserting an extrapolated sample into the history.
    This propagation is a forecast initialization, not a measurement/filter.

    Absolute position is never encoded: history positions are relative to each
    member's last observed position, and edges use differences. LOMO
    common-motion inputs exclude the queried member; attention has no self
    edges. Group center/velocity are arithmetic aggregates of the fixed
    origin cohort. Group velocity is invalid unless every cohort velocity is valid. A separate learned spatial-shape head can shrink, expand or
    shear their spread and is trained with a shape-consistency penalty. That
    shape is not a position-uncertainty covariance.
    """
    def __init__(self, config=None):
        super().__init__()
        config = {} if config is None else config
        self.hidden_dim = int(config.get('hidden_dim', 64))
        self.position_scale = float(config.get('position_scale_m', 20.))
        self.velocity_scale = float(config.get('velocity_scale_m_s', 10.))
        self.acceleration_scale = float(config.get('acceleration_scale_m_s2', 3.))
        self.max_common = float(config.get('max_common_acceleration_residual_m_s2', 3.))
        self.max_relative = float(config.get('max_member_acceleration_residual_m_s2', 5.))
        self.std_floor = float(config.get('uncertainty_std_floor', .05))
        self.max_noise_std = float(config.get('max_acceleration_noise_std_m_s2', 5.))
        self.unknown_velocity_std = float(config.get('unknown_velocity_std_m_s', 20.))
        self.shape_log_scale = float(config.get('shape_log_scale_limit', 1.))
        self.shape_shear = float(config.get('shape_shear_limit', .5))
        if self.hidden_dim < 8 or min(self.position_scale, self.velocity_scale,
                self.acceleration_scale, self.max_common, self.max_relative,
                self.std_floor, self.max_noise_std, self.unknown_velocity_std,
                self.shape_log_scale, self.shape_shear) <= 0:
            raise ValueError('Invalid G2 model dimensions or physical scales')
        h = self.hidden_dim
        # 3 relative position + 3 velocity + 3 acceleration + 6 covariance
        # + 14 relation values + 7 validity/time/confidence quantities.
        self.state_encoder = mlp(2 * 36, h)
        self.history_cell = nn.GRUCell(h, h)
        self.rollout_cell = nn.GRUCell(h, h)
        self.common_head = mlp(h + 19, h, 3)
        self.edge_encoder = mlp(2 * 12, h)
        self.edge_score = mlp(3 * h, h, 1)
        self.edge_value = mlp(2 * h, h)
        self.member_head = mlp(2 * h + 8, h, 3)
        self.acceleration_noise_head = mlp(2 * h, h, 6)
        self.initial_velocity_noise_head = mlp(h, h, 6)
        self.shape_head = mlp(h + 6, h, 6)
        self.null_relation = nn.Parameter(torch.zeros(h))
        for head in (self.common_head, self.member_head, self.shape_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        for head in (self.acceleration_noise_head, self.initial_velocity_noise_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _state_features(self, position, origin, velocity, acceleration, covariance,
                        relation, observed, reliability, age, dt, vv, av, valid):
        raw = torch.cat(((position - origin) / self.position_scale,
            velocity / self.velocity_scale, acceleration / self.acceleration_scale,
            six(covariance) / self.position_scale**2, relation,
            torch.stack((observed, reliability, age / 10., dt / 10., vv, av,
                         valid.to(position.dtype)), -1)), -1)
        return self.state_encoder(features(raw))

    def _factor(self, raw, scale):
        """A bounded non-singular Cholesky factor; output is not calibrated."""
        diagonal = self.std_floor + scale * torch.sigmoid(raw[..., :3] - 2.)
        off = .5 * scale * torch.tanh(raw[..., 3:])
        zero = torch.zeros_like(diagonal[..., 0])
        return torch.stack((torch.stack((diagonal[..., 0], zero, zero), -1),
            torch.stack((off[..., 0], diagonal[..., 1], zero), -1),
            torch.stack((off[..., 1], off[..., 2], diagonal[..., 2]), -1)), -2)

    def _initial_covariance(self, covariance, hidden, velocity_valid, valid):
        eye = torch.eye(3, dtype=hidden.dtype, device=hidden.device)
        finite = torch.isfinite(covariance).all(-1).all(-1) & valid
        covariance = torch.where(finite[..., None, None], clean(covariance),
                                 eye * self.position_scale**2)
        covariance = .5 * covariance + .5 * covariance.transpose(-1, -2)
        # Observation covariances carry no trained gradients. Eigenvalue
        # flooring also makes malformed/missing input uncertainty finite PSD.
        minimum = torch.linalg.eigvalsh(covariance).amin(-1)
        covariance = covariance + (self.std_floor**2 - minimum).clamp_min(0.)[..., None, None] * eye
        factor = self._factor(self.initial_velocity_noise_head(hidden), self.velocity_scale)
        velocity_covariance = factor @ factor.transpose(-1, -2)
        velocity_covariance = velocity_covariance + (~velocity_valid)[..., None, None] * eye * self.unknown_velocity_std**2
        zero = torch.zeros_like(covariance)
        upper = torch.cat((covariance, zero), -1)
        lower = torch.cat((zero, velocity_covariance), -1)
        result = torch.cat((upper, lower), -2)
        return result * valid[..., None, None]

    def _peers(self, position, velocity, acceleration, hidden, covariance,
               valid, reliability, age, observed, velocity_valid, acceleration_valid):
        b, n, _ = position.shape
        pair_valid = valid[:, :, None] & valid[:, None, :]
        pair_valid = pair_valid & ~torch.eye(n, dtype=torch.bool, device=position.device)[None]
        weight = pair_valid.to(position.dtype) * reliability[:, None, :].clamp(.05, 1.)
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        pooled = torch.einsum('bij,bjc->bic', weight, hidden)
        center = torch.einsum('bij,bjc->bic', weight, position)
        velocity_valid = velocity_valid.bool() & valid & torch.isfinite(velocity).all(-1)
        acceleration_valid = acceleration_valid.bool() & valid & torch.isfinite(acceleration).all(-1)
        peer_velocity, velocity_count = peer_motion(velocity, pair_valid, reliability, velocity_valid)
        peer_acceleration, acceleration_count = peer_motion(acceleration, pair_valid, reliability, acceleration_valid)
        offsets = position[:, None] - center[:, :, None]
        spread = torch.einsum('bij,bijk,bijl->bikl', weight, offsets, offsets)
        count = pair_valid.sum(-1)
        has_peer = count > 0
        peer_reliability = torch.einsum('bij,bj->bi', weight, reliability)
        common_input = torch.cat((pooled, peer_velocity / self.velocity_scale,
            peer_acceleration / self.acceleration_scale, six(spread) / self.position_scale**2,
            torch.stack((has_peer.to(position.dtype), torch.log1p(count.to(position.dtype)),
                         peer_reliability, (velocity_count > 0).to(position.dtype),
                         torch.log1p(velocity_count.to(position.dtype)),
                         (acceleration_count > 0).to(position.dtype),
                         torch.log1p(acceleration_count.to(position.dtype))), -1)), -1)
        common = self.max_common * torch.tanh(self.common_head(common_input)) * has_peer[..., None]
        delta_p = position[:, None] - position[:, :, None]
        velocity_pair_valid = pair_valid & velocity_valid[:, :, None] & velocity_valid[:, None, :]
        safe_velocity = torch.where(velocity_valid[..., None], velocity, torch.zeros_like(velocity))
        delta_v = safe_velocity[:, None] - safe_velocity[:, :, None]
        # features() supplies an explicit finite mask, distinguishing unknown
        # relative velocity from a measured zero velocity.
        delta_v = torch.where(velocity_pair_valid[..., None], delta_v, torch.nan)
        uncertainty = covariance.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(self.std_floor**2).sqrt()
        scalar = torch.stack((torch.linalg.vector_norm(delta_p, dim=-1) / self.position_scale,
            uncertainty[:, :, None].expand(-1, -1, n) / self.position_scale,
            uncertainty[:, None, :].expand(-1, n, -1) / self.position_scale,
            reliability[:, None, :].expand(-1, n, -1),
            age[:, None, :].expand(-1, n, -1) / 10.,
            observed[:, None, :].expand(-1, n, -1)), -1)
        edge = self.edge_encoder(features(torch.cat((delta_p / self.position_scale,
                                                   delta_v / self.velocity_scale, scalar), -1)))
        own = hidden[:, :, None].expand(-1, -1, n, -1)
        other = hidden[:, None].expand(-1, n, -1, -1)
        attention = masked_softmax(self.edge_score(torch.cat((own, other, edge), -1)).squeeze(-1), pair_valid)
        context = (attention[..., None] * self.edge_value(torch.cat((other, edge), -1))).sum(-2)
        context = torch.where(has_peer[..., None], context, self.null_relation)
        relative_velocity_valid = (velocity_count > 0) & velocity_valid
        relative_velocity = torch.where(relative_velocity_valid[..., None],
            peer_velocity - safe_velocity, torch.zeros_like(velocity))
        relative_geometry = torch.cat(((center - position) / self.position_scale * has_peer[..., None],
                                       relative_velocity / self.velocity_scale), -1)
        own_input = torch.cat((hidden, context, relative_geometry,
            has_peer[..., None].to(position.dtype), relative_velocity_valid[..., None].to(position.dtype)), -1)
        member = self.max_relative * torch.tanh(self.member_head(own_input)) * valid[..., None]
        return common, member, context, attention, has_peer

    def _shape(self, empirical, hidden, shape_valid):
        """Learned spatial spread, separate from member location uncertainty."""
        raw = self.shape_head(torch.cat((hidden, six(empirical) / self.position_scale**2), -1))
        eye = torch.eye(3, dtype=empirical.dtype, device=empirical.device)
        # Numerical jitter is relative to spread, not observation uncertainty.
        jitter = (empirical.diagonal(dim1=-2, dim2=-1).sum(-1) * 1e-6).clamp_min(1e-4)
        baseline = torch.linalg.cholesky(empirical + eye * jitter[..., None, None])
        diagonal = baseline.diagonal(dim1=-2, dim2=-1) * torch.exp(self.shape_log_scale * torch.tanh(raw[..., :3]))
        scale = empirical.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-4).sqrt()
        offsets = self.shape_shear * scale[..., None] * torch.tanh(raw[..., 3:])
        zero = torch.zeros_like(diagonal[..., 0])
        factor = torch.stack((torch.stack((diagonal[..., 0], zero, zero), -1),
            torch.stack((baseline[..., 1, 0] + offsets[..., 0], diagonal[..., 1], zero), -1),
            torch.stack((baseline[..., 2, 0] + offsets[..., 1], baseline[..., 2, 1] + offsets[..., 2], diagonal[..., 2]), -1)), -2)
        return (factor @ factor.transpose(-1, -2)) * shape_valid[..., None, None]

    def forward(self, inputs):
        position = inputs['position']
        if position.ndim != 4 or position.shape[-1] != 3:
            raise ValueError('Expected position [B,T,N,3]')
        b, t, n, _ = position.shape
        future_dt = inputs['future_dt'].to(position)
        history_dt = inputs['history_dt'].to(position)
        if t < 1 or future_dt.ndim != 2 or future_dt.shape[0] != b or future_dt.shape[1] < 1:
            raise ValueError('A nonempty causal history and forecast schedule are required')
        if history_dt.shape != (b, t) or not torch.isfinite(history_dt).all() or (history_dt < 0).any() or (history_dt[:, 1:] <= 0).any():
            raise ValueError('History intervals must be positive physical seconds after the first entry')
        if not torch.isfinite(future_dt).all() or (future_dt <= 0).any():
            raise ValueError('Future time intervals must be finite positive seconds')
        horizon = future_dt.shape[1]
        if n == 0:
            zero = position.sum() * 0. + self.null_relation.sum() * 0.
            member = zero + position.new_zeros((b, horizon, 0, 3))
            group = zero + position.new_zeros((b, horizon, 3))
            covariance = zero + position.new_zeros((b, horizon, 0, 3, 3))
            spread = zero + position.new_zeros((b, horizon, 3, 3))
            return dict(position=member, velocity=member, acceleration=member,
                position_covariance=covariance, covariance=covariance, member_valid=torch.zeros((b, horizon, 0), dtype=torch.bool, device=position.device),
                velocity_valid=torch.zeros((b, horizon, 0), dtype=torch.bool, device=position.device),
                acceleration_valid=torch.zeros((b, horizon, 0), dtype=torch.bool, device=position.device),
                relative_velocity_valid=torch.zeros((b, horizon, 0), dtype=torch.bool, device=position.device),
                group_velocity_valid=torch.zeros((b, horizon), dtype=torch.bool, device=position.device),
                group_center=group, group_velocity=group, group_acceleration=group,
                group_spatial_covariance=spread, member_spatial_covariance=spread,
                group_valid=torch.zeros((b, horizon), dtype=torch.bool, device=position.device),
                shape_valid=torch.zeros((b, horizon), dtype=torch.bool, device=position.device),
                relative_position=member, relative_velocity=member, relative_acceleration=member,
                common_acceleration_residual=member, member_acceleration_residual=member,
                attention=zero + position.new_zeros((b, horizon, 0, 0)),
                null_relation_weight=zero + position.new_zeros((b, horizon, 0)))
        if 'member_alive' not in inputs or inputs['member_alive'].shape != (b, t, n):
            raise ValueError('G2 requires the raw observation contract: member_alive [B,T,N]; rebuild old sequence caches')
        alive = inputs['member_alive'].bool()
        history_valid = (inputs['member_valid'].bool() & inputs['observed'].bool()
                         & alive & torch.isfinite(position).all(-1))
        if 'member_slot_valid' in inputs:
            history_valid = history_valid & inputs['member_slot_valid'][:, None].bool()
        velocity_valid = inputs['velocity_valid'].bool() & torch.isfinite(inputs['velocity']).all(-1) & history_valid
        acceleration_valid = inputs.get('acceleration_valid', velocity_valid).bool() & torch.isfinite(inputs['acceleration']).all(-1) & history_valid
        positions = clean(position) * history_valid[..., None]
        velocities = clean(inputs['velocity']) * velocity_valid[..., None]
        accelerations = clean(inputs['acceleration']) * acceleration_valid[..., None]
        reliability = clean(inputs['reliability']).clamp(0., 1.)
        observed = inputs['observed'].to(position.dtype) * history_valid
        age = clean(inputs['age_s']).clamp_min(0.)
        relation = inputs.get('relation_context', position.new_zeros((b, t, n, 14)))
        relation_mask = inputs.get('relation_context_valid', history_valid).bool() & alive
        relation = torch.where(relation_mask[..., None], relation, torch.zeros_like(relation))
        last_index = (torch.arange(t, device=position.device)[None, :, None] + 1)
        last_index = (last_index * history_valid).amax(1).sub(1).clamp_min(0)
        batch_index = torch.arange(b, device=position.device)[:, None]
        member_index = torch.arange(n, device=position.device)[None, :]

        def last_observation(value):
            return value[batch_index, last_index, member_index]

        origin = last_observation(positions)
        times = history_dt.cumsum(1)
        hidden = position.new_zeros((b, n, self.hidden_dim))
        previous_time = times[:, 0, None].expand(-1, n)
        has_previous = torch.zeros((b, n), dtype=torch.bool, device=position.device)
        for index in range(t):
            elapsed = torch.where(has_previous, times[:, index, None] - previous_time,
                                  history_dt[:, index, None].expand(-1, n))
            encoded = self._state_features(positions[:, index], origin, velocities[:, index], accelerations[:, index],
                inputs['position_covariance'][:, index], relation[:, index], observed[:, index], reliability[:, index],
                age[:, index], elapsed, velocity_valid[:, index].to(position.dtype),
                acceleration_valid[:, index].to(position.dtype), history_valid[:, index])
            updated = self.history_cell(encoded.reshape(b * n, -1), hidden.reshape(b * n, -1)).reshape(b, n, -1)
            hidden = torch.where(history_valid[:, index, :, None], updated, hidden)
            previous_time = torch.where(history_valid[:, index], times[:, index, None], previous_time)
            has_previous = has_previous | history_valid[:, index]
        valid = alive[:, -1] & history_valid.any(1)
        if 'member_slot_valid' in inputs:
            valid = valid & inputs['member_slot_valid'].bool()
        vv = last_observation(velocity_valid) & valid
        group_velocity_valid = valid.any(-1) & ((~valid) | vv).all(-1)
        av = last_observation(acceleration_valid) & valid
        p, v, a = origin, last_observation(velocities), last_observation(accelerations)
        baseline_acceleration = a
        covariance = self._initial_covariance(last_observation(inputs['position_covariance']), hidden, vv, valid)
        reliability, age, observed = reliability[:, -1], age[:, -1], observed[:, -1]
        relation = relation[:, -1]
        output = {key: [] for key in ('position', 'velocity', 'acceleration', 'position_covariance',
            'group_center', 'group_velocity', 'group_acceleration', 'group_spatial_covariance',
            'member_spatial_covariance', 'relative_position', 'relative_velocity', 'relative_acceleration',
            'common_acceleration_residual', 'member_acceleration_residual', 'attention', 'null_relation_weight')}
        identity = torch.eye(3, dtype=position.dtype, device=position.device).expand(b, n, -1, -1)
        zero = torch.zeros_like(identity)
        # Each member's final true sample may be earlier than the common
        # origin. Account for that gap exactly once before future_dt, using
        # only historical finite differences. This temporary alignment is
        # never fed to the history GRU or exported as a current observation.
        gap = (times[:, -1, None] - times.gather(1, last_index)).clamp_min(0.) * valid
        p = (p + gap[..., None] * v + .5 * gap[..., None]**2 * a) * valid[..., None]
        v = (v + gap[..., None] * a) * valid[..., None]
        transition = torch.cat((torch.cat((identity, gap[..., None, None] * identity), -1),
                                torch.cat((zero, identity), -1)), -2)
        covariance = transition @ covariance @ transition.transpose(-1, -2)
        covariance = (covariance + covariance.transpose(-1, -2)) * .5 * valid[..., None, None]
        for step in range(horizon):
            dt = future_dt[:, step, None].expand(-1, n)
            encoded = self._state_features(p, origin, v, a, covariance[..., :3, :3], relation, observed,
                reliability, age, dt, vv.to(position.dtype), av.to(position.dtype), valid)
            updated = self.rollout_cell(encoded.reshape(b * n, -1), hidden.reshape(b * n, -1)).reshape(b, n, -1)
            hidden = torch.where(valid[..., None], updated, torch.zeros_like(hidden))
            common, residual, context, attention, has_peer = self._peers(p, v, a, hidden,
                covariance[..., :3, :3], valid, reliability, age, observed, vv, av)
            # Residuals correct the frozen origin acceleration at every step;
            # they are not repeatedly integrated as time-step-dependent jerk.
            a = (baseline_acceleration + common + residual) * valid[..., None]
            p = (p + dt[..., None] * v + .5 * dt[..., None]**2 * a) * valid[..., None]
            v = (v + dt[..., None] * a) * valid[..., None]
            factor = self._factor(self.acceleration_noise_head(torch.cat((hidden, context), -1)), self.max_noise_std)
            noise = factor @ factor.transpose(-1, -2)
            transition = torch.cat((torch.cat((identity, dt[..., None, None] * identity), -1),
                                    torch.cat((zero, identity), -1)), -2)
            gain = torch.cat((.5 * dt[..., None, None]**2 * identity, dt[..., None, None] * identity), -2)
            covariance = transition @ covariance @ transition.transpose(-1, -2) + gain @ noise @ gain.transpose(-1, -2)
            covariance = (covariance + covariance.transpose(-1, -2)) * .5 * valid[..., None, None]
            weight, center, speed, pooled, spread = cohort_state(p, v, hidden, valid, reliability, vv)
            group_a = torch.einsum('bn,bnc->bc', weight, a)
            shape = self._shape(spread, pooled, valid.sum(-1) >= 2)
            values = dict(position=p, velocity=v, acceleration=a, position_covariance=covariance[..., :3, :3],
                group_center=center, group_velocity=speed, group_acceleration=group_a,
                group_spatial_covariance=shape, member_spatial_covariance=spread,
                relative_position=(p - center[:, None]) * valid[..., None],
                relative_velocity=(v - speed[:, None]) * (valid & vv & group_velocity_valid[:, None])[..., None],
                relative_acceleration=(a - group_a[:, None]) * valid[..., None],
                common_acceleration_residual=common, member_acceleration_residual=residual,
                attention=attention, null_relation_weight=(~has_peer).to(position.dtype))
            for key, value in values.items():
                output[key].append(value)
            age = age + dt
            observed = torch.zeros_like(observed)
            av = valid  # subsequent accelerations are explicit learned forecasts
        result = {key: torch.stack(value, 1) for key, value in output.items()}
        result.update(member_valid=valid[:, None].expand(-1, horizon, -1),
            velocity_valid=vv[:, None].expand(-1, horizon, -1),
            acceleration_valid=valid[:, None].expand(-1, horizon, -1),
            relative_velocity_valid=(valid & vv & group_velocity_valid[:, None])[:, None].expand(-1, horizon, -1),
            group_velocity_valid=group_velocity_valid[:, None].expand(-1, horizon),
            group_valid=valid.any(-1)[:, None].expand(-1, horizon),
            shape_valid=(valid.sum(-1) >= 2)[:, None].expand(-1, horizon))
        result['covariance'] = result['position_covariance']
        return result
