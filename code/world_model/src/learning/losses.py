"""Future GT supervises G2 here; it never enters the model forward path."""
import math

import torch
from torch.nn import functional as F


DEFAULTS = dict(lambda_position=1., lambda_velocity=.2, lambda_group=.5,
    lambda_group_velocity=.1, lambda_shape=.1, lambda_shape_consistency=.05,
    lambda_relative_position=.2, lambda_relative_velocity=.05, lambda_nll=.01,
    lambda_horizon=.25, huber_delta_m=1., huber_delta_velocity_m_s=1.,
    shape_scale_m2=100., covariance_floor_m2=1e-4)


def _value(labels, name, *aliases):
    for key in (name,) + aliases:
        if key in labels:
            return labels[key]
    return None


def _masked_huber(prediction, target, valid, delta, zero):
    if target is None:
        return zero
    finite = torch.isfinite(target)
    while finite.ndim > valid.ndim:
        finite = finite.all(-1)
    valid = valid & finite
    if not valid.any():
        return zero
    return F.huber_loss(prediction[valid], target[valid], delta=delta)


def hierarchical_dynamics_loss(output, labels, config=None):
    """Return (total, scalar terms), masking unmatched/short-horizon targets.

    Labels use position/velocity [B,H,N,3], member_valid/velocity_valid
    [B,H,N], group_center/group_velocity [B,H,3], group_spatial_covariance
    [B,H,3,3], group_valid/group_velocity_valid [B,H]. Optional
    relative_position/relative_velocity and future_available [B,H] are
    supported. target_position/target_valid are accepted aliases.

    The position NLL uses the *uncertainty* covariance. Spatial-shape Huber
    and consistency losses use the distinct predicted group spread. Every
    future step is already autoregressive; the horizon term additionally
    scores the last physically available step of each member trajectory.
    """
    config = {**DEFAULTS, **({} if config is None else config)}
    for name, value in config.items():
        if name in DEFAULTS and (not math.isfinite(float(value)) or float(value) < 0):
            raise ValueError('Invalid nonnegative dynamics loss option ' + name)
    for name in ('huber_delta_m', 'huber_delta_velocity_m_s', 'shape_scale_m2', 'covariance_floor_m2'):
        if float(config[name]) <= 0:
            raise ValueError('Expected positive ' + name)
    prediction = output['position']
    zero = prediction.sum() * 0.
    target = _value(labels, 'position', 'target_position', 'gt_position')
    target_valid = _value(labels, 'member_valid', 'target_valid', 'matched')
    if target is None or target_valid is None:
        raise ValueError('Future position and member_valid supervision are required')
    if target.shape != prediction.shape or target_valid.shape != prediction.shape[:-1]:
        raise ValueError('G2 prediction/label horizon or member shapes differ')
    valid = target_valid.bool() & output['member_valid'].bool() & torch.isfinite(target).all(-1)
    future = _value(labels, 'future_available', 'future_valid')
    if future is not None:
        valid = valid & future.bool()[..., None]
    count = int(valid.sum().item())
    cohort = labels.get('cohort_member')
    if cohort is None or cohort.shape != target_valid.shape:
        raise ValueError('G3 requires explicit fixed-cohort labels; rebuild sequence caches')
    cohort = cohort.bool()
    if not torch.equal(cohort, cohort[:, :1].expand_as(cohort)):
        raise ValueError('Group cohort must remain fixed throughout a forecast')
    if not torch.equal(output['member_valid'].bool(), cohort):
        raise ValueError('Predicted group support differs from the causal origin cohort')
    names = ('position', 'velocity', 'group', 'group_velocity', 'shape', 'shape_consistency',
             'relative_position', 'relative_velocity', 'nll', 'horizon')
    terms = {name: zero for name in names}
    terms['count'] = count
    if not count:
        return zero, terms
    delta = float(config['huber_delta_m'])
    velocity_delta = float(config['huber_delta_velocity_m_s'])
    terms['position'] = _masked_huber(prediction, target, valid, delta, zero)
    target_velocity = _value(labels, 'velocity', 'target_velocity')
    velocity_valid = labels.get('velocity_valid', target_valid).bool() & valid & output['velocity_valid'].bool()
    terms['velocity'] = _masked_huber(output['velocity'], target_velocity, velocity_valid, velocity_delta, zero)
    complete_cohort = cohort.any(-1) & ((~cohort) | valid).all(-1)
    if (labels['group_valid'].bool() & ~complete_cohort).any():
        raise ValueError('Incomplete GT cohort cannot supervise a complete predicted group')
    group_valid = labels['group_valid'].bool() & output['group_valid'].bool() & complete_cohort
    if future is not None:
        group_valid = group_valid & future.bool()
    group_target = _value(labels, 'group_center', 'future_group_center')
    terms['group'] = _masked_huber(output['group_center'], group_target, group_valid, delta, zero)
    group_velocity_valid = (labels.get('group_velocity_valid', group_valid).bool() & group_valid
                            & output['group_velocity_valid'].bool())
    terms['group_velocity'] = _masked_huber(output['group_velocity'], _value(labels, 'group_velocity', 'future_group_velocity'),
                                           group_velocity_valid, velocity_delta, zero)
    shape_valid = group_valid & output['shape_valid'].bool() & labels['shape_valid'].bool()
    scale = float(config['shape_scale_m2'])
    shape_target = _value(labels, 'group_spatial_covariance', 'future_group_spatial_covariance')
    if shape_target is not None:
        terms['shape'] = _masked_huber(output['group_spatial_covariance'] / scale,
                                      shape_target / scale, shape_valid, 1., zero)
    if 'member_spatial_covariance' in output:
        terms['shape_consistency'] = _masked_huber(output['group_spatial_covariance'] / scale,
            output['member_spatial_covariance'] / scale, shape_valid, 1., zero)
    terms['relative_position'] = _masked_huber(output['relative_position'], labels.get('relative_position'),
                                              valid & group_valid[..., None], delta, zero)
    relative_velocity_valid = (labels.get('relative_velocity_valid', velocity_valid).bool() & velocity_valid
                               & group_velocity_valid[..., None])
    terms['relative_velocity'] = _masked_huber(output['relative_velocity'], labels.get('relative_velocity'), relative_velocity_valid, velocity_delta, zero)
    covariance = output['position_covariance'][valid]
    covariance = (covariance + covariance.transpose(-1, -2)) * .5
    identity = torch.eye(3, dtype=covariance.dtype, device=covariance.device)
    covariance = covariance + float(config['covariance_floor_m2']) * identity
    factor, info = torch.linalg.cholesky_ex(covariance)
    if (info != 0).any() or not torch.isfinite(factor).all():
        raise ValueError('G2 predicted a non-positive-definite or nonfinite position covariance')
    error = (prediction[valid] - target[valid])[..., None]
    whitened = torch.linalg.solve_triangular(factor, error, upper=False)
    mahalanobis = whitened.square().sum((-2, -1))
    log_determinant = 2. * factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    terms['nll'] = .5 * (mahalanobis + log_determinant + 3. * math.log(2. * math.pi)).mean()
    # The endpoint is per member, so short validation sequences are never
    # compared with invented future truth or silently counted as 10-step ADE.
    steps = torch.arange(valid.shape[1], device=valid.device)[None, :, None]
    last = torch.where(valid, steps, -torch.ones_like(steps)).amax(1)
    terminal = valid & (steps == last[:, None])
    terms['horizon'] = _masked_huber(prediction, target, terminal, delta, zero)
    total = sum(float(config['lambda_' + name]) * terms[name] for name in names)
    return total, terms


dynamics_loss = hierarchical_dynamics_loss
