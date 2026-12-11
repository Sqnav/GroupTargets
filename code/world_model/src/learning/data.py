"""Causal G1 histories and separate, origin-anchored supervision for G2.

The input stream contains only frozen localization observations. Ground truth
is opened after all causal histories and G1 forecasts for an episode are built,
and only fills the separate labels/metadata payload. Training requires the
explicitly validated, episode-held-out Phase F head prediction stream. This is
conditional head OOF, not OOF of the frozen detector and visual depth backbone.
"""
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import multiprocessing
import os
from pathlib import Path
import re

import numpy as np

from multimodal_fusion.scripts.common import atomic_json, digest, sha_file
from ..tracker import HierarchicalTracker, SOURCE_MODE, validated_config
from .contracts import GROUP_CONTRACT, GROUP_DEFINITION, MOTION_CONTRACT
from world_model.scripts.source_compatibility import source_name, source_sha


SCHEMA = 'causal_hierarchical_dynamics_sequences_fixed_cohort_v3'
_SEQUENCE_WORK_STATE = None
DEFAULTS = dict(history_frames=10, train_horizon_frames=5, rollout_frames=10,
                forecast_horizons=[5, 10], tracker={})
_INPUT_MEMBER_KEYS = {
    'position', 'velocity', 'acceleration', 'position_covariance', 'member_valid',
    'velocity_valid', 'acceleration_valid', 'observed', 'member_alive', 'reliability', 'age_s',
    'relation_context', 'relation_context_valid', 'relation_age_s',
}
_LABEL_MEMBER_KEYS = {
    'position', 'velocity', 'member_valid', 'velocity_valid',
    'relative_position', 'relative_velocity', 'relative_velocity_valid', 'cohort_member',
}
_BASELINE_MEMBER_KEYS = {'position', 'velocity', 'covariance', 'member_valid',
                         'velocity_valid', 'relative_position', 'relative_velocity'}


def _configuration(config):
    value = dict(DEFAULTS)
    value.update({k: v for k, v in (config or {}).items() if k in DEFAULTS})
    # Accept the descriptive aliases used by the workflow configuration.
    if 'train_horizon_frames' not in (config or {}) and 'train_horizon' in (config or {}):
        value['train_horizon_frames'] = config['train_horizon']
    if 'rollout_frames' not in (config or {}) and 'evaluation_horizon' in (config or {}):
        value['rollout_frames'] = config['evaluation_horizon']
    for name in ('history_frames', 'train_horizon_frames', 'rollout_frames'):
        if type(value[name]) is not int or value[name] < 1:
            raise ValueError('Expected positive integer ' + name)
    horizons = value['forecast_horizons']
    if not isinstance(horizons, (list, tuple)) or not horizons or any(type(h) is not int or h < 1 for h in horizons):
        raise ValueError('forecast_horizons must be positive integers')
    value['forecast_horizons'] = sorted(set(horizons))
    if value['history_frames'] < 2:
        raise ValueError('At least two history frames are needed for physical-time increments')
    if value['rollout_frames'] < max(value['forecast_horizons'] + [value['train_horizon_frames']]):
        raise ValueError('rollout_frames must cover every requested horizon')
    value['tracker'] = validated_config(value['tracker'])
    return copy.deepcopy(value)


def _binding_without_sources(binding):
    """Keep the SHA binding without repeating large per-file registries."""
    return {key: copy.deepcopy(value) for key, value in binding.items() if key != 'sources'}


def _source_contract(sources, evaluator):
    binding = sources.binding
    if binding.get('training_input_scope') != 'conditional_phase_f_head_oof':
        raise ValueError('G2 TRAIN requires conditional Phase F head OOF predictions; main-model TRAIN predictions are in-sample')
    if binding.get('training_oof_validated') is not True or binding.get('full_visual_oof') is not False:
        raise ValueError('A validated conditional OOF binding with full_visual_oof=False is required')
    if binding.get('frozen_visual_frontend') is not True:
        raise ValueError('The visual frontend must remain frozen for conditional Phase F head OOF')
    if binding.get('GT_in_observations') is not False:
        raise ValueError('Prediction sources must explicitly exclude GT from observations')
    episodes = list(sources.episodes)
    if len(set(episodes)) != len(episodes) or episodes != sorted(episodes):
        raise ValueError('Source episodes must be unique and sorted')
    for name in episodes:
        match = re.fullmatch(r'episode_(\d{6})', name)
        split = sources.split_of.get(name)
        if not match or split not in ('train', 'validation'):
            raise ValueError('Sequences accept named TRAIN/validation episodes only')
        number = int(match.group(1))
        if (split == 'train' and not 1 <= number <= 800) or (split == 'validation' and not 801 <= number <= 1000):
            raise ValueError('G2 preserves episodes 1..800 TRAIN and 801..1000 validation')
        if evaluator.split_of.get(name) != split:
            raise ValueError('Inference and offline label episode splits differ')
    if binding.get('split_manifest_sha256') != evaluator.binding.get('split_manifest_sha256'):
        raise ValueError('Inference and offline label split versions differ')
    if not episodes:
        raise ValueError('No episodes are available for sequence preparation')
    return episodes


def _vector(value, shape):
    array = np.asarray(value, dtype=np.float32)
    return array if array.shape == shape and np.isfinite(array).all() else None


def _history_input(history, world_ids, schedule):
    """Keep missing identities, never turn their last position into a measurement.

    A placeholder position/covariance is meaningful only together with
    ``member_valid``. Lifecycle and cached relation availability have their own
    masks, so a retained missing track can still forecast from its real history.
    """
    length, count = len(history), len(world_ids)
    inputs = {
        'position': np.zeros((length, count, 3), np.float32),
        'velocity': np.zeros((length, count, 3), np.float32),
        'acceleration': np.zeros((length, count, 3), np.float32),
        'position_covariance': np.broadcast_to(np.eye(3, dtype=np.float32), (length, count, 3, 3)).copy(),
        'relation_context': np.zeros((length, count, 14), np.float32),
    }
    for key in ('member_valid', 'velocity_valid', 'acceleration_valid', 'observed',
                'member_alive', 'relation_context_valid'):
        inputs[key] = np.zeros((length, count), bool)
    for key in ('reliability', 'age_s', 'relation_age_s'):
        inputs[key] = np.zeros((length, count), np.float32)
    for t, snapshot in enumerate(history):
        members = {m['world_track_id']: m for m in snapshot['state']['members']}
        for n, identifier in enumerate(world_ids):
            member = members.get(identifier)
            if member is None:
                continue
            alive = bool(member.get('track_alive', True))
            inputs['member_alive'][t, n] = alive
            inputs['reliability'][t, n] = float(member['reliability'])
            inputs['age_s'][t, n] = float(member['missed_time_s'])
            relation = snapshot['relations'].get(identifier)
            if relation is not None and alive:
                context, is_valid, observed_at = relation
                inputs['relation_context'][t, n] = context
                inputs['relation_context_valid'][t, n] = is_valid
                inputs['relation_age_s'][t, n] = max(0., snapshot['state']['physical_time_s'] - observed_at)
            position = _vector(member.get('position_3d'), (3,))
            covariance = _vector(member.get('position_covariance'), (3, 3))
            valid = bool(alive and member.get('observed', False) and member.get('valid', False)
                         and position is not None and covariance is not None)
            if not valid:
                continue
            if np.linalg.eigvalsh((covariance + covariance.T) / 2).min() <= 0:
                raise ValueError('G1 history has a nonpositive position covariance')
            inputs['position'][t, n] = position
            inputs['position_covariance'][t, n] = covariance
            inputs['member_valid'][t, n] = True
            inputs['observed'][t, n] = True
            for field in ('velocity', 'acceleration'):
                vector = _vector(member[field], (3,))
                if bool(member.get(field + '_valid', False)) and vector is not None:
                    inputs[field][t, n] = vector
                    inputs[field + '_valid'][t, n] = True
    history_times = np.asarray([s['state']['physical_time_s'] for s in history], np.float64)
    inputs['history_dt'] = np.r_[0., np.diff(history_times)].astype(np.float32)
    inputs['future_dt'] = np.diff(np.r_[history_times[-1], schedule]).astype(np.float32)
    inputs['member_slot_valid'] = inputs['member_alive'][-1].copy()
    if np.any(inputs['history_dt'][1:] <= 0) or np.any(inputs['future_dt'] <= 0):
        raise ValueError('History and future schedules must advance in physical time')
    return inputs


def _baseline_arrays(states, world_ids, member_eligible=None, config=None):
    """Compare the raw-CV baseline on the same causal member support as G2.

    The lifecycle tracker may remember a measurement older than G2's history
    window. Such an identity cannot become an extra baseline group member.
    Eligibility comes only from history masks, never from offline GT matches.
    """
    horizon, count = len(states), len(world_ids)
    if member_eligible is None:
        member_eligible = np.ones(count, bool)
    member_eligible = np.asarray(member_eligible, bool)
    if member_eligible.shape != (count,):
        raise ValueError('Baseline eligibility must align with origin member slots')
    eligible_ids = {key for key, valid in zip(world_ids, member_eligible) if valid}
    result = dict(position=np.zeros((horizon, count, 3), np.float32),
                  velocity=np.zeros((horizon, count, 3), np.float32),
                  covariance=np.broadcast_to(np.eye(3, dtype=np.float32), (horizon, count, 3, 3)).copy(),
                  member_valid=np.zeros((horizon, count), bool),
                  velocity_valid=np.zeros((horizon, count), bool),
                  relative_position=np.zeros((horizon, count, 3), np.float32),
                  relative_velocity=np.zeros((horizon, count, 3), np.float32),
                  group_center=np.zeros((horizon, 3), np.float32),
                  group_velocity=np.zeros((horizon, 3), np.float32),
                  group_spatial_covariance=np.zeros((horizon, 3, 3), np.float32),
                  group_valid=np.zeros(horizon, bool), group_velocity_valid=np.zeros(horizon, bool),
                  shape_valid=np.zeros(horizon, bool))
    for t, state in enumerate(states):
        selected = [m for m in state['members'] if m['world_track_id'] in eligible_ids]
        members = {m['world_track_id']: m for m in selected}
        for n, identifier in enumerate(world_ids):
            member = members.get(identifier)
            if member is None:
                continue
            position = _vector(member['position_3d'], (3,))
            covariance = _vector(member['position_covariance'], (3, 3))
            if not member.get('valid') or position is None or covariance is None:
                continue
            result['position'][t, n] = position
            result['covariance'][t, n] = covariance
            result['member_valid'][t, n] = True
            velocity = _vector(member.get('velocity'), (3,))
            if velocity is not None:
                result['velocity'][t, n] = velocity
            result['velocity_valid'][t, n] = bool(member.get('velocity_valid'))
        valid = result['member_valid'][t]
        if not np.array_equal(valid, member_eligible):
            raise ValueError('Raw-CV baseline changed the fixed origin cohort')
        if valid.any():
            points = result['position'][t, valid]
            center = points.mean(0)
            relative = points - center
            result['group_center'][t] = center
            result['group_spatial_covariance'][t] = relative.T @ relative / len(points)
            result['relative_position'][t, valid] = relative
            result['group_valid'][t] = True
            result['shape_valid'][t] = len(points) >= 2
            if result['velocity_valid'][t, valid].all():
                speed = result['velocity'][t, valid].mean(0)
                result['group_velocity'][t] = speed
                result['group_velocity_valid'][t] = True
                result['relative_velocity'][t, valid] = result['velocity'][t, valid] - speed
    return result


def _causal_samples(frames, config):
    """Build histories and baseline forecasts before opening episode labels."""
    history_size = config['history_frames']
    horizon = config['rollout_frames']
    minimum_future = (config['train_horizon_frames'] if frames and frames[0]['split'] == 'train'
                      else min(config['forecast_horizons']))
    tracker = HierarchicalTracker(config['tracker'])
    history, relations, samples = deque(maxlen=history_size), {}, []
    counts = Counter(frames=len(frames), insufficient_history=0, insufficient_future=0,
                     origins_without_members=0, samples=0)
    times = np.asarray([f['physical_time_s'] for f in frames], np.float64)
    ids = [f['frame_idx'] for f in frames]
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or ids != sorted(set(ids)):
        raise ValueError('Episode frame indices and physical times must strictly increase')
    for index, frame in enumerate(frames):
        state = tracker.step(frame)
        observed = {m['detection_uid']: m for m in frame['members']}
        if len(observed) != len(frame['members']):
            raise ValueError('Duplicate detection UID in observation frame')
        for member in state['members']:
            if not member['observed']:
                continue
            reference = observed.get(member['detection_uid'])
            if reference is None:
                raise ValueError('Current G1 observation has no source detection UID')
            context = _vector(reference.get('relation_context'), (14,))
            valid = bool(reference.get('relation_context_valid', False) and context is not None)
            relations[member['world_track_id']] = (context if valid else np.zeros(14, np.float32), valid, float(frame['physical_time_s']))
        live = {m['world_track_id'] for m in state['members']}
        relations = {key: value for key, value in relations.items() if key in live}
        history.append(dict(state=state, relations=copy.deepcopy(relations)))
        if len(history) < history_size:
            counts['insufficient_history'] += 1
            continue
        available = min(horizon, len(frames) - index - 1)
        for h in config['forecast_horizons']:
            counts['eligible_horizon_' + str(h)] += available >= h
            counts['insufficient_future_horizon_' + str(h)] += available < h
        if available < minimum_future:
            counts['insufficient_future'] += 1
            continue
        schedule = list(times[index + 1:index + horizon + 1])
        # These extra timestamps have no labels and are never scored. The
        # extension uses only the current observed sampling interval.
        last_interval = float(times[index] - times[index - 1])
        while len(schedule) < horizon:
            schedule.append((schedule[-1] if schedule else times[index]) + last_interval)
        world_ids = sorted(live)
        counts['origins_without_members'] += not bool(world_ids)
        baseline_states = tracker.forecast(schedule)
        inputs = _history_input(list(history), world_ids, schedule)
        eligible = inputs['member_slot_valid'] & inputs['member_valid'].any(0)
        samples.append(dict(inputs=inputs, baseline=_baseline_arrays(baseline_states, world_ids, eligible, config['tracker']),
                            origin_state=state, origin_index=index,
                            metadata=dict(episode_id=frame['episode_id'], split=frame['split'],
                                coordinate_frame='base_local', origin_frame_idx=int(frame['frame_idx']),
                                origin_time_s=float(frame['physical_time_s']),
                                history_frame_indices=ids[index - history_size + 1:index + 1],
                                future_frame_indices=ids[index + 1:index + available + 1] + [-1] * (horizon - available),
                                future_times=[float(t) for t in schedule], future_available_frames=available,
                                eligible_horizons=[h for h in config['forecast_horizons'] if h <= available],
                                training_horizon_eligible=available >= config['train_horizon_frames'],
                                world_track_ids=world_ids,
                                origin_detection_uids=[next(m for m in state['members'] if m['world_track_id'] == key).get('detection_uid') for key in world_ids],
                                origin_source_track_uids=[next(m for m in state['members'] if m['world_track_id'] == key).get('source_track_uid') for key in world_ids])))
        counts['samples'] += 1
    return samples, dict(counts)


def _truth_velocity(labels, ordered_ids, frame_index, identifier):
    if frame_index == 0:
        return None
    current, previous = labels[ordered_ids[frame_index]], labels[ordered_ids[frame_index - 1]]
    now = dict(zip(current['ids'], current['positions_base_local']))
    old = dict(zip(previous['ids'], previous['positions_base_local']))
    dt = float(current['physical_time_s'] - previous['physical_time_s'])
    if dt <= 0:
        raise ValueError('GT physical times must strictly increase')
    if identifier not in now or identifier not in old:
        return None
    return (np.asarray(now[identifier]) - np.asarray(old[identifier])) / dt


def _label_sample(sample, frames, labels, past_assignments, config):
    """Attach supervision without altering any inputs, origin slots or sample selection."""
    metadata = sample['metadata']
    origin_index = sample['origin_index']
    origin_id = metadata['origin_frame_idx']
    state = sample['origin_state']
    world_ids = metadata['world_track_ids']
    horizon, count = config['rollout_frames'], len(world_ids)
    eligible = sample['inputs']['member_slot_valid'] & sample['inputs']['member_valid'].any(0)
    eligible_ids = {key for key, valid in zip(world_ids, eligible) if valid}
    anchors = {}
    for member in state['members']:
        if member['world_track_id'] not in eligible_ids:
            continue
        uid = member.get('detection_uid') or member.get('last_detection_uid')
        if uid in past_assignments:
            anchors[member['world_track_id']] = past_assignments[uid]
    claims = defaultdict(list)
    for key, gt_id in anchors.items():
        claims[gt_id].append(key)
    ambiguous = {key for values in claims.values() if len(values) > 1 for key in values}
    anchors = {key: value for key, value in anchors.items() if key not in ambiguous}
    result = dict(cohort_member=np.broadcast_to(eligible, (horizon, count)).copy(),
                  cohort_size=np.full(horizon, int(eligible.sum()), np.int64),
                  cohort_missing_labels=np.full(horizon, int(eligible.sum()), np.int64),
                  shape_valid=np.zeros(horizon, bool),
                  full_group_same_cohort=np.zeros(horizon, bool),
                  position=np.zeros((horizon, count, 3), np.float32),
                  velocity=np.zeros((horizon, count, 3), np.float32),
                  member_valid=np.zeros((horizon, count), bool),
                  velocity_valid=np.zeros((horizon, count), bool),
                  relative_position=np.zeros((horizon, count, 3), np.float32),
                  relative_velocity=np.zeros((horizon, count, 3), np.float32),
                  relative_velocity_valid=np.zeros((horizon, count), bool),
                  group_center=np.zeros((horizon, 3), np.float32),
                  group_velocity=np.zeros((horizon, 3), np.float32),
                  group_spatial_covariance=np.zeros((horizon, 3, 3), np.float32),
                  group_valid=np.zeros(horizon, bool), group_velocity_valid=np.zeros(horizon, bool),
                  full_group_center=np.zeros((horizon, 3), np.float32),
                  full_group_spatial_covariance=np.zeros((horizon, 3, 3), np.float32),
                  full_group_valid=np.zeros(horizon, bool), full_group_count=np.zeros(horizon, np.int64),
                  future_available=np.zeros(horizon, bool))
    ordered_ids = [f['frame_idx'] for f in frames]
    for t, fid in enumerate(metadata['future_frame_indices']):
        if fid < 0:
            continue
        target = labels[fid]
        result['future_available'][t] = True
        by_id = dict(zip(target['ids'], target['positions_base_local']))
        for n, identifier in enumerate(world_ids):
            gt_id = anchors.get(identifier)
            position = _vector(by_id.get(gt_id), (3,)) if gt_id in by_id else None
            if position is None:
                continue
            result['position'][t, n] = position
            result['member_valid'][t, n] = True
            velocity = _truth_velocity(labels, ordered_ids, origin_index + t + 1, gt_id)
            if velocity is not None and np.isfinite(velocity).all():
                result['velocity'][t, n] = velocity
                result['velocity_valid'][t, n] = True
        valid = result['member_valid'][t]
        result['cohort_missing_labels'][t] = int(np.count_nonzero(eligible & ~valid))
        if eligible.any() and np.array_equal(valid, eligible):
            positions = result['position'][t, valid]
            center = positions.mean(0)
            centered = positions - center
            result['group_center'][t] = center
            result['group_spatial_covariance'][t] = centered.T @ centered / len(positions)
            result['group_valid'][t] = True
            result['shape_valid'][t] = len(positions) >= 2
            result['relative_position'][t, valid] = centered
            # A partial set of member velocities cannot supervise the complete
            # anchored group's velocity without changing its member support.
            if result['velocity_valid'][t, valid].all():
                velocity = result['velocity'][t, valid].mean(0)
                result['group_velocity'][t] = velocity
                result['group_velocity_valid'][t] = True
                result['relative_velocity'][t, valid] = result['velocity'][t, valid] - velocity
                result['relative_velocity_valid'][t, valid] = True
        full_positions = np.asarray(target['positions_base_local'], np.float32).reshape(-1, 3)
        result['full_group_count'][t] = len(full_positions)
        result['full_group_same_cohort'][t] = (bool(result['group_valid'][t])
            and set(anchors.values()) == set(target['ids']))
        if len(full_positions) and np.isfinite(full_positions).all():
            center = full_positions.mean(0)
            centered = full_positions - center
            result['full_group_center'][t] = center
            result['full_group_spatial_covariance'][t] = centered.T @ centered / len(full_positions)
            result['full_group_valid'][t] = True
    origin_truth = set(labels[origin_id]['ids'])
    anchored_truth = origin_truth & set(anchors.values())
    metadata.update(group_contract=GROUP_CONTRACT,
                    cohort_world_track_ids=[key for key, ok in zip(world_ids, eligible) if ok],
                    cohort_member_count=int(eligible.sum()),
                    anchor_gt_ids=[anchors.get(key) for key in world_ids], all_gt_count=len(origin_truth),
                    anchored_gt_count=len(anchored_truth), missing_origin_gt_anchors=len(origin_truth - anchored_truth),
                    duplicate_gt_identity_claims=sum(len(v) - 1 for v in claims.values()),
                    unlabelled_world_track_count=len(world_ids) - len(anchors),
                    origin_tracks_without_real_history=int((~eligible).sum()),
                    visible_fraction=len(anchored_truth) / len(origin_truth) if origin_truth else None,
                    identity_anchoring='offline matches at/before origin; fixed GT identity through rollout; no future rematching')
    sample['labels'] = result
    sample.pop('origin_state')
    sample.pop('origin_index')


def _attach_labels(samples, frames, evaluator, config):
    if not frames:
        return
    labels = evaluator.labels_for_episode(frames[0]['episode_id'])
    if set(labels) != {frame['frame_idx'] for frame in frames}:
        raise ValueError('Sequence input must cover every physical episode frame')
    for frame in frames:
        target = labels[frame['frame_idx']]
        if not np.isclose(frame['physical_time_s'], target['physical_time_s'], atol=1e-7, rtol=0):
            raise ValueError('Prediction/GT physical schedule mismatch')
        transform = frame['coordinate_transform']
        if not np.allclose(transform['origin_ned'], target['origin_ned'], atol=1e-6, rtol=0) or not np.allclose(transform['basis_columns_in_ned'], target['basis_columns_in_ned'], atol=1e-7, rtol=0):
            raise ValueError('Prediction/GT base_local coordinate transforms differ')
    by_origin = {s['metadata']['origin_frame_idx']: s for s in samples}
    past = {}
    for frame in frames:
        for uid, gt_id in labels[frame['frame_idx']]['detection_uid_to_gt_id'].items():
            if uid in past and past[uid] != gt_id:
                raise ValueError('An offline detection UID maps to multiple GT identities')
            past[uid] = gt_id
        sample = by_origin.get(frame['frame_idx'])
        if sample is not None:
            _label_sample(sample, frames, labels, past, config)


def _pad_member(array, length, axis):
    if array.shape[axis] > length:
        raise ValueError('Cannot truncate member slots while padding')
    padding = [(0, 0)] * array.ndim
    padding[axis] = (0, length - array.shape[axis])
    return np.pad(array, padding)


def _pack_episode(samples):
    if not samples:
        return {}
    maximum = max(1, max(len(row['metadata']['world_track_ids']) for row in samples))
    packed = {}
    for section, member_keys in (('inputs', _INPUT_MEMBER_KEYS), ('labels', _LABEL_MEMBER_KEYS), ('baseline', _BASELINE_MEMBER_KEYS)):
        for key in samples[0][section]:
            arrays = []
            for row in samples:
                array = row[section][key]
                if key in member_keys:
                    array = _pad_member(array, maximum, 1)
                elif section == 'inputs' and key == 'member_slot_valid':
                    array = _pad_member(array, maximum, 0)
                arrays.append(array)
            packed[section + '__' + key] = np.stack(arrays)
    return packed


def _atomic_npz(path, arrays):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _current_episode(root, name, binding_sha):
    receipt_path = root / 'episodes' / (name + '.complete.json')
    if not receipt_path.exists():
        return None
    try:
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('status') != 'complete' or receipt.get('binding_sha256') != binding_sha:
            return None
        signature = receipt.pop('content_sha256')
        if digest(receipt) != signature:
            return None
        receipt['content_sha256'] = signature
        for relative, expected in receipt['artifacts_sha256'].items():
            path = root / relative
            if not path.is_file() or sha_file(path) != expected:
                return None
        return receipt
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _expected_binding(sources, evaluator, config):
    config = _configuration(config)
    episodes = _source_contract(sources, evaluator)
    implementation_files = [Path(__file__), Path(__file__).parents[1] / 'tracker.py',
                            Path(__file__).parents[1] / 'state.py', Path(__file__).with_name('contracts.py')]
    binding = dict(schema=SCHEMA, config=config, coordinate_frame='base_local',
                   observation_state_mode=SOURCE_MODE,
                   history_measurements='current raw fusion observations only; no filtered or imputed positions',
                   missing_state='member_alive retains identity; member_valid/observed false; last true history sample anchors forecast',
                   baseline_member_support='same origin-alive identities with at least one true observation in the G2 history; groups reaggregated after causal masking',
                   observations=_binding_without_sources(sources.binding),
                   offline_labels=_binding_without_sources(evaluator.binding),
                   implementation_sha256={source_name(path): source_sha(path) for path in implementation_files},
                   episode_splits={name: sources.split_of[name] for name in episodes},
                   training_input_scope='conditional_phase_f_head_oof', full_visual_oof=False,
                   GT_in_model_inputs=False, TEST_added=False,
                   group_contract=GROUP_CONTRACT, motion_contract=MOTION_CONTRACT,
                   group_label_scope=GROUP_DEFINITION,
                   full_gt_comparison='separate population-mismatch diagnostic; never the fixed-cohort supervision target',
                   schedule='successive physical-time increments; unavailable padded steps have false future_available labels',
                   relation_context='last causal observation by persistent world ID with relation_age_s; no future feature reads')
    return episodes, config, binding


def validate_sequence_cache(sources, evaluator, cache_root, config=None):
    """Validate an existing cache against current sources/config, without writes."""
    episodes, _, expected = _expected_binding(sources, evaluator, config)
    root = Path(cache_root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    unsigned = dict(manifest)
    signature = unsigned.pop('content_sha256', None)
    if (manifest.get('status') != 'complete' or manifest.get('schema') != SCHEMA
            or digest(unsigned) != signature or manifest.get('binding') != expected
            or manifest.get('binding_sha256') != digest(expected)
            or set(manifest.get('episodes', {})) != set(episodes)):
        raise ValueError('G2 sequence cache does not match current observations, offline labels, configuration or code')
    for name in episodes:
        receipt = _current_episode(root, name, manifest['binding_sha256'])
        if receipt is None:
            raise ValueError('Incomplete/stale G2 sequence episode: ' + name)
        if (receipt['sample_count'] != manifest['episodes'][name]['sample_count']
                or receipt['split'] != manifest['episodes'][name]['split']):
            raise ValueError('G2 sequence manifest episode count/split mismatch')
    for relative, expected_sha in manifest['artifacts_sha256'].items():
        if sha_file(root / relative) != expected_sha:
            raise ValueError('G2 sequence artifact changed: ' + relative)
    sources.validate_unchanged()
    evaluator.validate_unchanged()
    return manifest


def _prepare_episode(name):
    sources, evaluator, root, config, binding_sha = _SEQUENCE_WORK_STATE
    receipt = _current_episode(root, name, binding_sha)
    if receipt is not None:
        return name, receipt, True
    frames = list(sources.iter_episode_frames(name))
    if not frames or any(frame['episode_id'] != name or frame['split'] != sources.split_of[name] for frame in frames):
        raise ValueError('Empty, mixed or incorrectly split observation episode: ' + name)
    samples, counts = _causal_samples(frames, config)
    _attach_labels(samples, frames, evaluator, config)
    counts.update(missing_origin_gt_anchors=sum(s['metadata']['missing_origin_gt_anchors'] for s in samples),
                  duplicate_gt_identity_claims=sum(s['metadata']['duplicate_gt_identity_claims'] for s in samples),
                  unlabelled_world_tracks=sum(s['metadata']['unlabelled_world_track_count'] for s in samples))
    data_path = root / 'episodes' / (name + '.npz')
    metadata_path = root / 'episodes' / (name + '.json')
    _atomic_npz(data_path, _pack_episode(samples))
    atomic_json(metadata_path, dict(schema=SCHEMA, episode_id=name, split=sources.split_of[name],
                                   binding_sha256=binding_sha, samples=[s['metadata'] for s in samples]))
    receipt = dict(status='complete', episode_id=name, split=sources.split_of[name],
                   binding_sha256=binding_sha, sample_count=len(samples), counts=counts,
                   artifacts_sha256={str(p.relative_to(root)): sha_file(p) for p in (data_path, metadata_path)})
    receipt['content_sha256'] = digest(receipt)
    atomic_json(root / 'episodes' / (name + '.complete.json'), receipt)
    return name, receipt, False


def prepare_sequences(sources, evaluator, output, config=None):
    """Prepare/reuse per-episode caches, returning their complete manifest.

    Inputs are physical-unit tensors, never normalized with validation or GT
    statistics. An origin is selected only by its available history/future
    schedule; missing/false detections remain slots with separate label masks.
    ``sources`` must be the validated conditional Phase F-head OOF adapter.
    """
    global _SEQUENCE_WORK_STATE
    episodes, config, binding = _expected_binding(sources, evaluator, config)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    binding_sha = digest(binding)
    receipts, totals, reused = {}, Counter(), 0
    import torch
    from tqdm import tqdm
    workers = int(os.environ.get('WORLD_SEQUENCE_WORKERS', '8'))
    if workers < 1:
        raise ValueError('WORLD_SEQUENCE_WORKERS must be positive')
    workers = min(workers, len(episodes), len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1)
    # Fork only before CUDA initialization. Workers inherit immutable validated
    # sources; each episode writes its own atomic files. Parent verifies all
    # source hashes again before publishing the global completion marker.
    if 'fork' not in multiprocessing.get_all_start_methods() or torch.cuda.is_initialized():
        workers = 1
    print(f'[G2 sequences] CPU episode workers={workers}.', flush=True)
    _SEQUENCE_WORK_STATE = (sources, evaluator, root, config, binding_sha)
    pool = None
    try:
        if workers > 1:
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork'))
            iterator = pool.map(_prepare_episode, episodes)
        else:
            iterator = map(_prepare_episode, episodes)
        for name, receipt, was_reused in tqdm(iterator, total=len(episodes), desc='G2 causal histories + offline labels', unit='episode'):
            receipts[name] = receipt
            reused += int(was_reused)
            totals.update(receipt['counts'])
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        _SEQUENCE_WORK_STATE = None
    # No completion marker is published if an upstream file changed mid-run.
    sources.validate_unchanged()
    evaluator.validate_unchanged()
    artifacts = {}
    for name, receipt in receipts.items():
        artifacts.update(receipt['artifacts_sha256'])
        path = root / 'episodes' / (name + '.complete.json')
        artifacts[str(path.relative_to(root))] = sha_file(path)
    manifest = dict(status='complete', schema=SCHEMA, binding=binding, binding_sha256=binding_sha,
                    episodes={name: dict(split=receipts[name]['split'], sample_count=receipts[name]['sample_count'],
                        counts=receipts[name]['counts']) for name in episodes},
                    sample_counts={split: sum(r['sample_count'] for r in receipts.values() if r['split'] == split)
                                   for split in ('train', 'validation')},
                    counts=dict(totals), artifacts_sha256=artifacts)
    manifest['content_sha256'] = digest(manifest)
    atomic_json(root / 'manifest.json', manifest)
    manifest['reused_episodes'] = reused  # runtime result only, outside the signed on-disk receipt
    return manifest


class SequenceDataset:
    """Lazy per-episode NPZ reader with a bounded LRU, no open file handles."""
    def __init__(self, cache_root, split='train', cache_size=2):
        if split not in ('train', 'validation'):
            raise ValueError('SequenceDataset only exposes train and validation')
        if type(cache_size) is not int or cache_size < 1:
            raise ValueError('cache_size must be a positive episode count')
        self.root = Path(cache_root).resolve()
        self.split, self.cache_size = split, cache_size
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        unsigned = dict(self.manifest)
        signature = unsigned.pop('content_sha256', None)
        if self.manifest.get('status') != 'complete' or self.manifest.get('schema') != SCHEMA or digest(unsigned) != signature:
            raise ValueError('Sequence cache manifest is incomplete or has changed')
        if digest(self.manifest['binding']) != self.manifest['binding_sha256']:
            raise ValueError('Sequence cache binding signature mismatch')
        self.binding = dict(schema=SCHEMA, split=split, cache_binding_sha256=self.manifest['binding_sha256'],
                            manifest_sha256=sha_file(self.root / 'manifest.json'),
                            training_input_scope=self.manifest['binding']['training_input_scope'],
                            full_visual_oof=False)
        self._cache, self._index, self._metadata, self._stats = OrderedDict(), [], {}, {}
        self.episodes = []
        for name, record in sorted(self.manifest['episodes'].items()):
            if record['split'] != split:
                continue
            receipt = _current_episode(self.root, name, self.manifest['binding_sha256'])
            if receipt is None:
                raise ValueError('Missing/stale sequence episode; run preparation again: ' + name)
            for relative in list(receipt['artifacts_sha256']) + ['episodes/' + name + '.complete.json']:
                path = self.root / relative
                if sha_file(path) != self.manifest['artifacts_sha256'].get(relative):
                    raise ValueError('Episode cache differs from the global manifest: ' + relative)
                stat = path.stat()
                self._stats[str(path)] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            metadata = json.loads((self.root / 'episodes' / (name + '.json')).read_text())
            if metadata['episode_id'] != name or metadata['split'] != split or metadata['binding_sha256'] != self.manifest['binding_sha256']:
                raise ValueError('Sequence metadata identity/binding mismatch')
            if len(metadata['samples']) != record['sample_count']:
                raise ValueError('Sequence sample count differs from manifest')
            self.episodes.append(name)
            self._metadata[name] = metadata['samples']
            self._index.extend((name, i) for i in range(record['sample_count']))

    def __len__(self):
        return len(self._index)

    def _load(self, name):
        path = self.root / 'episodes' / (name + '.npz')
        stat = path.stat()
        if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != self._stats[str(path)]:
            raise ValueError('Sequence tensors changed during training: ' + name)
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        with np.load(path, allow_pickle=False) as arrays:
            value = {key: arrays[key] for key in arrays.files}
        expected = self.manifest['episodes'][name]['sample_count']
        if any(array.shape[0] != expected for array in value.values()):
            raise ValueError('Misaligned tensors in sequence episode: ' + name)
        self._cache[name] = value
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return value

    def __getitem__(self, index):
        name, offset = self._index[index]
        arrays = self._load(name)
        metadata = copy.deepcopy(self._metadata[name][offset])
        count = len(metadata['world_track_ids'])
        result = dict(inputs={}, labels={}, baseline={}, metadata=metadata)
        for full_key, values in arrays.items():
            section, key = full_key.split('__', 1)
            array = values[offset]
            keys = _INPUT_MEMBER_KEYS if section == 'inputs' else _LABEL_MEMBER_KEYS if section == 'labels' else _BASELINE_MEMBER_KEYS
            if key in keys:
                array = array[:, :count]
            elif section == 'inputs' and key == 'member_slot_valid':
                array = array[:count]
            result[section][key] = np.array(array, copy=True)
        return result

    def __getstate__(self):
        state = dict(self.__dict__)
        state['_cache'] = OrderedDict()
        return state

    def validate_unchanged(self):
        if sha_file(self.root / 'manifest.json') != self.binding['manifest_sha256']:
            raise ValueError('Sequence manifest changed during training')
        for relative, expected in self.manifest['artifacts_sha256'].items():
            if sha_file(self.root / relative) != expected:
                raise ValueError('Sequence cache changed during training: ' + relative)
        return True


def collate_sequences(samples):
    """Pad origin member slots; return inputs, labels, G1 baseline and metadata."""
    import torch
    if not samples:
        raise ValueError('Cannot collate an empty sequence batch')
    maximum = max(1, max(sample['inputs']['position'].shape[1] for sample in samples))
    result = {'metadata': [copy.deepcopy(row['metadata']) for row in samples]}
    for section, member_keys in (('inputs', _INPUT_MEMBER_KEYS), ('labels', _LABEL_MEMBER_KEYS), ('baseline', _BASELINE_MEMBER_KEYS)):
        result[section] = {}
        keys = set(samples[0][section])
        if any(set(row[section]) != keys for row in samples):
            raise ValueError('Sequence batch schema differs between samples')
        for key in sorted(keys):
            arrays = []
            for sample in samples:
                array = np.asarray(sample[section][key])
                if key in member_keys:
                    array = _pad_member(array, maximum, 1)
                elif section == 'inputs' and key == 'member_slot_valid':
                    array = _pad_member(array, maximum, 0)
                arrays.append(array)
            result[section][key] = torch.from_numpy(np.stack(arrays))
    return result
