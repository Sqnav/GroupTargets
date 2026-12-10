"""Identity-aligned raw fusion observations and a separate CV forecast baseline.

There is no measurement filter, motion association, or peer pseudo-measurement.
Missing identities remain in the lifecycle table without a current position.
"""
import copy

import numpy as np

from .state import group_and_lomo, serializable


SOURCE_MODE = 'raw_fusion_observations_v2'
DEFAULTS = dict(max_missing_s=5., minimum_confidence=.05, reliability_decay_s=3.,
    group_huber_scale_m=5., shared_camera_error_floor_m=.5, minimum_group_members=1,
    velocity_difference_max_gap_s=5.)
RETIRED_OPTIONS = frozenset(('motion', 'association_mahalanobis2',
    'association_max_distance_m', 'identity_gate_multiplier', 'peer_motion_prior_weight',
    'peer_prior_covariance_m2_per_s2', 'max_peer_acceleration_m_s2', 'enable_peer_motion_prior'))


def validated_config(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError('World observation configuration must be a dictionary')
    supplied = {} if config is None else config
    retired = sorted(set(supplied) & RETIRED_OPTIONS)
    if retired:
        raise ValueError('Filtering and motion reassociation were removed; remove legacy options: ' + ', '.join(retired))
    unknown = sorted(set(supplied) - set(DEFAULTS))
    if unknown:
        raise ValueError('Unknown world observation configuration: ' + ', '.join(unknown))
    value = {**DEFAULTS, **supplied}
    for key in ('max_missing_s', 'reliability_decay_s', 'group_huber_scale_m', 'velocity_difference_max_gap_s'):
        if isinstance(value[key], bool) or not np.isfinite(value[key]) or value[key] <= 0:
            raise ValueError('Expected positive ' + key)
    floor = value['shared_camera_error_floor_m']
    if isinstance(floor, bool) or not np.isfinite(floor) or floor < 0:
        raise ValueError('Expected nonnegative shared_camera_error_floor_m')
    confidence = value['minimum_confidence']
    if isinstance(confidence, bool) or not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('Expected probability-range minimum_confidence')
    if type(value['minimum_group_members']) is not int or value['minimum_group_members'] < 1:
        raise ValueError('Invalid minimum_group_members')
    return copy.deepcopy(value)


def _raw_covariance(value):
    """Validate without symmetrizing, flooring or otherwise changing input."""
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite 3 by 3 position covariance')
    scale = max(float(np.abs(matrix).max()), 1.)
    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-10 * scale):
        raise ValueError('Position covariance must be symmetric')
    if np.linalg.eigvalsh((matrix + matrix.T) * .5).min() < -1e-8 * scale:
        raise ValueError('Position covariance must be positive semidefinite')
    return matrix.copy()


class HierarchicalTracker:
    """Keep source identities and actual observations; forecast never updates them."""
    def __init__(self, config=None):
        self.config = validated_config(config)
        self.reset()

    def reset(self, episode_id=None):
        self.episode_id = episode_id
        self.frame_idx = None
        self.time = None
        self.tracks = {}
        self.next_id = 1
        self.aliases = {}

    def _observations(self, frame):
        observations, events, uids = [], [], set()
        for member in frame['members']:
            uid, detection = member.get('track_uid'), member.get('detection_uid')
            if not isinstance(uid, str) or not uid:
                raise ValueError('A nonempty source track_uid is required')
            if uid in uids:
                raise ValueError('Duplicate source track UID in frame')
            uids.add(uid)
            if not member.get('localization_valid', False):
                events.append(dict(kind='invalid_observation', source_track_uid=uid, detection_uid=detection))
                continue
            confidence = float(member.get('confidence', 0.))
            position = np.asarray(member.get('position_3d'), float)
            if not np.isfinite(confidence) or not 0 <= confidence <= 1 or confidence < self.config['minimum_confidence']:
                events.append(dict(kind='low_confidence_observation', source_track_uid=uid, detection_uid=detection))
                continue
            if position.shape != (3,) or not np.isfinite(position).all():
                events.append(dict(kind='invalid_position', source_track_uid=uid, detection_uid=detection))
                continue
            observations.append(dict(uid=uid, track_id=member.get('track_id'), detection_uid=detection,
                position=position.copy(), covariance=_raw_covariance(member['position_covariance']),
                confidence=confidence, relation_context=copy.deepcopy(member.get('relation_context'))))
        # Initial numeric aliases are deterministic under member permutations.
        return sorted(observations, key=lambda row: row['uid']), events

    def _retire(self, time, events):
        expired = [key for key, track in self.tracks.items()
            if time - track['last_observed_time'] > self.config['max_missing_s'] + 1e-9]
        for key in expired:
            track = self.tracks.pop(key)
            events.append(dict(kind='expired', world_track_id=key, source_track_uid=track['source_track_uid']))
        self.aliases = {key: value for key, value in self.aliases.items() if value in self.tracks}

    def _record(self, track, observation, time):
        history = track['history']
        history.append(dict(time=time, position=observation['position'].copy(), covariance=observation['covariance'].copy()))
        del history[:-3]
        derivatives = dict(velocity=None, velocity_covariance=None, velocity_valid=False,
            velocity_time_s=None, velocity_interval_s=None, acceleration=None,
            acceleration_covariance=None, acceleration_valid=False, acceleration_time_s=None)
        if len(history) >= 2:
            previous, current = history[-2:]
            dt = current['time'] - previous['time']
            if 0 < dt <= self.config['velocity_difference_max_gap_s']:
                derivatives.update(velocity=(current['position'] - previous['position']) / dt,
                    velocity_covariance=(current['covariance'] + previous['covariance']) / dt**2,
                    velocity_valid=True, velocity_time_s=(current['time'] + previous['time']) * .5,
                    velocity_interval_s=dt)
                if len(history) == 3:
                    first = history[0]
                    previous_dt = previous['time'] - first['time']
                    if 0 < previous_dt <= self.config['velocity_difference_max_gap_s']:
                        previous_velocity = (previous['position'] - first['position']) / previous_dt
                        midpoint_dt = (previous_dt + dt) * .5
                        # The middle observation occurs in both differences;
                        # combine its coefficient before propagating covariance.
                        coefficients = np.array([1. / previous_dt, -(1. / previous_dt + 1. / dt), 1. / dt]) / midpoint_dt
                        acceleration_covariance = sum(c**2 * row['covariance'] for c, row in zip(coefficients, history))
                        derivatives.update(acceleration=(derivatives['velocity'] - previous_velocity) / midpoint_dt,
                            acceleration_covariance=acceleration_covariance, acceleration_valid=True,
                            acceleration_time_s=(first['time'] + 2 * previous['time'] + current['time']) * .25)
        track.update(source_track_id=observation['track_id'], detection_uid=observation['detection_uid'],
            last_detection_uid=observation['detection_uid'], last_observed_time=time,
            confidence=observation['confidence'], observed=True, was_missing=False,
            observation_count=track['observation_count'] + 1, relation_context=observation['relation_context'],
            **derivatives)

    def _snapshot(self, time):
        members = []
        for identifier, track in sorted(self.tracks.items()):
            last = track['history'][-1]
            observed = bool(track['observed'])
            age = max(time - track['last_observed_time'], 0.)
            member = dict(world_track_id=identifier, source_track_uid=track['source_track_uid'],
                source_track_id=track['source_track_id'], track_uid=track['source_track_uid'],
                track_id=track['source_track_id'], detection_uid=track['detection_uid'] if observed else None,
                last_detection_uid=track['last_detection_uid'], position_3d=last['position'].copy() if observed else None,
                position_covariance=last['covariance'].copy() if observed else None,
                valid=observed, observed=observed, track_alive=True, forecast_only=False, source=SOURCE_MODE,
                reliability=float(track['confidence'] * np.exp(-age / self.config['reliability_decay_s'])),
                detection_confidence=track['confidence'] if observed else None, missed_time_s=age,
                last_observed_time_s=track['last_observed_time'], observation_count=track['observation_count'],
                last_observed_position=last['position'].copy(), last_observed_covariance=last['covariance'].copy(),
                last_observed_confidence=track['confidence'], last_observed_valid=True,
                relation_context=copy.deepcopy(track['relation_context']) if observed else None,
                covariance_calibrated=False,
                derivative_covariance_semantics='independent observation-error propagation; temporal correlations unknown; uncalibrated')
            for name in ('velocity', 'acceleration'):
                valid = bool(track[name + '_valid'])
                value, covariance = track[name], track[name + '_covariance']
                member[name] = value.copy() if observed and valid else None
                member[name + '_covariance'] = covariance.copy() if observed and valid else None
                member[name + '_valid'] = bool(observed and valid)
                member[name + '_time_s'] = track[name + '_time_s'] if observed and valid else None
                member['last_observed_' + name] = value.copy() if valid else None
                member['last_observed_' + name + '_covariance'] = covariance.copy() if valid else None
                member['last_observed_' + name + '_valid'] = valid
                member['last_observed_' + name + '_time_s'] = track[name + '_time_s'] if valid else None
            members.append(member)
        return members

    def _state(self, time, events=(), forecast=False, members=None):
        members = self._snapshot(time) if members is None else members
        group, lomo = group_and_lomo(members, self.config)
        for member in members:
            member['lomo_state'] = lomo[member['world_track_id']]
            valid_position = bool(member['valid'] and group['valid'])
            valid_velocity = bool(valid_position and group['velocity_valid'] and member['velocity_valid'])
            member['relative_position'] = member['position_3d'] - group['center'] if valid_position else None
            member['relative_velocity'] = member['velocity'] - group['velocity'] if valid_velocity else None
            member['relative_velocity_valid'] = valid_velocity
        return serializable(dict(episode_id=self.episode_id, frame_idx=self.frame_idx, physical_time_s=time,
            coordinate_frame='base_local', group=group, members=members, association_events=list(events),
            forecast=forecast, source_mode=SOURCE_MODE,
            semantics=dict(causal=True, GT_used=False, filtering_enabled=False,
                identity='exact source track_uid; world_track_id is a lifecycle alias, not a new association',
                current_position='unchanged fusion observation; missing identities have no current position',
                current_group='valid current observations only; explicit forecast outputs aggregate forecast positions separately',
                group_to_member='LOMO context only; no position, velocity or acceleration correction',
                shared_camera_error_floor_m=self.config['shared_camera_error_floor_m'],
                reliability='engineering confidence with physical-time decay; not calibrated probability',
                velocity='two latest actual observations / real elapsed time; interval midpoint estimate',
                acceleration='adjacent interval velocities / their midpoint separation',
                forecast='raw constant-velocity baseline from last actual observation; never a new measurement')))

    def step(self, frame):
        if frame.get('coordinate_frame') != 'base_local':
            raise ValueError('World state requires base_local coordinates')
        episode, fid, time = frame['episode_id'], frame['frame_idx'], float(frame['physical_time_s'])
        if not isinstance(episode, str) or not episode:
            raise ValueError('Invalid episode ID')
        if isinstance(fid, bool) or not isinstance(fid, (int, np.integer)) or fid < 0:
            raise ValueError('Invalid frame index')
        if not np.isfinite(time) or time < 0:
            raise ValueError('Invalid physical time')
        if self.episode_id != episode:
            self.reset(episode)
        if self.time is not None and (time <= self.time or fid <= self.frame_idx):
            raise ValueError('Frames and physical time must strictly increase within an episode')
        observations, events = self._observations(frame)
        self._retire(time, events)
        unmatched = set(self.tracks)
        for observation in observations:
            identifier = self.aliases.get(observation['uid'])
            if identifier is None:
                identifier = self.next_id
                self.next_id += 1
                track = dict(source_track_uid=observation['uid'], history=[], observation_count=0)
                self.tracks[identifier] = track
                self.aliases[observation['uid']] = identifier
                event = dict(kind='created', world_track_id=identifier, source_track_uid=observation['uid'])
            else:
                track = self.tracks[identifier]
                unmatched.remove(identifier)
                event = dict(kind='reappeared' if track.get('was_missing') else 'associated',
                    world_track_id=identifier, source_track_uid=observation['uid'],
                    previous_source_track_uid=observation['uid'], method='source_id', source_id_changed=False)
            self._record(track, observation, time)
            events.append(event)
        for identifier in sorted(unmatched):
            track = self.tracks[identifier]
            track.update(was_missing=True, observed=False, detection_uid=None)
            events.append(dict(kind='missing', world_track_id=identifier, source_track_uid=track['source_track_uid'],
                missed_time_s=time - track['last_observed_time']))
        self.time, self.frame_idx = time, int(fid)
        return self._state(time, events)

    def forecast(self, future_times):
        """Explicit baseline; finite differences and history remain unchanged."""
        if self.time is None:
            raise ValueError('Forecast requires at least one observed frame')
        times = [float(time) for time in future_times]
        if any(not np.isfinite(t) or t <= self.time for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError('Forecast times must strictly increase after current physical time')
        outputs = []
        for time in times:
            members = self._snapshot(time)
            for member in members:
                track = self.tracks[member['world_track_id']]
                last = track['history'][-1]
                elapsed = time - last['time']
                velocity_valid = bool(track['velocity_valid'])
                position = last['position'].copy()
                covariance = last['covariance'].copy()
                if velocity_valid:
                    position += elapsed * track['velocity']
                    fraction = elapsed / track['velocity_interval_s']
                    # Position and its finite-difference velocity share the
                    # final measurement; retain that cross term explicitly.
                    covariance = (1 + fraction)**2 * last['covariance'] + fraction**2 * track['history'][-2]['covariance']
                member.update(position_3d=position, position_covariance=covariance,
                    velocity=track['velocity'].copy() if velocity_valid else None,
                    velocity_covariance=track['velocity_covariance'].copy() if velocity_valid else None,
                    velocity_valid=velocity_valid, velocity_time_s=track['velocity_time_s'],
                    acceleration=None, acceleration_covariance=None, acceleration_valid=False, acceleration_time_s=None,
                    valid=True, observed=False, forecast_only=True, source='raw_cv_baseline', detection_uid=None,
                    detection_confidence=None, relation_context=None, forecast_stationary_fallback=not velocity_valid,
                    forecast_origin_age_s=self.time - last['time'], forecast_elapsed_since_observation_s=elapsed,
                    beyond_live_retention=elapsed > self.config['max_missing_s'],
                    forecast_covariance_semantics='independent finite-difference observation-error propagation; no process-noise calibration; stationary fallback does not estimate unknown motion uncertainty')
            state = self._state(time, forecast=True, members=members)
            state.update(forecast_origin_time_s=self.time, forecast_horizon_s=time - self.time,
                forecast_mode='raw_cv_baseline', forecast_only=True, source='raw_cv_baseline')
            outputs.append(state)
        return outputs
