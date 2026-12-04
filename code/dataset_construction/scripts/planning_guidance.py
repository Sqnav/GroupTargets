"""Replayable route proposals from completed fixed-station search failures."""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROUTE_GUIDANCE_VERSION = 'cause_aware_oblique_routes_v10'
ATTEMPT_CHECKPOINT_VERSION = 'planning_attempt_state_v1'


def checkpoint_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',', ':'),allow_nan=False).encode()).hexdigest()


def checked_attempt_checkpoint(value, *, archived_guidance_version=None):
    """Check integrity; archived versions are evidence only, never resumable state."""
    if archived_guidance_version not in (None, ROUTE_GUIDANCE_VERSION, 'random_station_routes_v9'):
        raise ValueError('Unsupported archived route-guidance version')
    required={'format_version','contract_sha256','state_sha256','seed','next_attempt',
              'candidate_offset','scenario_spec','rng_state','rejection_counts',
              'route_guidance_state','station_routes_state'}
    if not isinstance(value,dict) or set(value)!=required or value.get('format_version')!=ATTEMPT_CHECKPOINT_VERSION:
        raise ValueError('Missing or incompatible attempt-level planning checkpoint; preserve prior search')
    payload={key:item for key,item in value.items() if key!='state_sha256'}
    if value['state_sha256']!=checkpoint_digest(payload):raise ValueError('Planning checkpoint checksum mismatch')
    for key in ('seed','next_attempt','candidate_offset'):
        if type(value[key]) is not int or value[key]<0:raise ValueError('Invalid planning checkpoint '+key)
    counts=value['rejection_counts']
    if (not isinstance(counts,dict) or any(not isinstance(key,str) or type(n) is not int or n<0 for key,n in counts.items())
        or sum(counts.values())!=value['next_attempt'] or value['candidate_offset']>value['next_attempt']):
        raise ValueError('Planning checkpoint attempt/rejection counts disagree')
    for key in ('scenario_spec','rng_state'):
        if not isinstance(value[key],dict):raise ValueError('Invalid planning checkpoint '+key)
    if not isinstance(value['contract_sha256'],str) or len(value['contract_sha256'])!=64:
        raise ValueError('Invalid planning checkpoint contract')
    guide=value['route_guidance_state']
    if guide is not None:
        if not isinstance(guide,dict) or guide.get('applied')!=value['candidate_offset'] or guide.get('seed')!=value['seed']:
            raise ValueError('Planning checkpoint guidance cursor mismatch')
        _checked_history(guide.get('history'),value['seed'],value['candidate_offset'],
                         archived_version=archived_guidance_version)
    elif value['candidate_offset']:
        raise ValueError('Planning checkpoint lost its route guidance')
    controller=value['station_routes_state']
    if controller is not None and (not isinstance(controller,dict) or
        controller.get('dynamic',{}).get('attempt')!=value['next_attempt']-1):
        raise ValueError('Planning checkpoint controller attempt mismatch')
    return copy.deepcopy(value)


def load_attempt_checkpoint(path):
    report=json.loads(Path(path).read_text())
    if not isinstance(report,dict):raise ValueError('Invalid planning report')
    value=checked_attempt_checkpoint(report.get('planning_checkpoint'))
    if report.get('seed')!=value['seed']:raise ValueError('Planning report/checkpoint seed mismatch')
    return value


def _fingerprint(plan):
    value = dict(spec=plan['metadata']['scenario_spec'], frames=[
        [frame['group_positions_ned'], frame['observer_reference_ned']]
        for frame in plan['frames']])
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _observer_failure_counts(report):
    """Use measured mixed-FFT failures, never a generic search error label."""
    counts = dict(failed=0, position_unmatched=0, other_or_unknown=0)
    trials = report.get('observer_trials', [])
    if not isinstance(trials, list):
        return counts
    for trial in trials:
        if isinstance(trial, dict) and trial.get('passed') is True:
            continue
        counts['failed'] += 1
        reasons = trial.get('failure_reasons') if isinstance(trial, dict) else None
        checked = trial.get('frames_checked') if isinstance(trial, dict) else None
        if (isinstance(reasons, list) and reasons == ['observer_physical_position_unmatched']
                and type(checked) is int and checked > 0 and trial.get('passed') is False):
            counts['position_unmatched'] += 1
        else:
            counts['other_or_unknown'] += 1
    return counts


def _checked_history(value, seed, offset=None, *, archived_version=None):
    version = ROUTE_GUIDANCE_VERSION if archived_version is None else archived_version
    if version not in (ROUTE_GUIDANCE_VERSION, 'random_station_routes_v9'):
        raise ValueError('Unsupported archived route-guidance version')
    if isinstance(value, list):
        value = dict(version=version, seed=seed, decisions=value)
    if (not isinstance(value, dict) or value.get('version') != version
            or value.get('seed') != seed or not isinstance(value.get('decisions'), list)):
        raise ValueError('Route-guidance history version/seed does not match this search')
    decisions = value['decisions']
    if offset is not None and len(decisions) != offset:
        raise ValueError('Nonzero candidate cursor requires complete matching route-guidance history')
    for index, decision in enumerate(decisions, 1):
        if (not isinstance(decision, dict) or decision.get('version') != version
                or decision.get('seed') != seed or decision.get('candidate_index') != index
                or not isinstance(decision.get('plan_sha256'), str)):
            raise ValueError('Route-guidance decisions must be contiguous and match the search seed')
        for key in ('start_xy_planner',):
            vector = np.asarray(decision.get(key), dtype=float)
            if vector.shape != (2,) or not np.isfinite(vector).all():
                raise ValueError('Invalid route-guidance ' + key)
        for key in ('center_height_m', 'motion_heading_rad'):
            if not isinstance(decision.get(key), (int, float)) or not math.isfinite(decision[key]):
                raise ValueError('Invalid route-guidance ' + key)
        radius = decision.get('turn_radius_m')
        if radius is not None and (not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius < 500.):
            raise ValueError('Invalid route-guidance turn radius')
        if (not isinstance(decision.get('failure_frames'), list)
                or any(type(frame) is not int or frame < 0 for frame in decision['failure_frames'])):
            raise ValueError('Invalid route-guidance failure frames')
        # v9 predates the v10 cause/angle fields. This path is used only to
        # authenticate immutable rejected-generation evidence, not replay it.
        if version == 'random_station_routes_v9':
            continue
        reason = decision.get('feedback_reason')
        if reason not in ('observer_physical_position_unmatched_dominant',
                          'group_spectrum_or_other_failure', 'legacy_station_first_group_side_look',
                          'no_legal_station_feedback'):
            raise ValueError('Invalid route-guidance feedback reason')
        counts = decision.get('feedback_observer_trial_counts')
        if (not isinstance(counts, dict) or set(counts) != {'failed', 'position_unmatched', 'other_or_unknown'}
                or any(type(n) is not int or n < 0 for n in counts.values())
                or counts['failed'] != counts['position_unmatched'] + counts['other_or_unknown']):
            raise ValueError('Invalid route-guidance observer failure counts')
        angle = decision.get('feedback_selected_oblique_angle_deg')
        if reason == 'observer_physical_position_unmatched_dominant':
            if (type(angle) not in (int, float) or angle not in (30., 45., 60.)
                    or angle != (30., 45., 60.)[(index - 1) % 3]
                    or counts['position_unmatched'] < 2
                    or 3 * counts['position_unmatched'] < 2 * counts['failed']):
                raise ValueError('Invalid route-guidance oblique feedback evidence')
        elif angle is not None:
            raise ValueError('Unexpected route-guidance oblique angle')
    return copy.deepcopy(value)


def load_history(path, seed, offset):
    value = json.loads(Path(path).read_text()) if path is not None else []
    return _checked_history(value, int(seed), offset)


def collect_history(folder, seed, offset):
    """Read committed rejection decisions; never rewrite historical reports."""
    found = {}
    for path in sorted(Path(folder).glob('joint_round_*.json')):
        report = json.loads(path.read_text())
        if report.get('seed') != seed:
            continue
        for rejection in report.get('rejections', []):
            index = rejection.get('candidate_index')
            if type(index) is not int or not 1 <= index <= offset:
                continue
            decision = rejection.get('route_guidance')
            if decision is None:
                continue
            if index in found and found[index] != decision:
                raise ValueError('Conflicting route-guidance history at candidate ' + str(index))
            found[index] = decision
    if set(found) != set(range(1, offset + 1)):
        raise ValueError('Previous candidate cursor has no complete replayable route-guidance history; preserve and restart explicitly')
    return _checked_history(dict(version=ROUTE_GUIDANCE_VERSION, seed=seed,
                                 decisions=[found[index] for index in range(1, offset + 1)]), seed, offset)


class RouteGuidance:
    def __init__(self, seed, history=None):
        self.seed = int(seed)
        self.history = _checked_history([] if history is None else history, self.seed)['decisions']
        self.applied = 0
        self.station_routes = None

    def require_offset(self, offset, resuming=False):
        _checked_history(self.export_history(), self.seed, offset)
        if self.applied != (offset if resuming else 0):
            raise ValueError('A route-guidance instance may only drive one generate call')

    def export_history(self):
        return dict(version=ROUTE_GUIDANCE_VERSION, seed=self.seed, decisions=copy.deepcopy(self.history))

    def export_state(self):
        if self.applied!=len(self.history):raise ValueError('Cannot checkpoint partially replayed guidance')
        return dict(format_version='route_guidance_state_v1',seed=self.seed,
                    history=self.export_history(),applied=self.applied)

    def restore_state(self,state):
        if (not isinstance(state,dict) or set(state)!={'format_version','seed','history','applied'} or
            state['format_version']!='route_guidance_state_v1' or state['seed']!=self.seed or
            type(state['applied']) is not int or state['applied']<0):
            raise ValueError('Invalid route-guidance checkpoint')
        history=_checked_history(state['history'],self.seed,state['applied'])['decisions']
        if self.history and self.history!=history:raise ValueError('Checkpoint and supplied feedback history disagree')
        if self.applied:raise ValueError('Cannot restore an active route-guidance instance')
        self.history=history;self.applied=state['applied']

    @property
    def failure_frames(self):
        if self.station_routes is not None:return list(self.station_routes.failure_frames)
        return list(self.history[self.applied - 1]['failure_frames']) if self.applied else []

    def replay(self, index, plan):
        if index != self.applied + 1 or index > len(self.history):
            raise ValueError('Missing route-guidance decision for skipped candidate')
        if self.history[index - 1]['plan_sha256'] != _fingerprint(plan):
            raise ValueError('Replayed geometric candidate changed; refusing incompatible candidate cursor')
        if self.station_routes is not None:
            if self.history[index-1].get('station_first')!=self.station_routes.snapshot():
                raise ValueError('Replayed fixed station changed; refusing incompatible candidate cursor')
            self.station_routes.rejected_route(self.history[index-1]['failure_frames'])
        self.applied = index

    def reject(self, index, plan, report):
        if index != self.applied + 1 or len(self.history) != self.applied:
            raise ValueError('Route-guidance rejection is outside the replayed candidate sequence')
        frames = plan['frames']
        positions = np.asarray([frame['group_positions_ned'] for frame in frames], dtype=float)
        centers = positions.mean(axis=1)
        failed = sorted({int(frame) for frame in (report.get('failed_frames') or [])
                         if type(frame) is int and 0 <= frame < len(frames)})
        anchor = centers[failed[len(failed) // 2] if failed else len(frames) // 2]
        delta = (centers[1] - centers[0]) * [1., -1., -1.]
        heading = math.atan2(delta[1], delta[0])
        best = report.get('best_station', {}) or {}
        site = np.asarray(best.get('position_ned_m', []), dtype=float)
        counts = _observer_failure_counts(report)
        feedback_reason = 'no_legal_station_feedback'
        oblique_angle = None
        if site.shape == (3,) and np.isfinite(site).all():
            radial = (anchor - site) * [1., -1., -1.]
            angle = math.atan2(radial[1], radial[0])
            # The formation's lateral axis is approximately perpendicular to
            # motion. Side-looking expands group range spread, but suppresses
            # the along-motion trailing observer's first-order range offset.
            # Only repeated measured observer misses change this soft proposal;
            # finite samples and coherent phase never establish infeasibility.
            options = (angle - math.pi/2., angle + math.pi/2.)
            feedback_reason = 'group_spectrum_or_other_failure'
            if self.station_routes is not None:
                feedback_reason = 'legacy_station_first_group_side_look'
            elif counts['position_unmatched'] >= 2 and 3 * counts['position_unmatched'] >= 2 * counts['failed']:
                oblique_angle = (30., 45., 60.)[(index - 1) % 3]
                tilt = math.radians(oblique_angle)
                options = tuple(angle + direction + sign * tilt
                                for direction in (0., math.pi) for sign in (-1., 1.))
                feedback_reason = 'observer_physical_position_unmatched_dominant'
            heading = min(options, key=lambda value: abs(math.atan2(math.sin(value-heading), math.cos(value-heading))))
        else:
            site = None
        observer = np.asarray(frames[0]['observer_reference_ned'], dtype=float) * [1., -1., -1.]
        decision = dict(version=ROUTE_GUIDANCE_VERSION, seed=self.seed, candidate_index=index,
                        plan_sha256=_fingerprint(plan), start_xy_planner=observer[:2].tolist(),
                        center_height_m=float(-centers[0, 2]), motion_heading_rad=float(heading),
                        turn_radius_m=plan['metadata'].get('route_parameters', {}).get('turn_radius_m'),
                        failure_frames=failed, station_position_ned_m=site.tolist() if site is not None else None,
                        feedback_reason=feedback_reason, feedback_observer_trial_counts=counts,
                        feedback_selected_oblique_angle_deg=oblique_angle)
        if self.station_routes is not None:
            decision['station_first']=self.station_routes.snapshot()
        _checked_history(dict(version=ROUTE_GUIDANCE_VERSION, seed=self.seed,
                              decisions=self.history + [decision]), self.seed)
        self.history.append(decision)
        self.applied = index
        if self.station_routes is not None:self.station_routes.rejected_route(failed)
        return copy.deepcopy(decision)

    def _proposal(self, attempt):
        if not self.applied or (attempt + self.applied) % 4 == 0:
            return None, None
        if self.station_routes is not None:
            previous=self.history[self.applied-1].get('station_first',{})
            if previous.get('station')!=self.station_routes.site:return None,None
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.applied, int(attempt), 0x524F5554]))
        return self.history[self.applied - 1], rng

    def start_xy(self, attempt, sampled, lower, upper):
        if self.station_routes is not None:
            return self.station_routes.start_xy(attempt,sampled,lower,upper)
        decision, rng = self._proposal(attempt)
        if decision is None:
            return sampled
        scale = (10., 35., 80.)[(attempt + self.applied) % 3]
        proposed = np.asarray(decision['start_xy_planner']) + rng.uniform(-scale, scale, 2)
        proposed=np.clip(proposed, lower, upper)
        if self.station_routes is not None:self.station_routes.last_start=proposed.copy()
        return proposed

    def altitude(self, attempt, sampled, lower, upper):
        if self.station_routes is not None:return self.station_routes.altitude(sampled,lower,upper)
        decision, rng = self._proposal(attempt)
        if decision is None:
            return sampled
        span = upper - lower
        proposed = decision['center_height_m'] + rng.uniform(-.3, .3) * span
        return float(np.clip(proposed, lower + span * 1e-8, upper - span * 1e-8))

    def motion(self, attempt, heading, radius, radius_range):
        if self.station_routes is not None:
            heading,radius=self.station_routes.motion(attempt,heading,radius)
            return heading,float(np.clip(radius,*radius_range))
        decision, rng = self._proposal(attempt)
        if decision is None:
            return heading, radius
        heading = decision['motion_heading_rad'] + float(rng.uniform(-math.pi/6., math.pi/6.))
        if decision['turn_radius_m'] is not None:
            radius = float(np.clip(decision['turn_radius_m'] + rng.uniform(-.15, .15) *
                                   (radius_range[1] - radius_range[0]), *radius_range))
        return float(math.atan2(math.sin(heading), math.cos(heading))), radius

    def turn_sign(self, sampled):
        return self.station_routes.turn_sign(sampled) if self.station_routes is not None else sampled
