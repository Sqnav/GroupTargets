"""Synthetic checks for the observation/forecast boundary; no dataset jobs."""
import copy
import unittest

import numpy as np

from world_model.src.tracker import HierarchicalTracker, validated_config


def observation(uid, position, index=0, covariance=None):
    return dict(track_uid=uid, track_id=int(uid[-1]),
                detection_uid=f'{uid}:{index}', localization_valid=True,
                confidence=.95, position_3d=list(position),
                position_covariance=(np.eye(3) if covariance is None else covariance).tolist())


def frame(index, time, *members):
    return dict(episode_id='episode_000001', frame_idx=index,
                physical_time_s=float(time), coordinate_frame='base_local',
                split='train', members=list(members))


class RawObservationTests(unittest.TestCase):
    def test_positions_covariance_and_source_ids_are_not_filtered_or_gated(self):
        tracker = HierarchicalTracker()
        first = tracker.step(frame(0, 0., observation('uav1', [10., 20., 30.])))
        identity = first['members'][0]['world_track_id']
        # A large noisy jump used to trigger smoothing or positional reassignment.
        covariance = np.array([[4., .125, 0.], [.125, 9., .25], [0., .25, 16.]])
        raw = observation('uav1', [1000.125, -250.5, 15.75], 1, covariance)
        before = copy.deepcopy(raw)
        current = tracker.step(frame(1, .5, raw))
        member = current['members'][0]
        self.assertEqual(len(current['members']), 1)
        self.assertEqual(member['world_track_id'], identity)
        self.assertEqual(member['source_track_uid'], 'uav1')
        np.testing.assert_array_equal(member['position_3d'], raw['position_3d'])
        np.testing.assert_array_equal(member['position_covariance'], covariance)
        self.assertEqual(raw, before)
        self.assertTrue(member['observed'] and member['valid'])

    def test_physical_time_derivatives_use_only_real_observations(self):
        tracker = HierarchicalTracker()
        first = tracker.step(frame(0, 0., observation('uav1', [0., 0., 0.])))['members'][0]
        self.assertFalse(first['velocity_valid'])
        self.assertFalse(first['acceleration_valid'])
        second = tracker.step(frame(1, 2., observation('uav1', [2., 0., 0.], 1)))['members'][0]
        np.testing.assert_allclose(second['velocity'], [1., 0., 0.])
        self.assertFalse(second['acceleration_valid'])
        tracker.step(frame(2, 3.))  # Missing frames must not become observations.
        third = tracker.step(frame(3, 5., observation('uav1', [14., 0., 0.], 3)))['members'][0]
        np.testing.assert_allclose(third['velocity'], [4., 0., 0.])
        # Interval velocities are centered at t=1 and t=3.5, hence dt=2.5.
        np.testing.assert_allclose(third['acceleration'], [1.2, 0., 0.])
        self.assertTrue(third['acceleration_valid'])
        self.assertEqual(third['observation_count'], 3)

    def test_missing_member_keeps_identity_but_not_a_current_measurement(self):
        tracker = HierarchicalTracker({'max_missing_s': 5.})
        first = tracker.step(frame(0, 0., observation('uav1', [0., 0., 0.]),
                                   observation('uav2', [20., 0., 0.])))
        identity = next(m['world_track_id'] for m in first['members'] if m['source_track_uid'] == 'uav1')
        state = tracker.step(frame(1, 1., observation('uav2', [22., 0., 0.], 1)))
        missing = next(m for m in state['members'] if m['source_track_uid'] == 'uav1')
        self.assertTrue(missing['track_alive'])
        self.assertFalse(missing['valid'] or missing['observed'])
        self.assertFalse(missing['velocity_valid'] or missing['acceleration_valid'])
        for key in ('position_3d', 'position_covariance', 'velocity', 'acceleration',
                    'relative_position', 'relative_velocity'):
            self.assertIsNone(missing[key], key)
        np.testing.assert_array_equal(missing['last_observed_position'], [0., 0., 0.])
        self.assertEqual(state['group']['member_count'], 1)
        np.testing.assert_allclose(state['group']['center'], [22., 0., 0.])
        active = next(m for m in state['members'] if m['observed'])
        self.assertFalse(active['lomo_state']['valid'])
        resumed = tracker.step(frame(2, 2., observation('uav1', [6., 0., 0.], 2)))
        returned = next(m for m in resumed['members'] if m['observed'])
        self.assertEqual(returned['world_track_id'], identity)
        np.testing.assert_allclose(returned['velocity'], [3., 0., 0.])

    def test_missing_lifecycle_expires_without_creating_observations(self):
        tracker = HierarchicalTracker({'max_missing_s': 5.})
        tracker.step(frame(0, 0., observation('uav1', [10., 0., 0.])))
        boundary = tracker.step(frame(1, 5.))
        self.assertEqual(len(boundary['members']), 1)
        self.assertFalse(boundary['group']['valid'])
        expired = tracker.step(frame(2, 5.01))
        self.assertEqual(expired['members'], [])

    def test_raw_cv_is_explicit_prediction_and_forecast_does_not_mutate_history(self):
        tracker, control = HierarchicalTracker(), HierarchicalTracker()
        history = [frame(0, 0., observation('uav1', [10., 0., 0.])),
                   frame(1, 2., observation('uav1', [14., 0., 0.], 1)), frame(2, 3.)]
        for item in history:
            current = tracker.step(item)
            control.step(copy.deepcopy(item))
        frozen = copy.deepcopy(current)
        forecasts = tracker.forecast([4., 5.])
        for state, expected in zip(forecasts, [18., 20.]):
            member = state['members'][0]
            np.testing.assert_allclose(member['position_3d'], [expected, 0., 0.])
            self.assertFalse(member['observed'])
            self.assertTrue(member['forecast_only'])
            self.assertEqual(member['source'], 'raw_cv_baseline')
        self.assertEqual(current, frozen)
        self.assertEqual(tracker.forecast([4., 5.]), forecasts)
        next_frame = frame(3, 4., observation('uav1', [17., 0., 0.], 3))
        self.assertEqual(tracker.step(next_frame), control.step(next_frame))

    def test_legacy_filter_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            validated_config({'association_mahalanobis_gate': 9.})


if __name__ == '__main__':
    unittest.main()
