"""Geometric planner checks using small synthetic NED scenes."""
import copy
import json
import math
import unittest

import torch

from WAM.src.planner import GroupObservationPlanner, PlannerConfig, feedback_candidates


def scene(points=None, horizon=3, history=2):
    points = torch.tensor(points if points is not None else [[30., -2., 0.], [30., 2., 0.]], dtype=torch.float64)
    n = len(points)
    identity = torch.eye(3, dtype=torch.float64)[None, None].repeat(1, history, 1, 1)
    return dict(position=points[None, None].repeat(1, history, 1, 1),
                velocity=torch.zeros(1, history, n, 3, dtype=torch.float64),
                member_valid=torch.ones(1, history, n, dtype=torch.bool),
                velocity_valid=torch.ones(1, history, n, dtype=torch.bool),
                boxes=torch.tensor([.5, .5, .03, .03], dtype=torch.float64)[None, None, None].repeat(1, history, n, 1),
                box_valid=torch.ones(1, history, n, dtype=torch.bool),
                visibility=torch.ones(1, history, n, dtype=torch.float64),
                history_valid=torch.ones(1, history, dtype=torch.bool),
                observer_position=torch.zeros(1, history, 3, dtype=torch.float64),
                observer_rotation=identity.clone(), camera_position=torch.zeros(1, history, 3, dtype=torch.float64),
                camera_rotation=identity.clone(), previous_action=torch.zeros(1, history, 4, dtype=torch.float64),
                history_time=torch.arange(history, dtype=torch.float64)[None],
                future_dt=torch.ones(1, horizon, dtype=torch.float64),
                intrinsics=torch.tensor([[50., 50., 50., 50.]], dtype=torch.float64),
                image_size=torch.tensor([[100., 100.]], dtype=torch.float64))


class PlannerTests(unittest.TestCase):
    def test_worst_edge_member_penalizes_approaching_too_close(self):
        inputs = scene([[20., -14., 0.], [20., 14., 0.]], horizon=1)
        candidate = torch.tensor([[[[1., 0., 0., 0.]], [[-1., 0., 0., 0.]]]], dtype=torch.float64)
        result = GroupObservationPlanner().plan(inputs, candidate)
        self.assertEqual(int(result['selected_index'][0]), 1)
        self.assertLess(float(result['worst_member_margin'][0, 0, 0]), float(result['worst_member_margin'][0, 1, 0]))
        self.assertGreater(float(result['cost_components']['fov'][0, 0]), float(result['cost_components']['fov'][0, 1]))

    def test_body_camera_offset_rotates_with_body(self):
        inputs = scene(horizon=1)
        inputs['camera_position'][..., 1] = 2.
        candidate = torch.tensor([[[[5., 0., 0., 10.]]]], dtype=torch.float64)
        result = GroupObservationPlanner().plan(inputs, candidate)
        a = math.radians(10.)
        expected = torch.tensor([5. - 2. * math.sin(a), 2. * math.cos(a), 0.], dtype=torch.float64)
        torch.testing.assert_close(result['observer_positions'][0, 0, 0], torch.tensor([5., 0., 0.], dtype=torch.float64))
        torch.testing.assert_close(result['camera_positions'][0, 0, 0], expected)
        self.assertFalse(torch.allclose(result['camera_positions'], result['observer_positions']))

    def test_camera_mount_rotation_is_preserved(self):
        inputs = scene(horizon=1)
        mount = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=torch.float64)
        inputs['camera_rotation'][:] = mount
        candidate = torch.tensor([[[[1., 0., 0., 0.]]]], dtype=torch.float64)
        result = GroupObservationPlanner().plan(inputs, candidate)
        torch.testing.assert_close(result['camera_rotations'][0, 0, 0], mount)

    def test_yaw_accumulates_and_next_translation_uses_updated_body_axes(self):
        inputs = scene(horizon=3)
        candidate = torch.tensor([[[[1., 0., 0., 90.]] * 3]], dtype=torch.float64)
        result = GroupObservationPlanner().plan(inputs, candidate)
        expected = torch.tensor([sum(5. * math.cos(math.radians(x)) for x in [0, 10, 20]),
                                 sum(5. * math.sin(math.radians(x)) for x in [0, 10, 20]), 0.], dtype=torch.float64)
        torch.testing.assert_close(result['observer_positions'][0, 0, -1], expected)
        forward = result['camera_rotations'][0, 0, -1, :, 0]
        torch.testing.assert_close(forward, torch.tensor([math.cos(math.pi / 6), .5, 0.], dtype=torch.float64))

    def test_physical_dt_controls_fixed_speed_and_yaw_limit(self):
        inputs = scene(horizon=2)
        inputs['future_dt'][0] = torch.tensor([.5, 2.], dtype=torch.float64)
        candidate = torch.tensor([[[[9., 12., 3., 70.], [2., 1., 0., -70.]]]], dtype=torch.float64)
        result = GroupObservationPlanner().plan(inputs, candidate)
        normalized = result['candidate_actions'][0, 0]
        torch.testing.assert_close(torch.linalg.vector_norm(normalized[:, :3], dim=-1), torch.tensor([2.5, 10.], dtype=torch.float64))
        torch.testing.assert_close(normalized[:, 3], torch.tensor([5., -20.], dtype=torch.float64))
        torch.testing.assert_close(result['actions'][0], normalized)
        torch.testing.assert_close(result['first_action'][0], normalized[0])

    def test_member_permutation_and_visibility_do_not_remove_goal_members(self):
        inputs = scene([[25., -9., 1.], [31., 4., -1.], [30., 10., 3.]])
        candidate = feedback_candidates(inputs, 3)
        original = GroupObservationPlanner().plan(inputs, candidate)
        permuted = copy.deepcopy(inputs)
        for key in ('position', 'velocity', 'member_valid', 'velocity_valid', 'boxes', 'box_valid', 'visibility'):
            permuted[key] = inputs[key][:, :, [2, 0, 1]].clone()
        permuted['visibility'].zero_()
        result = GroupObservationPlanner().plan(permuted, candidate)
        torch.testing.assert_close(result['scores'], original['scores'])
        torch.testing.assert_close(result['actions'], original['actions'])
        self.assertEqual(result['metrics'][0]['valid_member_count'], 3)

    def test_never_reads_future_labels_or_changes_history(self):
        inputs = scene()
        saved = copy.deepcopy(inputs)
        candidate = feedback_candidates(inputs, 3)
        expected = GroupObservationPlanner().plan(inputs, candidate)

        class NoLabels(dict):
            def __getitem__(self, key):
                if key in ('labels', 'future_position', 'future_member_valid'):
                    raise AssertionError('Planner accessed future supervision')
                return super().__getitem__(key)

        protected = NoLabels(inputs, labels=object(), future_position=object())
        actual = GroupObservationPlanner().plan(protected, candidate)
        torch.testing.assert_close(actual['scores'], expected['scores'])
        for key in saved:
            torch.testing.assert_close(inputs[key], saved[key])
        json.dumps(actual['metrics'], allow_nan=False)

    def test_feedback_is_nonstationary_batched_and_all_normalized(self):
        inputs = scene(horizon=4)
        inputs = {key: value.repeat((2,) + (1,) * (value.ndim - 1)) for key, value in inputs.items()}
        inputs['observer_position'][1, :, 2] = 5.
        inputs['camera_position'][1, :, 2] = 5.
        candidates = feedback_candidates(inputs, 4)
        self.assertEqual(tuple(candidates.shape), (2, 7, 4, 4))
        result = GroupObservationPlanner().plan(inputs, candidates)
        torch.testing.assert_close(torch.linalg.vector_norm(result['candidate_actions'][..., :3], dim=-1), torch.full((2, 7, 4), 5., dtype=torch.float64))
        self.assertTrue(torch.isfinite(result['scores']).all())
        self.assertEqual(tuple(result['actions'].shape), (2, 4, 4))

    def test_latest_real_frame_is_used_with_padding(self):
        inputs = scene(history=3, horizon=1)
        inputs['history_valid'][0, -1] = False
        for key in ('position', 'observer_position', 'camera_position', 'observer_rotation', 'camera_rotation', 'history_time'):
            inputs[key][0, -1] = float('nan')
        result = GroupObservationPlanner().plan(inputs, torch.tensor([[[[1., 0., 0., 0.]]]]))
        self.assertTrue(torch.isfinite(result['scores']).all())
        self.assertAlmostEqual(result['metrics'][0]['target_distance_m'], 30.)

    def test_no_members_zero_direction_and_bad_time_are_explicit_errors(self):
        inputs = scene(horizon=1)
        candidate = torch.tensor([[[[1., 0., 0., 0.]]]])
        inputs['member_valid'].zero_()
        with self.assertRaisesRegex(ValueError, 'No valid current members'):
            GroupObservationPlanner().plan(inputs, candidate)
        with self.assertRaisesRegex(ValueError, 'nonzero translation'):
            GroupObservationPlanner().plan(scene(horizon=1), torch.zeros_like(candidate))
        inputs = scene(horizon=1)
        inputs['future_dt'].zero_()
        with self.assertRaisesRegex(ValueError, 'intervals must be positive'):
            GroupObservationPlanner().plan(inputs, candidate)

    def test_default_target_distance_is_scene_distance(self):
        inputs = scene([[80., 0., 0.]], horizon=1)
        result = GroupObservationPlanner().plan(inputs, torch.tensor([[[[1., 0., 0., 0.]]]]))
        self.assertEqual(result['metrics'][0]['target_distance_m'], 80.)
        configured = GroupObservationPlanner(PlannerConfig(target_distance_m=45.)).plan(inputs, torch.tensor([[[[1., 0., 0., 0.]]]]))
        self.assertEqual(configured['metrics'][0]['target_distance_m'], 45.)


if __name__ == '__main__':
    unittest.main()
