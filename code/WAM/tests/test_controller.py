"""The live GT entrypoint must work without any future frame or label file."""
import math
import unittest

import numpy as np
import torch

from WAM.src.controller import GTController, run_closed_loop
from WAM.src.geometry import action_to_pose
from WAM.src.model import GroupWAM, ModelConfig


class Environment:
    def __init__(self, steps=3):
        self.index = 0
        self.steps = steps
        self.position = np.zeros(3)
        self.rotation = np.eye(3)
        self.yaw = 0.
        self.metadata = dict(frame_interval_s=1., resolution=[128, 72], fov_deg=90.,
                             camera_offset_body_m=[.46, 0., 0.])

    def observe(self):
        q = [math.cos(self.yaw/2), 0., 0., math.sin(self.yaw/2)]
        row = dict(frame_idx=self.index,
            observer=dict(position_ned=self.position.tolist(), orientation_wxyz=q),
            camera=dict(camera_position_ned=(self.position + self.rotation @ np.array([.46, 0., 0.])).tolist(),
                        camera_orientation_wxyz=q),
            group=dict(ids=['left', 'right'],
                positions_ned=[[20.+5*self.index, -3., -5.], [20.+5*self.index, 3., -5.]],
                bboxes_xywh=[[40., 20., 5., 5.], [80., 20., 5., 5.]], target_visible_pixels=[25, 25]))
        return row, self.metadata, None

    def step(self, action):
        self.position, self.rotation = action_to_pose(self.position, self.rotation, action)
        self.yaw += np.deg2rad(action[3])
        self.index += 1
        return self.index >= self.steps


class ControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_feedback_loop_uses_new_gt_and_only_executes_first_action(self):
        env = Environment(3)
        records = run_closed_loop(env, GTController(), max_steps=10)
        self.assertEqual([r['frame_idx'] for r in records], [0, 1, 2])
        self.assertTrue(records[-1]['terminated'])
        for record in records:
            self.assertAlmostEqual(np.linalg.norm(record['action'][:3]), 5., places=5)
            self.assertEqual(record['selected_source'], 'gt_cv_feedback')

    def test_learned_observe_needs_only_current_rgb_and_gt(self):
        torch.manual_seed(3)
        model = GroupWAM(ModelConfig(image_size=32, hidden_dim=32,
            video_hidden_dim=48, layers=2, heads=4))
        controller = GTController(model, candidate_count=2, sampling_steps=2)
        env = Environment()
        frame, metadata, _ = env.observe()
        with self.assertRaisesRegex(ValueError, 'freshly rendered'):
            controller.observe(frame, metadata)
        decision = controller.observe(frame, metadata, np.zeros((72, 128, 3), np.uint8))
        self.assertEqual(decision['actions'].shape, (1, 8, 4))
        self.assertEqual(decision['member_ids'], ['left', 'right'])
        self.assertAlmostEqual(float(decision['first_action'][0, :3].norm()), 5., places=5)
        self.assertNotIn('future_position', decision)

    def test_future_payload_is_rejected_and_episode_reset_clears_history(self):
        controller = GTController()
        with self.assertRaisesRegex(ValueError, 'future labels'):
            controller.step({'labels': {}})
        env = Environment()
        frame, metadata, _ = env.observe()
        controller.observe(frame, metadata)
        with self.assertRaisesRegex(ValueError, 'chronological'):
            controller.observe(frame, metadata)
        controller.reset()
        self.assertEqual(controller.observe(frame, metadata)['frame_idx'], 0)


if __name__ == '__main__':
    unittest.main()
