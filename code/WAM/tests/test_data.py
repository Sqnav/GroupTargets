"""Causality, frame conventions and native-data contract checks."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from WAM.src.data import GTDataset, build_gt_inputs, collate_samples
from WAM.src.geometry import action_to_pose, camera_pose, pose_to_action, project_points, rotation_wxyz


def _quaternion(pitch=0., yaw=0.):
    pitch, yaw = np.deg2rad([pitch, yaw])/2.
    return [float(np.cos(yaw)*np.cos(pitch)), float(-np.sin(yaw)*np.sin(pitch)),
            float(np.cos(yaw)*np.sin(pitch)), float(np.sin(yaw)*np.cos(pitch))]


class GTDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.meta = dict(frame_interval_s=1., resolution=[80, 40], fov_deg=90., camera_offset_body_m=[.46, 0., 0.])
        self.rows = []
        for t in range(6):
            ids = ["a", "b"] if t % 2 == 0 else ["b", "a"]
            members = {"a": [10.+t, 1., -3.], "b": [12.+2*t, -2., -3.]}
            boxes = {"a": [10., 8., 8., 4.], "b": [25., 8., 6., 4.]}
            q = _quaternion(20., 10.*t)
            p = np.array([3.*t, float(t), -5.])
            cp, _ = camera_pose(p, rotation_wxyz(q))
            self.rows.append(dict(frame_idx=t, observer=dict(position_ned=p.tolist(), orientation_wxyz=q),
                                  camera=dict(camera_position_ned=cp.tolist(), camera_orientation_wxyz=q),
                                  group=dict(ids=ids, positions_ned=[members[i] for i in ids],
                                             bboxes_xywh=[boxes[i] for i in ids], target_visible_pixels=[50, 30]),
                                  rgb_path=f"rgb/frame_{t:05d}.png", action=None, realized_action=None))
        for source, destination in zip(self.rows, self.rows[1:]):
            action = pose_to_action(np.array(source["observer"]["position_ned"]), rotation_wxyz(source["observer"]["orientation_wxyz"]),
                                    np.array(destination["observer"]["position_ned"]), rotation_wxyz(destination["observer"]["orientation_wxyz"]))
            source["realized_action"] = dict(delta_body_m=action[:3].tolist(), delta_yaw_deg=float(action[3]))
        self.split = self.root/"split.json"
        self.split.write_text(json.dumps(dict(splits=dict(train=["episode_000001", "episode_000002"], validation=[]))))
        self._write("episode_000001", self.rows)
        fewer = copy.deepcopy(self.rows)
        for row in fewer:
            i = row["group"]["ids"].index("a")
            row["group"] = {key: [value[i]] for key, value in row["group"].items()}
        self._write("episode_000002", fewer)

    def tearDown(self):
        self.temporary.cleanup()

    def _write(self, episode, rows):
        path = self.root/episode
        (path/"rgb").mkdir(parents=True, exist_ok=True)
        (path/"metadata.json").write_text(json.dumps(self.meta))
        (path/"frames.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
        for row in rows:
            Image.new("RGB", (80, 40), (row["frame_idx"]*20, 60, 90)).save(path/f"rgb/frame_{row['frame_idx']:05d}.png")

    def _dataset(self, **kwargs):
        options = dict(history_frames=3, horizon=2, image_size=8, episodes=[1], load_rgb=False)
        options.update(kwargs)
        return GTDataset(self.root, self.split, **options)

    def test_first_origin_padding_terminal_and_action_alignment(self):
        dataset = self._dataset()
        self.assertEqual(len(dataset), 4)
        sample = dataset[0]
        self.assertEqual(sample["metadata"]["origin_frame_idx"], 0)
        self.assertEqual(sample["inputs"]["history_valid"].tolist(), [False, False, True])
        self.assertFalse(sample["inputs"]["velocity_valid"].any())
        self.assertFalse(sample["inputs"]["previous_action_valid"].any())
        np.testing.assert_allclose(sample["labels"]["actions"][0], self.rows[0]["realized_action"]["delta_body_m"]+[10.], atol=1e-5)
        self.assertEqual(dataset[-1]["metadata"]["future_frame_indices"], [4, 5])
        self.assertTrue(dataset[-1]["labels"]["action_valid"].all())

    def test_reorder_backward_velocity_and_previous_action(self):
        sample = self._dataset()[1]
        self.assertEqual(sample["metadata"]["member_ids"], ["a", "b"])
        np.testing.assert_allclose(sample["inputs"]["position"][-1, 0], [11., 1., -3.])
        np.testing.assert_allclose(sample["inputs"]["velocity"][-1], [[1., 0., 0.], [2., 0., 0.]])
        self.assertTrue(sample["inputs"]["previous_action_valid"][-1])
        np.testing.assert_allclose(sample["inputs"]["previous_action"][-1], self._dataset()[0]["labels"]["actions"][0])
        np.testing.assert_allclose(sample["labels"]["future_position"][0, 0], [12., 1., -3.])
        np.testing.assert_allclose(sample["inputs"]["boxes"][-1, 0], [14/80, 10/40, 8/80, 4/40])

    def test_future_gt_and_future_ids_cannot_change_inputs(self):
        original = self._dataset(load_rgb=True)[1]
        changed = copy.deepcopy(self.rows)
        for row in changed[2:]:
            row["group"]["positions_ned"] = [[900.+row["frame_idx"], 100., -50.] for _ in row["group"]["ids"]]
            row["group"]["ids"].append("future_only")
            row["group"]["positions_ned"].append([1., 2., 3.])
            row["group"]["bboxes_xywh"].append([1., 2., 3., 4.])
            row["group"]["target_visible_pixels"].append(20)
        self._write("episode_000001", changed)
        after = self._dataset(load_rgb=True)[1]
        self.assertEqual(original["metadata"]["member_ids"], after["metadata"]["member_ids"])
        for key in original["inputs"]:
            torch.testing.assert_close(original["inputs"][key], after["inputs"][key], rtol=0, atol=0)
        self.assertFalse(torch.equal(original["labels"]["future_position"], after["labels"]["future_position"]))

    def test_builder_requires_only_past_and_matches_dataset(self):
        inputs, ids = build_gt_inputs(self.rows[:2], self.meta, 3, 2, 8)
        sample = self._dataset()[1]
        self.assertEqual(ids, sample["metadata"]["member_ids"])
        for key in inputs:
            torch.testing.assert_close(inputs[key], sample["inputs"][key])
        self.assertEqual(inputs["future_dt"].tolist(), [1., 1.])
        self.assertEqual(inputs["history_time"].tolist(), [0., 0., 1.])

    def test_missing_member_gt_and_collation_padding(self):
        changed = copy.deepcopy(self.rows)
        changed[1]["group"]["positions_ned"][1] = None
        self._write("episode_000001", changed)
        first = self._dataset()[1]
        self.assertFalse(first["inputs"]["member_valid"][-1, 0])
        self.assertFalse(first["inputs"]["velocity_valid"][-1, 0])
        second = self._dataset(episodes=[2])[1]
        batch = collate_samples([first, second])
        self.assertEqual(tuple(batch["inputs"]["position"].shape), (2, 3, 2, 3))
        self.assertFalse(batch["inputs"]["member_valid"][1, :, 1].any())
        self.assertFalse(batch["labels"]["future_valid"][1, :, 1].any())

    def test_rgb_shape_and_future_labels(self):
        sample = self._dataset(load_rgb=True)[0]
        self.assertEqual(tuple(sample["inputs"]["rgb_current"].shape), (3, 8, 8))
        self.assertEqual(tuple(sample["labels"]["rgb_future"].shape), (2, 3, 8, 8))
        self.assertAlmostEqual(float(sample["labels"]["rgb_future"][0, 0, 0, 0]), 20/255., places=6)

    def test_path_escape_and_outside_split_rejected(self):
        self.rows[0]["rgb_path"] = "../../outside.png"
        self._write("episode_000001", self.rows)
        with self.assertRaisesRegex(ValueError, "escapes data root"):
            self._dataset(load_rgb=True)[0]
        with self.assertRaisesRegex(ValueError, "outside train"):
            self._dataset(episodes=[999])
        self.split.write_text(json.dumps(dict(splits=dict(train=["../escape"]))))
        with self.assertRaisesRegex(ValueError, "Invalid episode"):
            self._dataset(episodes=None)

    def test_recorded_action_inconsistency_rejected(self):
        self.rows[0]["realized_action"]["delta_body_m"] = [999., 0., 0.]
        self._write("episode_000001", self.rows)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self._dataset()[0]

    def test_cross_split_overlap_rejected(self):
        self.split.write_text(json.dumps(dict(splits=dict(train=["episode_000001"], validation=["episode_000001"]))))
        with self.assertRaisesRegex(ValueError, "overlaps splits"):
            self._dataset()

    def test_declared_coordinate_frames_must_be_compatible(self):
        for field, value, message in (("world_frame", "camera coordinates", "NED metres"),
                                       ("world_frame", "NED centimetres", "NED metres"),
                                       ("action_frame", "world NED displacement", "source observer body")):
            metadata = {**self.meta, field: value}
            with self.assertRaisesRegex(ValueError, message):
                build_gt_inputs(self.rows[:1], metadata)
        inputs, _ = build_gt_inputs(self.rows[:1], {**self.meta, "world_frame": "AirSim global NED metres",
                                                 "action_frame": "full observer body at source frame (forward,right,down)"})
        self.assertTrue(inputs["history_valid"][-1])


class GeometryTests(unittest.TestCase):
    def test_pitched_source_translation_and_yaw_keep_pitch(self):
        r = rotation_wxyz(_quaternion(25., 170.))
        source = np.array([40., -12., -8.])
        destination = source+np.array([5., 0., 0.])
        next_r = rotation_wxyz(_quaternion(25., -175.))
        action = pose_to_action(source, r, destination, next_r)
        self.assertGreater(abs(action[2]), .1)
        self.assertAlmostEqual(action[3], 15.)
        p, actual_r = action_to_pose(source, r, action)
        np.testing.assert_allclose(p, destination, atol=1e-12)
        np.testing.assert_allclose(actual_r, next_r, atol=1e-12)
        # Translation must use source orientation, never the post-action yaw.
        translated, _ = action_to_pose(source, r, [5., 0., 0., 90.])
        np.testing.assert_allclose(translated-source, r@np.array([5., 0., 0.]))

    def test_torch_geometry_gradients_projection_and_camera_mount(self):
        action = torch.tensor([[3., 1., 0., 10.]], requires_grad=True)
        position, rotation = action_to_pose(torch.zeros(1, 3), torch.eye(3)[None], action)
        camera, _ = camera_pose(position, rotation)
        self.assertEqual(tuple(camera.shape), (1, 3))
        position.sum().backward()
        torch.testing.assert_close(action.grad[0, :3], torch.ones(3))
        uv, depth, valid = project_points(torch.tensor([[[10., 1., -2.], [-1., 0., 0.]]]),
                                         torch.zeros(1, 3), torch.eye(3)[None], torch.tensor([[40., 40., 40., 20.]]))
        torch.testing.assert_close(uv[0, 0], torch.tensor([44., 12.]))
        self.assertEqual(valid.tolist(), [[True, False]])
        self.assertEqual(depth[0, 0], 10.)


if __name__ == "__main__":
    unittest.main()
