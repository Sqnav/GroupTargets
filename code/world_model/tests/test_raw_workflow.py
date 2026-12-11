"""Small CPU integration fixtures for exports, plots and one optimizer step."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from world_model.scripts import run_state, train_dynamics
from world_model.src.learning import data
from world_model.src.learning.model import HierarchicalDynamicsNetwork, INPUT_CONTRACT, FORECAST_INITIALIZATION
from world_model.src.plotting import render_samples
from world_model.src.tracker import SOURCE_MODE
from world_model.tests.test_raw_observations import frame, observation


def synthetic_episode():
    frames, labels = [], {}
    transform = dict(origin_ned=[0., 0., 0.], basis_columns_in_ned=np.eye(3).tolist())
    for index in range(6):
        time = index * .25
        members = [observation('uav2', [0., 30. + time, 0.], index)]
        if index < 2 or index == 5:
            members.insert(0, observation('uav1', [10. + 2 * time, 0., 0.], index))
        current = frame(index, time, *members)
        current['coordinate_transform'] = copy.deepcopy(transform)
        frames.append(current)
        truth = np.array([[10. + 2 * time + .2, 0., 0.], [0., 30. + time + .1, 0.]])
        labels[index] = dict(ids=[1, 2], physical_time_s=time,
                             positions_base_local=truth.tolist(), center=truth.mean(0).tolist(),
                             detection_uid_to_gt_id={m['detection_uid']: m['track_id'] for m in members},
                             **copy.deepcopy(transform))
    evaluator = SimpleNamespace(labels_for_episode=lambda name: labels,
                                binding={'offline_fixture': True})
    return frames, evaluator


def synthetic_samples():
    frames, evaluator = synthetic_episode()
    config = data._configuration(dict(history_frames=2, train_horizon_frames=1,
                                     rollout_frames=2, forecast_horizons=[1, 2]))
    samples, _ = data._causal_samples(frames, config)
    data._attach_labels(samples, frames, evaluator, config)
    return samples, config, evaluator


class RawWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_raw_state_export_missing_null_and_offline_visualization(self):
        frames, evaluator = synthetic_episode()
        config = dict(tracker={}, history_frames=2, forecast_horizons=[1, 2])
        binding = dict(schema=run_state.SCHEMA, source_mode=SOURCE_MODE, filtering_enabled=False)
        name = frames[0]['episode_id']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'predictions' / name
            result, reused = run_state.process_episode(name, frames, folder, config, binding)
            self.assertFalse(reused)
            self.assertEqual(result['frame_count'], 6)
            states = [json.loads(line) for line in (folder / 'states.jsonl').read_text().splitlines()]
            missing = next(m for m in states[3]['members'] if m['source_track_uid'] == 'uav1')
            self.assertIsNone(missing['position_3d'])
            self.assertFalse(missing['valid'] or missing['observed'])
            self.assertEqual(states[3]['group']['member_count'], 1)
            forecasts = [json.loads(line) for line in (folder / 'forecasts.jsonl').read_text().splitlines()]
            self.assertTrue(all(row['forecast_only'] and row['source'] == 'raw_cv_baseline' for row in forecasts))
            paths = render_samples(root, [name], 3, evaluator)
            self.assertEqual(len(paths), 3)
            self.assertTrue(any('frame_00003.png' in path for path in paths))
            for relative in paths:
                payload = (root / relative).read_bytes()
                self.assertTrue(payload.startswith(b'\x89PNG\r\n\x1a\n'))
                self.assertGreater(len(payload), 10000)
            _, reused = run_state.process_episode(name, frames, folder, config, binding)
            self.assertTrue(reused)

    def test_baseline_and_g2_exclude_alive_member_without_real_window_history(self):
        samples, _, _ = synthetic_samples()
        sample = next(s for s in samples if s['metadata']['origin_frame_idx'] == 3)
        absent = sample['metadata']['origin_source_track_uids'].index('uav1')
        present = sample['metadata']['origin_source_track_uids'].index('uav2')
        self.assertTrue(sample['inputs']['member_alive'][-1, absent])
        self.assertFalse(sample['inputs']['member_valid'][:, absent].any())
        self.assertFalse(sample['baseline']['member_valid'][:, absent].any())
        self.assertFalse(sample['labels']['member_valid'][:, absent].any())
        self.assertEqual(sample['metadata']['origin_tracks_without_real_history'], 1)
        np.testing.assert_allclose(sample['baseline']['group_center'], sample['baseline']['position'][:, present])
        np.testing.assert_allclose(sample['baseline']['relative_position'][:, present], 0.)
        batch = data.collate_sequences([sample])
        with torch.no_grad():
            prediction = HierarchicalDynamicsNetwork({'hidden_dim': 16})(batch['inputs'])
        mask = train_dynamics.paired_mask(prediction, batch['labels'], batch['baseline'])
        self.assertFalse(mask[0, :, absent].any())
        self.assertTrue(mask[0, :, present].all())
        metrics = {}
        train_dynamics.accumulate_metrics(metrics, batch, prediction, [1, 2])
        self.assertEqual(metrics['G1']['2']['trajectories'], 1)
        self.assertEqual(metrics['G2']['2']['trajectories'], 1)

    def test_missing_future_gt_disables_group_not_individual_supervision(self):
        from world_model.src.learning.losses import hierarchical_dynamics_loss
        frames,evaluator=synthetic_episode()
        labels=copy.deepcopy(evaluator.labels_for_episode(frames[0]['episode_id']))
        labels[2]['ids']=[1];labels[2]['positions_base_local']=labels[2]['positions_base_local'][:1]
        cfg=data._configuration(dict(history_frames=2,train_horizon_frames=1,rollout_frames=2,forecast_horizons=[1,2]))
        samples,_=data._causal_samples(frames,cfg)
        before=copy.deepcopy(samples[0]['inputs'])
        data._attach_labels(samples,frames,SimpleNamespace(labels_for_episode=lambda name:labels),cfg)
        sample=samples[0]
        for key in before:np.testing.assert_array_equal(before[key],sample['inputs'][key])
        self.assertEqual(sample['labels']['cohort_member'].sum(axis=1).tolist(),[2,2])
        self.assertEqual(sample['labels']['member_valid'].sum(axis=1).tolist(),[1,2])
        self.assertEqual(sample['labels']['group_valid'].tolist(),[False,True])
        self.assertEqual(sample['labels']['cohort_missing_labels'].tolist(),[1,0])
        batch=data.collate_sequences([sample]);inputs,truth=train_dynamics.horizon_batch(batch,1,torch.device('cpu'))
        model=HierarchicalDynamicsNetwork({'hidden_dim':16})
        prediction=model(inputs);loss,terms=hierarchical_dynamics_loss(prediction,truth,{})
        self.assertEqual(terms['count'],1)
        for key in ('group','group_velocity','shape','relative_position','relative_velocity'):
            self.assertEqual(float(terms[key]),0.,key)
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        poisoned=copy.deepcopy(truth)
        poisoned['group_center'].fill_(1e6);poisoned['relative_position'].fill_(1e6)
        _,check=hierarchical_dynamics_loss(prediction,poisoned,{})
        self.assertEqual(float(check['group']),0.)
        storage={}
        with torch.no_grad():full=model(batch['inputs'])
        train_dynamics.accumulate_metrics(storage,batch,full,[1,2])
        metrics=train_dynamics.summarize_metrics(storage)['G2']['2']
        self.assertEqual(metrics['cohort_group_expected_points'],2)
        self.assertEqual(metrics['cohort_group_missing_labels'],1)
        self.assertEqual(metrics['cohort_group_label_coverage'],.5)
        broken={k:v.clone() for k,v in truth.items()};broken['group_valid'].fill_(True)
        with self.assertRaisesRegex(ValueError,'Incomplete GT cohort'):
            hierarchical_dynamics_loss(prediction,broken,{})

    def test_new_future_members_do_not_change_fixed_cohort_labels(self):
        frames,evaluator=synthetic_episode()
        original=copy.deepcopy(evaluator.labels_for_episode(frames[0]['episode_id']))
        labels=copy.deepcopy(original)
        for index in range(2,6):
            labels[index]['ids'].append(99);labels[index]['positions_base_local'].append([1000.,2000.,3000.])
        cfg=data._configuration(dict(history_frames=2,train_horizon_frames=1,rollout_frames=2,forecast_horizons=[1,2]))
        a,_=data._causal_samples(frames,cfg);b,_=data._causal_samples(frames,cfg)
        data._attach_labels(a,frames,SimpleNamespace(labels_for_episode=lambda name:original),cfg)
        data._attach_labels(b,frames,SimpleNamespace(labels_for_episode=lambda name:labels),cfg)
        for key in a[0]['inputs']:np.testing.assert_array_equal(a[0]['inputs'][key],b[0]['inputs'][key])
        for key in ('group_center','group_spatial_covariance','cohort_member','group_valid'):
            np.testing.assert_array_equal(a[0]['labels'][key],b[0]['labels'][key])
        self.assertFalse(b[0]['labels']['full_group_same_cohort'].any())
        self.assertTrue(b[0]['labels']['group_valid'].all())

    def test_unmatched_origin_is_not_silently_dropped_from_group_target(self):
        frames,evaluator=synthetic_episode()
        labels=copy.deepcopy(evaluator.labels_for_episode(frames[0]['episode_id']))
        for index in (0,1):
            labels[index]['detection_uid_to_gt_id']={uid:gt for uid,gt in labels[index]['detection_uid_to_gt_id'].items() if gt==1}
        cfg=data._configuration(dict(history_frames=2,train_horizon_frames=1,rollout_frames=2,forecast_horizons=[1,2]))
        samples,_=data._causal_samples(frames,cfg)
        data._attach_labels(samples,frames,SimpleNamespace(labels_for_episode=lambda name:labels),cfg)
        sample=samples[0]
        self.assertEqual(sample['labels']['cohort_member'].sum(axis=1).tolist(),[2,2])
        self.assertFalse(sample['labels']['group_valid'].any())
        self.assertTrue(sample['labels']['member_valid'].any())

    def test_synthetic_optimizer_step_checkpoint_and_prediction_export(self):
        samples, sequence_config, evaluator = synthetic_samples()
        sample = next(s for s in samples if s['metadata']['origin_frame_idx'] == 2)
        config = dict(sequence_config, epochs=1, batch_size=1, loader_workers=0, seed=54,
                      learning_rate=1e-4, weight_decay=0., gradient_clip_norm=5., hidden_dim=16)
        sources = SimpleNamespace(binding={'synthetic_observations': True})
        datasets = {'train': SimpleNamespace(binding={'synthetic_sequences': True}),
                    'validation': SimpleNamespace(binding={'synthetic_sequences': True})}
        binding = train_dynamics.make_binding(config, sources, evaluator, datasets)
        self.assertEqual(binding['input_contract'], INPUT_CONTRACT)
        self.assertEqual(binding['source_mode'], SOURCE_MODE)
        self.assertFalse(binding['filtering_enabled'])
        with tempfile.TemporaryDirectory() as directory, patch.object(torch.cuda, 'is_available', return_value=False):
            root = Path(directory)
            model = train_dynamics.train_model([sample], [copy.deepcopy(sample)], root,
                                               config, binding, torch.device('cpu'))
            record = train_dynamics.checkpoint_load(root / 'best.pt', binding)
            self.assertEqual(record['epoch'], 1)
            self.assertEqual(len(record['history']), 1)
            self.assertTrue(np.isfinite(record['history'][0]['train']['loss']))
            self.assertTrue((root / 'loss.png').is_file())
            batch = data.collate_sequences([sample])
            with torch.no_grad():
                prediction = model(batch['inputs'])
            batch['metadata'][0]['gt_debug_note'] = 'GT_ONLY'
            exported = train_dynamics.prediction_record(batch['metadata'][0], prediction, 0, 'synthetic-checkpoint-sha')
            encoded = json.dumps(exported, allow_nan=False)
            self.assertNotIn('anchor_gt_ids', encoded)
            self.assertNotIn('GT_ONLY', encoded)
            self.assertEqual(exported['input_contract'], INPUT_CONTRACT)
            self.assertEqual(exported['source_mode'], SOURCE_MODE)
            self.assertEqual(exported['forecast_initialization'], FORECAST_INITIALIZATION)
            self.assertFalse(exported['future_observations_used'] or exported['filtering_enabled'])
            self.assertTrue(all(m['forecast_only'] and not m['observed']
                                for state in exported['states'] for m in state['members']))
            self.assertTrue(all(isinstance(m['velocity_valid'], bool)
                                for state in exported['states'] for m in state['members']))
            old = dict(record, schema='hierarchical_group_member_world_dynamics_v1')
            torch.save(old, root / 'old.pt')
            with self.assertRaisesRegex(ValueError, 'inputs/config/code changed'):
                train_dynamics.checkpoint_load(root / 'old.pt', binding)
            mismatched = dict(binding, input_contract='filtered_history_v1')
            with self.assertRaisesRegex(ValueError, 'inputs/config/code changed'):
                train_dynamics.checkpoint_load(root / 'best.pt', mismatched)
            # A previous filtered checkpoint is preserved before a new raw
            # input contract starts its own fixed budget.
            torch.save(old, root / 'last.pt')
            torch.save(old, root / 'best.pt')
            old_sha = train_dynamics.sha_file(root / 'last.pt')
            train_dynamics.train_model([sample], [copy.deepcopy(sample)], root,
                                       config, binding, torch.device('cpu'))
            archived = root / 'previous_checkpoints' / old_sha[:16]
            self.assertEqual(train_dynamics.sha_file(archived / 'last.pt'), old_sha)
            self.assertEqual(torch.load(archived / 'last.pt', weights_only=False)['schema'], old['schema'])
            restarted = train_dynamics.checkpoint_load(root / 'last.pt', binding)
            self.assertEqual(restarted['epoch'], 1)
            self.assertEqual(len(restarted['history']), 1)


if __name__ == '__main__':
    unittest.main()
