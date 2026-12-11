"""CPU-only regression checks for causal, unfiltered G2 histories."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from world_model.src.learning import data
from world_model.src.learning.model import HierarchicalDynamicsNetwork
from world_model.src.tracker import HierarchicalTracker
from world_model.tests.test_raw_observations import frame, observation


def history_inputs():
    tracker = HierarchicalTracker()
    frames = [frame(0, 0., observation('uav1', [10., 0., 0.]), observation('uav2', [0., 30., 0.])),
              frame(1, 1., observation('uav1', [12., 0., 0.], 1), observation('uav2', [0., 31., 0.], 1)),
              frame(2, 3., observation('uav2', [0., 33., 0.], 2))]
    history = [dict(state=tracker.step(f), relations={}) for f in frames]
    world_ids = [m['world_track_id'] for m in history[-1]['state']['members']]
    return data._history_input(history, world_ids, [4., 5.]), world_ids, history


def tensors(inputs):
    return {key: torch.from_numpy(value.copy())[None] for key, value in inputs.items()}


class RawDynamicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self, learned=False):
        torch.manual_seed(103)
        model = HierarchicalDynamicsNetwork({'hidden_dim': 16}).eval()
        if learned:
            # Exercise feature dependence instead of only the zero-residual initializer.
            with torch.no_grad():
                for head in (model.common_head, model.member_head):
                    head[-1].weight.normal_(0., .03)
                    head[-1].bias.normal_(0., .01)
        return model

    def test_history_distinguishes_alive_from_observed_and_retains_missing_age(self):
        inputs, ids, history = history_inputs()
        index = next(i for i, uid in enumerate(ids) if next(m for m in history[-1]['state']['members']
            if m['world_track_id'] == uid)['source_track_uid'] == 'uav1')
        self.assertTrue(inputs['member_alive'][-1, index])
        self.assertTrue(inputs['member_slot_valid'][index])
        self.assertFalse(inputs['member_valid'][-1, index])
        self.assertFalse(inputs['observed'][-1, index])
        self.assertEqual(inputs['age_s'][-1, index], 2.)
        np.testing.assert_array_equal(inputs['position'][-1, index], 0.)
        np.testing.assert_array_equal(inputs['history_dt'], [0., 1., 2.])
        np.testing.assert_array_equal(inputs['future_dt'], [1., 1.])

    def test_missing_origin_rollout_starts_at_last_observation_and_bridges_gap(self):
        inputs, ids, history = history_inputs()
        batch = tensors(inputs)
        with torch.no_grad():
            output = self.model()(batch)
        index = next(i for i, uid in enumerate(ids) if next(m for m in history[-1]['state']['members']
            if m['world_track_id'] == uid)['source_track_uid'] == 'uav1')
        np.testing.assert_allclose(output['position'][0, :, index], [[18., 0., 0.], [20., 0., 0.]], atol=1e-5)
        self.assertTrue(output['member_valid'][0, :, index].all())
        self.assertTrue(torch.isfinite(output['position_covariance']).all())

    def test_masked_observation_fillers_cannot_change_predictions(self):
        inputs, _, _ = history_inputs()
        original, poisoned = tensors(inputs), tensors(inputs)
        for key, mask in (('position', original['member_valid']),
                          ('velocity', original['velocity_valid']),
                          ('acceleration', original['acceleration_valid']),
                          ('position_covariance', original['member_valid']),
                          ('relation_context', original['relation_context_valid'])):
            expanded = mask
            while expanded.ndim < poisoned[key].ndim:
                expanded = expanded.unsqueeze(-1)
            poisoned[key] = torch.where(expanded, poisoned[key], torch.full_like(poisoned[key], float('nan')))
        model = self.model(learned=True)
        with torch.no_grad():
            expected, actual = model(original), model(poisoned)
        for key in ('position', 'velocity', 'position_covariance', 'group_center', 'attention'):
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-5, msg=key)

    def test_alive_without_history_is_not_a_state_and_unknown_velocity_stays_invalid(self):
        inputs, _, _ = history_inputs()
        batch = tensors(inputs)
        batch['member_valid'][:, :, 1] = False
        batch['observed'][:, :, 1] = False
        batch['position'][:, :, 1] = float('nan')
        batch['velocity_valid'].zero_()
        batch['acceleration_valid'].zero_()
        with torch.no_grad():
            output = self.model()(batch)
        self.assertFalse(output['member_valid'][0, :, 1].any())
        self.assertFalse(output['velocity_valid'].any())
        self.assertTrue(output['member_valid'][0, :, 0].all())
        self.assertTrue(torch.isfinite(output['position']).all())
        # No valid velocity estimate means stationary initialization, not a
        # derivative inferred from zero-filled missing observations.
        np.testing.assert_allclose(output['position'][0, :, 0], [[12., 0., 0.], [12., 0., 0.]])

    def test_member_permutation_and_world_translation_preserve_dynamics(self):
        inputs, _, _ = history_inputs()
        original = tensors(inputs)
        permutation = torch.tensor([1, 0])
        permuted = {key: (value[:, :, permutation].clone() if key in data._INPUT_MEMBER_KEYS else
                    value[:, permutation].clone() if key == 'member_slot_valid' else value.clone())
                    for key, value in original.items()}
        shifted = {key: value.clone() for key, value in original.items()}
        translation = torch.tensor([100., -50., 25.])
        shifted['position'] += original['member_valid'][..., None] * translation
        model = self.model(learned=True)
        with torch.no_grad():
            expected, swapped, moved = model(original), model(permuted), model(shifted)
        for key in ('position', 'velocity', 'acceleration', 'position_covariance'):
            torch.testing.assert_close(swapped[key], expected[key][:, :, permutation], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(moved['position'], expected['position'] + translation, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(moved['velocity'], expected['velocity'], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(moved['group_center'], expected['group_center'] + translation, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(swapped['attention'], expected['attention'][:, :, permutation][:, :, :, permutation])

    def test_peer_motion_masks_have_independent_denominators_and_no_self_edges(self):
        model = self.model(learned=True)
        position = torch.tensor([[[0.,0.,0.],[10.,0.,0.],[20.,0.,0.]]])
        velocity = torch.tensor([[[5.,0.,0.],[4.,0.,0.],[9999.,9999.,9999.]]])
        acceleration = torch.tensor([[[9999.,0.,0.],[3.,0.,0.],[9999.,0.,0.]]])
        valid = torch.ones(1,3,dtype=torch.bool)
        vv = torch.tensor([[True,True,False]])
        av = torch.tensor([[False,True,False]])
        hidden = torch.zeros(1,3,model.hidden_dim)
        cov = torch.eye(3).expand(1,3,3,3)
        captured = {}
        hooks = [model.common_head.register_forward_pre_hook(lambda m,args: captured.update(common=args[0].detach().clone())),
                 model.edge_encoder.register_forward_pre_hook(lambda m,args: captured.update(edge=args[0].detach().clone()))]
        args = (position,velocity,acceleration,hidden,cov,valid,torch.ones(1,3),torch.zeros(1,3),torch.ones(1,3),vv,av)
        try:
            with torch.no_grad():
                output = model._peers(*args)
                values = captured['common']
                torch.testing.assert_close(values[0,:,model.hidden_dim]*model.velocity_scale,torch.tensor([4.,5.,4.5]))
                torch.testing.assert_close(values[0,:,model.hidden_dim+3]*model.acceleration_scale,torch.tensor([3.,0.,3.]))
                # Availability flags/counts distinguish unknown from measured zero.
                torch.testing.assert_close(values[0,:,-4],torch.ones(3))
                torch.testing.assert_close(values[0,:,-2],torch.tensor([1.,0.,1.]))
                pair = valid[:,:,None] & valid[:,None,:] & vv[:,:,None] & vv[:,None,:]
                pair &= ~torch.eye(3,dtype=torch.bool)[None]
                torch.testing.assert_close(captured['edge'][...,15:18],pair[...,None].expand(-1,-1,-1,3).float())
                self.assertTrue((output[3].diagonal(dim1=-2,dim2=-1)==0).all())
                # Invalid filler values (including NaN) cannot affect any peer path.
                dirty_v = torch.where(vv[...,None],velocity,torch.nan)
                dirty_a = torch.where(av[...,None],acceleration,torch.nan)
                dirty = model._peers(position,dirty_v,dirty_a,*args[3:])
                for actual,expected in zip(dirty,output):torch.testing.assert_close(actual,expected)
                unknown = model._peers(position,dirty_v,dirty_a,*args[3:-2],torch.zeros_like(vv),torch.zeros_like(av))
                self.assertTrue(torch.isfinite(unknown[0]).all())
                self.assertTrue((captured['common'][...,-4:]==0).all())
        finally:
            for hook in hooks:hook.remove()

    def test_physical_group_moments_are_arithmetic_not_confidence_weighted(self):
        from world_model.src.learning.model import cohort_state
        p = torch.tensor([[[0.,0.,0.],[10.,0.,0.],[999.,999.,999.]]])
        valid = torch.tensor([[True,True,False]])
        args = (p,p,torch.zeros(1,3,16),valid)
        a = cohort_state(*args,torch.tensor([[.05,1.,1.]]),valid)
        b = cohort_state(*args,torch.tensor([[1.,.05,1.]]),valid)
        for i in (0,1,2,4):torch.testing.assert_close(a[i],b[i])
        torch.testing.assert_close(a[1],torch.tensor([[5.,0.,0.]]))
        torch.testing.assert_close(a[4][0,0,0],torch.tensor(25.))
        inputs,_,_=history_inputs();batch=tensors(inputs)
        batch['velocity_valid'][:,:,0]=False
        with torch.no_grad():output=self.model()(batch)
        self.assertTrue(output['group_valid'].all())
        self.assertFalse(output['group_velocity_valid'].any())
        self.assertTrue((output['relative_velocity']==0).all())

    def test_future_measurements_and_gt_cannot_change_causal_origin_inputs(self):
        frames = [frame(i, float(i), observation('uav1', [10. + i, 0., 0.], i)) for i in range(5)]
        config = data._configuration(dict(history_frames=2, train_horizon_frames=1,
                                         rollout_frames=2, forecast_horizons=[1, 2]))
        changed = copy.deepcopy(frames)
        for future in changed[2:]:
            future['members'][0]['position_3d'] = [10000., -10000., 5000.]
            future['members'][0]['gt_position_3d'] = [-1e6, 1e6, 0.]
        first, _ = data._causal_samples(frames, config)
        second, _ = data._causal_samples(changed, config)
        self.assertEqual(first[0]['metadata']['origin_frame_idx'], 1)
        for part in ('inputs', 'baseline'):
            self.assertEqual(set(first[0][part]), set(second[0][part]))
            for key in first[0][part]:
                np.testing.assert_array_equal(first[0][part][key], second[0][part][key], err_msg=part + '/' + key)

    def test_raw_sequence_schema_rejects_filter_cache_and_binds_active_sources(self):
        binding = dict(training_input_scope='conditional_phase_f_head_oof',
                       training_oof_validated=True, full_visual_oof=False,
                       frozen_visual_frontend=True, GT_in_observations=False,
                       split_manifest_sha256='synthetic-split')
        sources = SimpleNamespace(binding=binding, episodes=['episode_000001'],
                                  split_of={'episode_000001': 'train'})
        evaluator = SimpleNamespace(binding={'split_manifest_sha256': 'synthetic-split'}, split_of=sources.split_of)
        episodes, _, expected = data._expected_binding(sources, evaluator, {})
        self.assertNotEqual(data.SCHEMA, 'causal_hierarchical_dynamics_sequences_v1')
        self.assertFalse(any(name.endswith('motion.py') for name in expected['implementation_sha256']))
        original_sha = data.source_sha
        with patch.object(data, 'source_sha', side_effect=lambda p: 'changed-tracker' if Path(p).name == 'tracker.py' else original_sha(p)):
            _, _, changed = data._expected_binding(sources, evaluator, {})
        self.assertNotEqual(data.digest(expected), data.digest(changed))
        old = copy.deepcopy(expected)
        old['schema'] = 'causal_hierarchical_dynamics_sequences_v1'
        manifest = dict(status='complete', schema=old['schema'], binding=old,
                        binding_sha256=data.digest(old), episodes={name: {} for name in episodes}, artifacts_sha256={})
        manifest['content_sha256'] = data.digest(manifest)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'does not match'):
                data.validate_sequence_cache(sources, evaluator, directory)


if __name__ == '__main__':
    unittest.main()
