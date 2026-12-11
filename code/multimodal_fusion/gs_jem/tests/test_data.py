"""Candidate-free observation interfaces, provenance and native field semantics."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from multimodal_fusion.gs_jem.contracts import OBSERVER_DIM, RELATION_FEATURE_NAMES
from multimodal_fusion.gs_jem.data import observer_inputs, observation_inputs, supervision, collate_frames, validate_optical_center_reference
from multimodal_fusion.gs_jem.field import encode_field


class ForbiddenGT(dict):
    def __getitem__(self,key):
        if key in ('group','observer_reference'):raise AssertionError('Target truth entered observation inputs')
        return super().__getitem__(key)


def fixture(n=2,fid=1):
    frames={0:ForbiddenGT(camera={'camera_position_ned':[10.,0.,-2.],'camera_orientation_wxyz':[1.,0.,0.,0.]}),
            1:ForbiddenGT(camera={'camera_position_ned':[12.,0.,-2.],'camera_orientation_wxyz':[1.,0.,0.,0.]})}
    coordinate=dict(origin_ned=[10.,0.,0.],basis_columns_in_ned=np.diag([1.,1.,-1.]).tolist())
    origin=[0.,0.,2.] if fid==0 else [2.,0.,2.]
    members=[dict(detection_uid=f'd{i}',track_id=i,track_uid=f't{i}',ray_origin=origin,ray_direction=[1.,0.,0.],
                  depth_mean_m=20.,depth_std_m=1.,localization_valid=True,velocity=None,velocity_valid=False,
                  association_confidence=1.,relation_context=[0.]*14,lomo_state={'valid':False}) for i in range(n)]
    frame=dict(episode_id='episode_000001',frame_idx=fid,physical_time_s=fid*.5,members=members,relation_feature_names=RELATION_FEATURE_NAMES)
    det=[dict(detection_uid=f'd{i}',bbox_xyxy=[i*20.,0.,i*20.+10.,10.],detection_confidence=.9) for i in range(n)]
    roi={f'd{i}':np.ones(1024,dtype='f4')*i for i in range(n)}
    graph=dict(track_ids=np.arange(n),edge_features=np.ones((n,n,14)),edge_valid=~np.eye(n,dtype=bool),
               edge_velocity_valid=np.zeros((n,n),bool),edge_appearance_valid=~np.eye(n,dtype=bool))
    return frame,coordinate,det,roi,frames,{'frame_interval_s':.5},graph


def sample(n):
    args=fixture(n)
    geometry=np.zeros((n,12),np.float32);origins=np.tile([12.,0.,-2.],(n,1));directions=np.tile([1.,0.,0.],(n,1))
    with patch('multimodal_fusion.gs_jem.data._geometry.camera_geometry',return_value=(geometry,origins,directions)):
        inputs,boxes,_=observation_inputs(*args)
    return dict(inputs=inputs,labels={'matched':torch.zeros(n,dtype=torch.bool)},metadata={}),boxes


class DataContracts(unittest.TestCase):
    def test_observer_rf_reference_must_equal_camera_optical_center(self):
        metadata=dict(schema='group_plus_observer_camera_optical_center_v1',
            observer_reference=dict(position_reference='reported camera optical center',included_in_group=False))
        capture=[dict(frame_idx=0,camera=dict(camera_position_ned=[1.,2.,3.]))]
        echo=[dict(frame_idx=0,observer_reference=dict(position_reference='reported camera optical center',
            included_in_group=False,included_in_iq=True,position_ned_m=[1.,2.,3.]))]
        result=validate_optical_center_reference(metadata,capture,echo)
        self.assertEqual(result['maximum_position_error_m'],0.)
        changed=copy.deepcopy(echo);changed[0]['observer_reference']['position_ned_m']=[1.46,2.,3.]
        with self.assertRaisesRegex(ValueError,'differs from captured camera optical center'):
            validate_optical_center_reference(metadata,capture,changed)
        changed=copy.deepcopy(metadata);changed['observer_reference']['position_reference']='body navigation center'
        with self.assertRaisesRegex(ValueError,'camera optical center'):
            validate_optical_center_reference(changed,capture,echo)

    def test_navigation_transform_unknown_covariance_and_time(self):
        frame,coord,_,_,frames,meta,_=fixture()
        state,provenance=observer_inputs(frames,1,meta,dict(coordinate_transform=coord,physical_time_s=.5))
        self.assertEqual(state['observer_state'].shape,(OBSERVER_DIM,))
        np.testing.assert_allclose(state['observer_state'][:6],[2,0,2,4,0,0])
        np.testing.assert_allclose(state['observer_state'][6:15].reshape(3,3),np.diag([1,1,-1]))
        self.assertFalse(state['observer_feature_valid'][15:27].any())
        self.assertFalse(provenance['observer_in_group'])
        with self.assertRaisesRegex(ValueError,'physical times'):
            observer_inputs(frames,1,meta,dict(coordinate_transform=coord,physical_time_s=.6))

    def test_first_frame_motion_remains_unknown(self):
        _,coord,_,_,frames,meta,_=fixture(fid=0)
        state,_=observer_inputs(frames,0,meta,dict(coordinate_transform=coord,physical_time_s=0.))
        self.assertFalse(state['observer_feature_valid'][3:6].any())
        self.assertFalse(state['observer_feature_valid'][28])

    def test_gt_is_inaccessible_and_candidate_contract_absent(self):
        row,_=sample(3);inputs=row['inputs']
        self.assertTrue(torch.isnan(inputs['relation_edges'][...,7:10]).all())
        self.assertFalse(inputs['member_velocity_valid'].any())
        self.assertFalse(any('candidate' in key or key.startswith('gt_') for key in inputs))
        self.assertNotIn('edge_features',inputs)
        self.assertNotIn('auxiliary_tokens',inputs)
        self.assertFalse(inputs['lomo_center_covariance_valid'].any())

    def test_identity_order_and_self_edges_rejected(self):
        args=list(fixture());args[6]['track_ids']=np.array([1,0])
        with patch('multimodal_fusion.gs_jem.data._geometry.camera_geometry',return_value=(np.zeros((2,12)),np.tile([12.,0.,-2.],(2,1)),np.tile([1.,0.,0.],(2,1)))):
            with self.assertRaisesRegex(ValueError,'track order'):observation_inputs(*args)
        args=list(fixture());args[6]['edge_valid'][0,0]=True
        with patch('multimodal_fusion.gs_jem.data._geometry.camera_geometry',return_value=(np.zeros((2,12)),np.tile([12.,0.,-2.],(2,1)),np.tile([1.,0.,0.],(2,1)))):
            with self.assertRaisesRegex(ValueError,'self edges'):observation_inputs(*args)

    def test_member_pair_padding_and_observer_independence(self):
        a,_=sample(1);b,_=sample(3);batch=collate_frames([a,b])
        self.assertEqual(batch['inputs']['relation_edges'].shape,(2,3,3,14))
        self.assertFalse(batch['inputs']['member_valid'][0,1:].any())
        self.assertEqual(batch['inputs']['observer_state'].shape,(2,31))
        torch.testing.assert_close(batch['inputs']['observer_state'][0],batch['inputs']['observer_state'][1],equal_nan=True)

    def test_label_uses_ray_projection_not_euclidean_distance(self):
        inputs=dict(mu=torch.tensor([4.]),ray_origin=torch.zeros(1,3),ray_direction=torch.tensor([[1.,0.,0.]]),member_valid=torch.ones(1,dtype=torch.bool))
        labels,_=supervision(inputs,np.array([[0.,0.,10.,10.]]),{'group':{'positions_ned':[[4.,3.,0.]],'bboxes_xywh':[[0.,0.,10.,10.]],'ids':['x']}},
                            dict(origin_ned=[0.,0.,0.],basis_columns_in_ned=np.eye(3).tolist()))
        self.assertEqual(labels['target_depth'].item(),4.)
        self.assertNotEqual(labels['target_depth'].item(),5.)


class NativeField(unittest.TestCase):
    def fixture(self):
        power=np.ones((128,40,16,16),np.float32);valid=np.ones_like(power,dtype=bool)
        axes=[np.arange(128)*2.3,np.arange(40)*10.-200.,np.arange(16)/8.-1.,np.arange(16)/8.-1.]
        return power,valid,axes

    def test_all_doppler_bins_retained_and_normalization_is_invertible(self):
        power,valid,axes=self.fixture();power[15,:,8,8]=np.arange(40)+1
        out=encode_field(power,valid,axes,evidence_nodes=4)
        self.assertEqual(out['radar_field'].shape,(40,128,16,16))
        self.assertEqual(out['radar_valid'].shape,out['radar_field'].shape)
        recovered=np.expm1(out['radar_field'])*np.exp(out['radar_log_scale'])
        np.testing.assert_allclose(recovered[:,15,8,8],power[15,:,8,8],rtol=2e-6)
        self.assertTrue(out['evidence_valid'].any())
        np.testing.assert_allclose(out['evidence_coordinates'][0],[34.5,0,0])

    def test_invalid_power_is_not_used_and_weak_cells_remain_in_field(self):
        power,valid,axes=self.fixture();valid[0]=False;power[0]=np.nan
        power[10,:,8,8]=100.;power[50,:,7,8]=2.
        out=encode_field(power,valid,axes,evidence_nodes=1)
        self.assertTrue(np.isfinite(out['radar_field']).all())
        self.assertFalse(out['radar_valid'][:,0].any())
        self.assertGreater(float(out['radar_field'][:,50,7,8].mean()),0.)
        self.assertEqual(int(out['evidence_valid'].sum()),1)


if __name__=='__main__':unittest.main()
