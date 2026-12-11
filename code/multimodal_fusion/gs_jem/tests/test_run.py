"""Continuous outputs and paired comparison boundaries, independent of accuracy."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from multimodal_fusion.gs_jem.run import (SCHEMA, atomic_torch, load_checkpoint,
    prediction_record, check_paired_batch, cache_preflight)


class RunnerContracts(unittest.TestCase):
    def test_checkpoint_rejects_changed_science(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'last.pt';binding={'raw_field_sha':'same','joint_rounds':3,'variant':'Full'}
            atomic_torch(path,dict(schema=SCHEMA,binding=binding,epoch=1))
            self.assertEqual(load_checkpoint(path,binding)['epoch'],1)
            with self.assertRaises(ValueError):load_checkpoint(path,{**binding,'variant':'Individual'})
            with self.assertRaises(ValueError):load_checkpoint(path,{**binding,'raw_field_sha':'changed'})

    def test_continuous_export_removes_padding_and_has_no_candidate_probability(self):
        b,n,e,t,s=1,4,3,3,15
        inputs=dict(mu=torch.ones(b,n),evidence_valid=torch.tensor([[True,False,True]]),
                    evidence_coordinates=torch.zeros(b,e,3),observer_state=torch.zeros(b,31),
                    observer_feature_valid=torch.ones(b,31,dtype=torch.bool),observer_valid=torch.ones(b,dtype=torch.bool))
        output=dict(depth_mean_m=torch.ones(b,n),depth_std_m=torch.ones(b,n),position_3d=torch.ones(b,n,3),
            depth_residual_m=torch.zeros(b,n),localization_valid=torch.ones(b,n,dtype=torch.bool),
            depth_history=torch.ones(b,n,t+1),sigma_history=torch.ones(b,n,t+1),
            search_bounds_history=torch.ones(b,n,t,2),sample_depth_history=torch.ones(b,n,t,s),
            sample_valid_history=torch.ones(b,n,t,s,dtype=torch.bool),sample_count_history=torch.ones(b,n,t),
            query_coverage_history=torch.ones(b,n,t,s),search_expanded_history=torch.zeros(b,n,t,dtype=torch.bool),
            member_evidence_attention=torch.ones(b,n,e),observer_evidence_attention=torch.ones(b,e),
            evidence_source_attention=torch.arange(b*e*(n+2)).reshape(b,e,n+2).float(),
            member_attention=torch.ones(b,n,n),observer_member_attention=torch.ones(b,n))
        meta=dict(episode_id='episode_000001',frame_idx=0,physical_time_s=0.,coordinate_frame='base_local',detection_count=2,
                  track_ids=[1,2],track_uids=['a','b'],detection_uids=['d1','d2'])
        row=prediction_record(meta,output,0,inputs)
        self.assertEqual(row['evidence_indices'],[0,2])
        self.assertEqual(row['evidence_source_attention'].tolist(),[[0.,1.,4.,5.],[12.,13.,16.,17.]])
        self.assertEqual(row['sample_depth_history'].shape,(2,t,s))
        self.assertEqual(row['depth_history'].shape,(2,t+1))
        self.assertFalse(any('candidate' in key for key in row))
        self.assertEqual(row['evidence_source_order'],['d1','d2','observer','unknown'])

    def test_paired_comparison_rejects_changed_member_gt_matching(self):
        meta=dict(episode_id='episode_000801',frame_idx=0,physical_time_s=0.,detection_uids=['a'],track_ids=[1],gt_ids=['g'],gt_count=1)
        row=dict(metadata=[meta],labels=dict(matched=torch.ones(1,1,dtype=torch.bool),target_depth=torch.ones(1,1),gt_position=torch.ones(1,1,3)),
            inputs={key:torch.ones(1,1) for key in ('mu','sigma','ray_origin','ray_direction','roi','geometry','member_valid')})
        check_paired_batch(row,row)
        other={**row,'metadata':[{**meta,'gt_ids':['wrong']}]}
        with self.assertRaisesRegex(ValueError,'matching'):check_paired_batch(row,other)
        other={**row,'inputs':{**row['inputs'],'sigma':row['inputs']['sigma']*2}}
        with self.assertRaisesRegex(ValueError,'sigma'):check_paired_batch(row,other)

    def test_cache_preflight_requires_space_before_materializing_full_field(self):
        class FakeDataset:
            def __len__(self):return 100
        with tempfile.TemporaryDirectory() as folder:
            with patch('multimodal_fusion.gs_jem.run.shutil.disk_usage',return_value=type('Usage',(),{'free':0})()):
                with self.assertRaisesRegex(ValueError,'Insufficient space'):
                    cache_preflight({'train':FakeDataset()},Path(folder)/'tensors')


if __name__=='__main__':unittest.main()
