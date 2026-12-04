"""Identity is assigned causally from boxes, before any depth prediction."""
from pathlib import Path
import tempfile
import json
import numpy as np
import torch
import unittest
from unittest.mock import patch
from uav_vision.scripts.association import associate_episode,SpatialHistory
from uav_vision.scripts.phase15 import pipeline
from uav_vision.tests.test_phase15_pipeline import SyntheticStore


def record(frame,x):
    return dict(frame_index=frame,detection_id=0,bbox_xyxy=[x,20,x+8,28],score=.9)


class AssociationFirstTests(unittest.TestCase):
    def test_boxes_only_order_recovery_and_past_only(self):
        frames=[dict(frame_idx=i) for i in range(5)];meta=dict(frame_interval_s=.5)
        data=dict(records=[record(0,10),record(0,100),record(1,102),record(1,12),record(2,104),record(3,106),record(4,18),record(4,108)])
        linked=associate_episode(data,frames,'episode_000001',meta)
        self.assertEqual([r['track_id'] for r in linked],[1,2,2,1,2,2,1,2])
        self.assertEqual(linked[-2]['previous_observation_time_s'],.5)
        prefix=associate_episode(dict(records=data['records'][:4]),frames[:2],'episode_000001',meta)
        self.assertEqual(prefix,linked[:4])
        self.assertEqual(linked[0]['association_confidence'],0.)
        self.assertGreater(linked[2]['association_confidence'],0.)

    def test_velocity_requires_valid_localizations_but_does_not_change_ids(self):
        h=SpatialHistory();ids=[dict(track_id=1,previous_observation_time_s=None,association_confidence=0.)]
        v,valid=h.update(ids,np.array([[0.,0,0]]),np.array([True]),0.);self.assertFalse(valid[0])
        ids=[dict(track_id=1,previous_observation_time_s=0.,association_confidence=.9)]
        v,valid=h.update(ids,np.array([[3.,0,0]]),np.array([True]),1.5)
        self.assertTrue(valid[0]);np.testing.assert_allclose(v,[[2.,0,0]])
        ids[0]['previous_observation_time_s']=1.5
        h.update(ids,np.array([[np.nan,0,0]]),np.array([False]),2.)
        ids[0]['previous_observation_time_s']=2.
        _,valid=h.update(ids,np.array([[4.,0,0]]),np.array([True]),2.5)
        self.assertFalse(valid[0]);self.assertEqual(ids[0]['track_id'],1)

    def test_association_finishes_before_predict_and_depth_jumps_cannot_switch_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=SyntheticStore(root);name=store.splits['train'][0];calls=[]
            original=pipeline.associate_episode
            def associate(*args):calls.append('association');return original(*args)
            def predict(*args):
                self.assertEqual(calls[-1],'association');calls.append('localization')
                return np.array([2.,200.,180.,3.]),np.ones(4)
            class Progress:
                def update(self,n):pass
            with patch.object(pipeline,'associate_episode',side_effect=associate),patch.object(pipeline,'predict',side_effect=predict), \
                 patch('uav_vision.scripts.phase15.tracking.Tracker.update',side_effect=AssertionError('No 3-D reassignment')):
                pipeline.export_episode(store,name,None,torch.device('cpu'),dict(scale=1.),'frozen',root/'out',None,Progress(),'episodes')
            frames=list(map(json.loads,(root/'out/episodes'/name/'frames.jsonl').read_text().splitlines()))
            self.assertEqual([o['track_id'] for o in frames[0]['observations']],[1,2])
            self.assertEqual([o['track_id'] for o in frames[1]['observations']],[1,2])
            self.assertNotIn('target_id',json.dumps(frames))
            self.assertTrue(all(o['association_method']=='image_center_size_velocity_hungarian_v2' for f in frames for o in f['observations']))
