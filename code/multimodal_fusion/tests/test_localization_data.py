"""Label isolation, UID correspondence, ragged frames and clustered metrics."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.localization.data import frame_tensors,collate_frames,_geometry
from multimodal_fusion.localization.evaluation import evaluate_rows,paired_bootstrap,prediction_rows


def fixture(n=2,e=1):
    camera=dict(camera_position_ned=[0.,0.,0.],camera_orientation_wxyz=[1,0,0,0]);metadata=dict(resolution=[1000,600],reported_camera_fov_deg=90.)
    boxes=np.asarray([[490+30*i,290,510+30*i,310] for i in range(n)],float).reshape(n,4)
    _,origins,directions=_geometry.camera_geometry(boxes,dict(camera=camera),metadata)
    rows=[dict(detection_uid=f'd{i}',bbox_xyxy=b.tolist(),detection_confidence=.9) for i,b in enumerate(boxes)]
    members=[dict(track_uid=f'e/u{i}',localization_valid=True,ray_origin=[0.,0.,0.],lomo_state=dict(valid=False),association_confidence=0.) for i in range(n)]
    record=dict(members=members,coordinate_transform=dict(origin_ned=[0,0,0],basis_columns_in_ned=np.eye(3).tolist()),
        semantics=dict(velocity_axis_verified=False),episode_id='episode_000001',frame_idx=0,physical_time_s=0.,radar_processing=dict(window='hann'))
    query=dict(detection_uids=np.asarray([f'd{i}' for i in range(n)]),track_ids=np.arange(n),ray_origin=origins,ray_direction=directions,
        depth_mean_m=np.full(n,10.),depth_std_m=np.ones(n),relation_context=np.zeros((n,14)),candidate_depth_m=np.broadcast_to(np.arange(8,13),(n,5)).copy(),
        features=np.ones((n,5,24)),feature_valid=np.ones((n,5,24),bool),candidate_valid=np.ones((n,5),bool))
    evidence=dict(candidate_detection_uids=query['detection_uids'],candidate_track_ids=query['track_ids'],evidence_tokens=np.ones((e,29)),
        evidence_token_valid=np.ones(e,bool),candidate_evidence_edges=np.ones((n,5,e,14)),candidate_evidence_edge_valid=np.ones((n,5,e),bool),
        auxiliary_node_tokens=np.ones((2,29)),auxiliary_node_valid=np.ones(2,bool),observer_evidence_overlap=np.zeros(e),member_evidence_access=np.ones((n,e),bool))
    truth=dict(camera=camera,group=dict(ids=[f'gt{i}' for i in range(n)],positions_ned=(directions*12).tolist(),
        bboxes_xywh=np.c_[boxes[:,:2],boxes[:,2:]-boxes[:,:2]].tolist(),visible_count=n))
    roi={f'd{i}':np.full(1024,i,dtype='f4') for i in range(n)}
    return record,query,evidence,rows,roi,truth,metadata


class LocalizationDataTests(unittest.TestCase):
    def test_gt_changes_labels_only(self):
        args=fixture();first=frame_tensors(*args)
        changed=list(copy.deepcopy(args));changed[5]['group']['positions_ned']=(np.asarray(changed[5]['group']['positions_ned'])+5).tolist()
        second=frame_tensors(*changed)
        for key in first['inputs']:torch.testing.assert_close(first['inputs'][key],second['inputs'][key],equal_nan=True)
        self.assertFalse(torch.equal(first['labels']['target_depth'],second['labels']['target_depth']))
        self.assertTrue(torch.isnan(first['inputs']['candidate_features'][...,[9,17,20,21]]).all())

    def test_uid_join_not_detection_row_order(self):
        args=list(fixture());expected=frame_tensors(*args);args[3]=args[3][::-1]
        actual=frame_tensors(*args);torch.testing.assert_close(expected['inputs']['roi'],actual['inputs']['roi'])
        args[3][0]['detection_uid']='wrong'
        with self.assertRaisesRegex(ValueError,'UID'):frame_tensors(*args)

    def test_projection_target_and_ragged_empty_frame(self):
        first=frame_tensors(*fixture());empty=frame_tensors(*fixture(0,0));empty['metadata']['frame_idx']=1
        torch.testing.assert_close(first['labels']['target_depth'],torch.full((2,),12.))
        batch=collate_frames([first,empty]);self.assertEqual(tuple(batch['inputs']['roi'].shape),(2,2,1024))
        self.assertFalse(batch['inputs']['member_valid'][1].any());self.assertFalse(batch['inputs']['edge_valid'][1].any())
        self.assertFalse(batch['labels']['matched'][1].any())

    def test_metric_denominators_include_missed_gt(self):
        batch=collate_frames([frame_tensors(*fixture())]);batch['metadata'][0]['gt_count']=3
        output=dict(depth_mean_m=torch.full((1,2),12.))
        rows=prediction_rows(batch,output,'B0');metrics=evaluate_rows(rows)['overall']
        self.assertAlmostEqual(metrics['success_1m'],2/3);self.assertAlmostEqual(metrics['position_rmse_m'],0.,places=5)
        with self.assertRaisesRegex(ValueError,'Duplicate'):evaluate_rows(rows+rows)

    def test_bootstrap_pairs_whole_episodes_and_is_deterministic(self):
        a=[];b=[]
        for i,error in enumerate((1.,3.,8.)):
            for frame in range(i+1):
                row=dict(episode_id=f'e{i}',frame_idx=frame,gt_count=2,group_size=2,visible_fraction=1.,matched_uids=['a'],errors_m=[error],depth_errors_m=[error])
                a.append(row);b.append({**row,'errors_m':[error/2],'depth_errors_m':[error/2]})
        x=paired_bootstrap(a,b,50,13);self.assertEqual(x,paired_bootstrap(a,b,50,13))
        self.assertEqual(x['episode_count'],3);self.assertLess(x['metrics']['position_rmse_m']['upper'],0)
        b[0]['matched_uids']=['different']
        with self.assertRaisesRegex(ValueError,'same detection'):paired_bootstrap(a,b,10)


if __name__=='__main__':unittest.main()
