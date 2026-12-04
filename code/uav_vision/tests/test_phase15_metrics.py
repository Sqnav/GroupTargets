import unittest
import numpy as np
from uav_vision.scripts.phase15.evaluation import Acceptance


class MetricContracts(unittest.TestCase):
    def inputs(self,index,x,localized=True,interval=None,velocity=0.):
        frame=dict(frame_idx=index,camera=dict(camera_position_ned=[0,0,0]),
            group=dict(ids=['a'],positions_ned=[[x,0,0]],bboxes_xywh=[[10,10,10,10]],asset_ids=['UAV1']))
        obs=[dict(bbox_xyxy=[10,10,20,20],position_3d=[x,0,0],localization_valid=localized,
                  ray_origin=[0,0,0],ray_direction=[1,0,0],depth_mean_m=x,depth_std_m=1.,depth_std_raw_m=1.)]
        state=dict(valid=localized,center=np.array([x,0,0]),spatial_covariance=np.zeros((3,3)),
            relative_positions=np.zeros((1,3)),relative_velocities=np.zeros((1,3)),relative_velocity_valid=[interval is not None],
            velocity=np.array([velocity,0,0]),velocity_valid=interval is not None,velocity_interval_s=interval)
        graph=dict(edge_valid=np.zeros((1,1),bool),relative_velocity_valid=np.zeros((1,1),bool),attention=np.zeros((1,1)))
        return frame,dict(frame_interval_s=1.),np.zeros(3),np.eye(3),obs,state,graph

    def test_box_match_but_invalid_localization_is_explicit(self):
        audit=Acceptance();audit.add('episode',*self.inputs(0,10,localized=False))
        result=audit.summarize()
        self.assertEqual((result['gt'],result['box_matched'],result['matched'],result['invalid_localization_count']),(1,1,0,1))
        self.assertEqual(result['unmatched_gt'],0)
        self.assertEqual(result['all_gt_success_rate']['5'],0.)

    def test_velocity_reference_uses_recovered_track_interval(self):
        audit=Acceptance()
        audit.add('episode',*self.inputs(0,10))
        audit.add('episode',*self.inputs(1,11,localized=False))
        audit.add('episode',*self.inputs(2,14,interval=2.,velocity=2.))
        result=audit.summarize()['group']['group_velocity_error_m_s']
        self.assertEqual(result['count'],1)
        self.assertEqual(result['mae'],0.)


if __name__=='__main__':unittest.main()
