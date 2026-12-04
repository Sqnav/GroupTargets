import unittest
import numpy as np
from uav_vision.scripts.tracking import IdentityTracker
from uav_vision.scripts.temporal_filter import configuration


def box(x):
    return dict(bbox_xyxy=[x,20,x+8,28], center_px=[x+4,24], detection_score=.9)


class TrackingTests(unittest.TestCase):
    def test_order_gap_expiry_and_no_mutation(self):
        tracker = IdentityTracker(configuration())
        def step(rows, frame):
            return tracker.update(rows, frame, '/data/episode_000001/rgb/frame.png', np.eye(3), True)
        rows = [box(10),box(100)]
        self.assertEqual([r['track_id'] for r in step(rows,0)], [1,2])
        self.assertNotIn('track_id',rows[0])
        self.assertEqual([r['track_id'] for r in step([box(102),box(12)],1)], [2,1])
        step([box(104)],2)
        step([box(106)],3)
        recovered=step([box(18),box(108)],4)
        self.assertEqual(recovered[0]['track_id'],1)
        self.assertTrue(recovered[0]['association']['recovered'])
        self.assertEqual(recovered[0]['association']['previous_frame_index'],1)
        for f in (5,6,7):step([],f)
        self.assertEqual(step([box(18)],8)[0]['track_id'],3)
        fresh=IdentityTracker(configuration()).update([box(10)],0,'/data/episode_000002/rgb/a.png',np.eye(3),True)
        self.assertEqual(fresh[0]['track_uid'],'episode_000002/UAV001')

    def test_camera_motion(self):
        tracker=IdentityTracker(configuration())
        tracker.update([box(10)],0,'episode_000001/a.png',np.eye(3),True)
        matrix=np.eye(3);matrix[0,2]=100
        rows=tracker.update([box(110)],1,'episode_000001/a.png',matrix,True)
        self.assertEqual(rows[0]['track_id'],1)
        self.assertEqual(rows[0]['track_status'],'confirmed')

    def test_fast_start_learns_velocity_then_restores_normal_radius(self):
        tracker=IdentityTracker(configuration())
        def step(x,f):return tracker.update([box(x)],f,'episode_000001/a.png',np.eye(3),True)[0]
        self.assertEqual(step(10,0)['track_id'],1)
        self.assertEqual(step(40,1)['track_id'],1)  # 30 px exceeds 16 px, within initial 32 px.
        np.testing.assert_allclose(tracker.tracks[1]['velocity'],[30,0])
        self.assertEqual(step(70,2)['track_id'],1)
        self.assertEqual(step(120,3)['track_id'],2)  # 20 px prediction error exceeds restored 16 px.

    def test_initial_search_keeps_size_gate_and_bounded_distance(self):
        for row in (dict(bbox_xyxy=[30,20,60,50],detection_score=.9),box(43)):
            tracker=IdentityTracker(configuration())
            tracker.update([box(10)],0,'episode_000001/a.png',np.eye(3),True)
            actual=tracker.update([row],1,'episode_000001/a.png',np.eye(3),True)
            self.assertEqual(actual[0]['track_id'],2)

    def test_tentative_track_does_not_receive_cheaper_cost_from_larger_gate(self):
        tracker=IdentityTracker(configuration())
        tracker.update([box(0)],0,'episode_000001/a.png',np.eye(3),True)
        tracker.update([box(0),box(30)],1,'episode_000001/a.png',np.eye(3),True)
        rows=tracker.update([box(12)],2,'episode_000001/a.png',np.eye(3),True)
        self.assertEqual(rows[0]['track_id'],1)

    def test_factor_one_reproduces_original_start_gate(self):
        tracker=IdentityTracker(configuration(),initial_radius_factor=1.)
        tracker.update([box(10)],0,'episode_000001/a.png',np.eye(3),True)
        self.assertEqual(tracker.update([box(40)],1,'episode_000001/a.png',np.eye(3),True)[0]['track_id'],2)

if __name__=='__main__':unittest.main()
