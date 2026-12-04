import unittest
import numpy as np

from uav_vision.scripts.phase15.selfcheck import fixture
from uav_vision.scripts.phase15.tracking import Tracker
from uav_vision.src.rvloc.group_joint.group.contracts import Members
from uav_vision.src.rvloc.group_joint.group.group_state import group_state
from uav_vision.src.rvloc.group_joint.group.relation_graph import relation_graph
from uav_vision.src.rvloc.group_joint.group.robust_aggregation import aggregate


def rebuild(m):
    return Members(**{key:getattr(m,key).copy() for key in m.__dataclass_fields__})


class GroupEdgeContracts(unittest.TestCase):
    def test_nonfinite_detection_confidence_masks_member(self):
        m=fixture();m.confidence[0]=np.nan;m=rebuild(m)
        self.assertFalse(m.valid[0])
        state=group_state(m)
        self.assertEqual(state['member_count'],3)
        np.testing.assert_allclose(state['center'],aggregate(m.positions[1:],m.confidence[1:])['center'])
        graph=relation_graph(m)
        self.assertFalse(graph['edge_valid'][0].any())
        self.assertFalse(graph['edge_valid'][:,0].any())

    def test_nonfinite_association_is_unavailable_not_nan_context(self):
        m=fixture();m.association_confidence[0]=np.nan;m=rebuild(m)
        self.assertTrue(m.valid[0]);self.assertFalse(m.velocity_valid[0])
        self.assertEqual(m.association_confidence[0],0.)
        graph=relation_graph(m)
        self.assertFalse(graph['relative_velocity_valid'][0].any())
        self.assertTrue(np.isfinite(graph['member_context']).all())

    def test_all_invalid_lomo_matches_member_count(self):
        m=fixture();m.valid[:]=False;m=rebuild(m)
        state=group_state(m)
        self.assertEqual(len(state['leave_one_out']),len(m.ids))
        for tid,row in zip(m.ids,state['leave_one_out']):
            self.assertEqual(row['excluded_track_id'],tid)
            self.assertFalse(row['valid']);self.assertFalse(row['velocity_valid'])
            self.assertFalse(row['relative_velocity_valid'])
            self.assertIsNone(row['velocity']);self.assertIsNone(row['relative_velocity'])

    def test_empty_members_and_tracker(self):
        m=fixture();m=Members(**{key:getattr(m,key)[:0] for key in m.__dataclass_fields__})
        state=group_state(m);graph=relation_graph(m)
        self.assertFalse(state['valid']);self.assertEqual(state['leave_one_out'],[])
        self.assertEqual(graph['features'].shape,(0,0,14))
        self.assertEqual(graph['member_context'].shape,(0,14))
        tracker=Tracker()
        result=tracker.update(m.positions,m.covariance,m.appearance,m.valid,0.)
        self.assertEqual(result[0].shape,(0,))
        self.assertEqual(tracker.velocity_start_times.shape,(0,))

    def test_lomo_velocity_excludes_self_and_is_permutation_equivariant(self):
        m=fixture();m.velocities=np.array([[100.,0,0],[2.,0,0],[3.,0,0],[4.,0,0]])
        state=group_state(m)
        for i,row in enumerate(state['leave_one_out']):
            peers=np.delete(np.arange(len(m.ids)),i)
            expected=aggregate(m.velocities[peers],m.confidence[peers])['center']
            np.testing.assert_allclose(row['velocity'],expected)
            np.testing.assert_allclose(row['relative_velocity'],m.velocities[i]-expected)
            self.assertTrue(row['relative_velocity_valid'])
        original=state['leave_one_out'][0]['velocity'].copy()
        m.velocities[0]=[-1000,0,0]
        np.testing.assert_allclose(group_state(m)['leave_one_out'][0]['velocity'],original)
        order=[2,0,3,1];permuted=Members(**{key:getattr(m,key)[order] for key in m.__dataclass_fields__})
        by_id={r['excluded_track_id']:r for r in group_state(m)['leave_one_out']}
        for row in group_state(permuted)['leave_one_out']:
            np.testing.assert_allclose(row['velocity'],by_id[row['excluded_track_id']]['velocity'])

    def test_lomo_only_self_has_velocity(self):
        m=fixture();m.velocity_valid[1:]=False
        state=group_state(m)
        self.assertTrue(state['velocity_valid'])
        excluded=state['leave_one_out'][0]
        self.assertFalse(excluded['velocity_valid'])
        self.assertFalse(excluded['relative_velocity_valid'])
        self.assertEqual(excluded['velocity_member_count'],0)

    def test_partial_nan_appearance_marked_unavailable(self):
        m=fixture();m.appearance[0,3]=np.nan
        graph=relation_graph(m)
        self.assertFalse(graph['appearance_valid'][0].any())
        self.assertTrue(np.isfinite(graph['attention']).all())

    def test_velocity_interval_tracks_gap_recovery(self):
        tracker=Tracker();cov=np.eye(3)[None];roi=np.ones((1,1024));valid=np.array([True])
        first=tracker.update(np.array([[0.,0,0]]),cov,roi,valid,1.)
        self.assertFalse(first[3][0]);self.assertTrue(np.isnan(tracker.velocity_start_times[0]))
        second=tracker.update(np.array([[1.,0,0]]),cov,roi,valid,1.5)
        np.testing.assert_allclose(tracker.velocity_start_times,[1.])
        np.testing.assert_allclose(tracker.velocity_end_times,[1.5])
        np.testing.assert_allclose(second[2],[[2.,0,0]])
        tracker.update(np.empty((0,3)),np.empty((0,3,3)),np.empty((0,1024)),np.empty(0,bool),2.)
        third=tracker.update(np.array([[3.,0,0]]),cov,roi,valid,2.5)
        self.assertEqual(third[0][0],first[0][0])
        np.testing.assert_allclose(tracker.velocity_start_times,[1.5])
        np.testing.assert_allclose(tracker.velocity_end_times,[2.5])
        np.testing.assert_allclose(third[2],[[2.,0,0]])


if __name__=='__main__':unittest.main()
