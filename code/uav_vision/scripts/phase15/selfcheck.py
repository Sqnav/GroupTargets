"""Fast deterministic contracts executed before Phase 1.5 export."""
import numpy as np
from .tracking import Tracker
from .calibration import partition,calibrate
from .oof import folds
from ...src.rvloc.group_joint.group.contracts import Members,base_transform,physical_time
from ...src.rvloc.group_joint.group.group_state import group_state
from ...src.rvloc.group_joint.group.relation_graph import relation_graph
from ...src.rvloc.group_joint.group.robust_aggregation import aggregate


def fixture():
    p=np.array([[0.,0,0],[2,0,0],[0,3,0],[2,3,0]])
    return Members(np.arange(1,5),p,np.repeat(np.eye(3)[None],4,axis=0),np.ones(4),np.ones(4,bool),
        p[:,:2]/10,np.repeat([[1.,0,0]],4,axis=0),np.random.default_rng(4).normal(size=(4,1024)),
        np.ones(4),np.repeat([[1.,2,0]],4,axis=0),np.ones(4,bool))


def run_checks():
    checks=[];m=fixture();state=group_state(m);graph=relation_graph(m)
    order=np.array([2,0,3,1]);permuted=Members(**{k:getattr(m,k)[order] for k in m.__dataclass_fields__})
    ps=group_state(permuted);pg=relation_graph(permuted)
    np.testing.assert_allclose(state['center'],ps['center'],atol=1e-10)
    np.testing.assert_allclose(state['relative_positions'][order],ps['relative_positions'],atol=1e-10)
    np.testing.assert_allclose(graph['attention'][np.ix_(order,order)],pg['attention'],atol=1e-10)
    np.testing.assert_allclose(graph['member_context'][order],pg['member_context'],atol=1e-10)
    checks.append('member permutation invariance/equivariance')
    for i,row in enumerate(state['leave_one_out']):
        np.testing.assert_allclose(row['center'],aggregate(np.delete(m.positions,i,axis=0),np.ones(3))['center'])
    checks.append('leave-one-member-out excludes self')
    assert np.all(np.linalg.eigvalsh(state['spatial_covariance'])>=-1e-10)
    assert not np.allclose(state['spatial_covariance'],state['center_measurement_covariance'])
    checks.append('shape covariance distinct from localization covariance, PSD')
    np.testing.assert_allclose(graph['attention'].sum(axis=1),1)
    assert not np.diag(graph['edge_valid']).any()
    checks.append('full directed graph without self edges, normalized attention')
    m.valid[:]=False;m.velocity_valid[:]=False
    assert not group_state(m)['valid'];g=relation_graph(m)
    assert not g['edge_valid'].any() and not g['attention'].any()
    checks.append('all missing/invalid observations')
    singleton=Members(**{k:getattr(fixture(),k)[:1] for k in m.__dataclass_fields__})
    singleton.velocity_valid[:]=False
    assert not group_state(singleton)['velocity_valid'] and not group_state(singleton)['leave_one_out'][0]['valid']
    assert not relation_graph(singleton)['edge_valid'].any()
    checks.append('single member, no history and LOMO validity')
    tracker=Tracker();roi=np.ones((1,1024));cov=np.eye(3)[None];valid=np.array([True])
    first=tracker.update(np.array([[0.,0,0]]),cov,roi,valid,0.)
    second=tracker.update(np.array([[1.,0,0]]),cov,roi,valid,.5)
    assert not first[3].any();np.testing.assert_allclose(second[2],[[2.,0,0]])
    tracker.update(np.empty((0,3)),np.empty((0,3,3)),np.empty((0,1024)),np.empty(0,bool),1.)
    recovered=tracker.update(np.array([[3.,0,0]]),cov,roi,valid,1.5)
    assert recovered[0][0]==first[0][0];np.testing.assert_allclose(recovered[2],[[2.,0,0]])
    checks.append('causal physical-time velocity and missed-frame recovery')
    names=[f'episode_{i:06d}' for i in range(20)];parts=folds(names,5)
    assert set(sum(parts,[]))==set(names) and sum(map(len,parts))==len(names)
    for held in parts:
        cal,fit=partition(sorted(set(names)-set(held)),.15)
        assert not(set(cal)&set(fit) or set(cal)&set(held) or set(fit)&set(held))
    checks.append('episode OOF fit/calibration/heldout disjoint')
    c=calibrate(np.ones(100)*3,np.ones(100),np.zeros(100),['cal'])
    assert c['scale']>=3/1.96 and c['calibrated_fit_coverage']==1
    checks.append('sigma-only calibration preserves mean')
    origin,basis=base_transform(dict(station_position_ned_m=[5,2,1],array_basis_in_ned=[[0,1,0],[-1,0,0],[0,0,-1]]))
    p=np.array([1.,4,7]);d=np.array([1.,0,0]);o=np.array([2.,1,0])
    np.testing.assert_allclose((p-o)@d,((p-origin)@basis-(o-origin)@basis)@(d@basis))
    assert physical_time(5,dict(frame_interval_s=.2))==1.
    checks.append('base_local projection invariance and physical time')
    return dict(passed=len(checks),checks=checks)


if __name__=='__main__':print(run_checks())
