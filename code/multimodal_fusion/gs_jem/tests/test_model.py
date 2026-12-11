"""Continuous inference, physical sampling and strict Individual isolation."""
import copy
import unittest
from unittest.mock import patch
import torch
from multimodal_fusion.gs_jem.model import GSJEMNetwork,_native_delta
from multimodal_fusion.gs_jem.sampling import sample_field,sample_ray_neighborhood,adapt_interval
from multimodal_fusion.localization.losses import localization_loss


def example(batch=2,members=3,evidence=4):
    torch.manual_seed(90);b,n,e=batch,members,evidence
    mu=10+torch.rand(b,n)*4;sigma=torch.full((b,n),2.)
    origin=torch.zeros(b,n,3);origin[...,0]=2
    direction=torch.zeros(b,n,3);direction[...,0]=1;direction[...,1]=torch.linspace(-.2,.2,max(n,1))[:n]
    direction=direction/direction.norm(dim=-1,keepdim=True)
    group=torch.zeros(b,n,20);group[...,:3]=10;group[...,3:9]=torch.tensor([4.,0,0,4,0,4])
    group[...,12]=max(n-1,0);group[...,13]=n>1
    relation=torch.randn(b,n,n,14);position=origin+mu[...,None]*direction
    relation[...,4:7]=position[:,None]-position[:,:,None]
    observer=torch.zeros(b,31);observer[:,0]=2;observer[:,6:15]=torch.eye(3).flatten()
    state_mask=torch.ones(b,31,dtype=torch.bool);state_mask[:,15:27]=False
    r=torch.arange(32.);u=torch.arange(8.)*.25-1;v=u.clone();d=torch.arange(40.)
    field=d[:,None,None,None]*.02+r[None,:,None,None]*.1+u[None,None,:,None]*.03+v[None,None,None,:]*.04+1
    valid=((u[:,None].square()+v[None].square())<=1)[None,None].expand(40,32,-1,-1)
    ev=torch.zeros(b,e,3)
    if e:ev[...,0]=torch.linspace(6,23,e);ev[...,1]=torch.linspace(-.5,.5,e)
    return dict(roi=torch.randn(b,n,1024),geometry=torch.randn(b,n,12),group_features=group,
        relation_context=torch.randn(b,n,14),mu=mu,sigma=sigma,ray_origin=origin,ray_direction=direction,
        member_valid=torch.ones(b,n,dtype=torch.bool),detection_confidence=torch.ones(b,n),
        member_velocity=torch.zeros(b,n,3),member_velocity_valid=torch.zeros(b,n,dtype=torch.bool),
        observer_state=observer,observer_feature_valid=state_mask,observer_valid=torch.ones(b,dtype=torch.bool),
        relation_edges=relation,relation_edge_valid=(~torch.eye(n,dtype=torch.bool))[None].expand(b,-1,-1).clone(),
        relation_velocity_valid=torch.zeros(b,n,n,dtype=torch.bool),relation_appearance_valid=torch.ones(b,n,n,dtype=torch.bool),
        lomo_center_measurement_covariance=torch.full((b,n,3,3),torch.nan),lomo_center_covariance_valid=torch.zeros(b,n,dtype=torch.bool),
        radar_field=field[None].expand(b,-1,-1,-1,-1).clone(),radar_valid=valid[None].expand(b,-1,-1,-1,-1).clone(),
        radar_axis_start=torch.tensor([0.,-1.,-1.])[None].expand(b,-1),radar_axis_step=torch.tensor([1.,.25,.25])[None].expand(b,-1),
        radar_doppler_axis=torch.arange(-200,200,10.)[None].expand(b,-1),radar_log_scale=torch.zeros(b),
        evidence_coordinates=ev,evidence_profiles=torch.rand(b,e,40),evidence_profile_valid=torch.ones(b,e,40,dtype=torch.bool),
        evidence_valid=torch.ones(b,e,dtype=torch.bool))


def activate(model):
    with torch.no_grad():
        for layer in model.rounds:
            layer.residual_head[-1].weight.normal_(0,.02)
            layer.sigma_head[-1].weight.normal_(0,.005)
    return model


class ContinuousModel(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(23)
        self.model=activate(GSJEMNetwork(dict(hidden_dim=16,joint_rounds=3))).eval()

    def test_native_sampling_is_continuous_differentiable_and_all_doppler(self):
        x=example(batch=1,members=1)
        depth=torch.tensor([[[11.15,11.45]]],requires_grad=True)
        power,coverage,_=sample_ray_neighborhood(x,x['ray_origin'],x['ray_direction'],depth)
        self.assertEqual(power.shape,(1,1,2,7,40))
        self.assertTrue((power[0,0,1,0]>power[0,0,0,0]).all())
        power[...,0,:].sum().backward();self.assertTrue((depth.grad.abs()>0).all())
        self.assertTrue((coverage[...,0,:]>.99).all())

    def test_compaction_reduces_grid_queries_and_preserves_gradients(self):
        x=example(batch=2,members=3)
        depths=x['mu'][...,None].expand(-1,-1,7).clone().requires_grad_()
        active=torch.tensor([[True,False,False],[False,True,False]])
        from torch.nn import functional as functional
        original=functional.grid_sample;seen=[]
        def count(*args,**kwargs):
            seen.append(args[1].shape[1]);return original(*args,**kwargs)
        with patch('multimodal_fusion.gs_jem.sampling.F.grid_sample',side_effect=count):
            value,coverage,_=sample_ray_neighborhood(x,x['ray_origin'],x['ray_direction'],depths,active)
        self.assertEqual(len(seen),2)
        self.assertLessEqual(max(seen),7*7)
        self.assertTrue((coverage[~active]==0).all())
        value.sum().backward();self.assertTrue((depths.grad[~active]==0).all())
        self.assertTrue((depths.grad[active].abs().sum(-1)>0).all())
        with patch('multimodal_fusion.gs_jem.sampling.F.grid_sample',side_effect=AssertionError('inactive query executed')):
            value,coverage,_=sample_ray_neighborhood(x,x['ray_origin'],x['ray_direction'],depths,torch.zeros_like(active))
        self.assertEqual(float(coverage.sum()),0.)

    def test_spatial_wrap_and_missing_corner_coverage(self):
        x=example(batch=1)
        q=torch.tensor([[[12.,.95,0.],[50.,0.,0.],[12.,.9,.9]]])
        power,coverage=sample_field(x,q)
        self.assertGreater(float(coverage[0,0].min()),.99)
        self.assertEqual(float(coverage[0,1:].sum()),0.)
        x['radar_valid'][:,2]=False
        z,c=sample_field(x,q[:,:1]);self.assertEqual(float(c[0,0,2]),0.);self.assertEqual(float(z[0,0,2]),0.)

    def test_member_front_mask_and_wrapped_node_distance(self):
        x=example(batch=1,members=1)
        direction=x['ray_direction'].clone();direction[...,0]*=-1
        _,coverage,_=sample_ray_neighborhood(x,x['ray_origin'],direction,torch.tensor([[[12.]]]))
        self.assertEqual(float(coverage.sum()),0.)
        delta=_native_delta(torch.tensor([[[10.,-.9,0.]]]),torch.tensor([[[10.,.95,0.]]]),
                            x['radar_axis_step'][:,None],x['radar_field'])
        torch.testing.assert_close(delta,torch.tensor([[[0.,.6,0.]]]),atol=1e-6,rtol=1e-6)

    def test_forward_backward_ray_identity_and_no_discrete_decisions(self):
        x=example();y=self.model(x)
        self.assertFalse(any(key.startswith('candidate') for key in y))
        torch.testing.assert_close(y['position_3d'],x['ray_origin']+y['depth_mean_m'][...,None]*x['ray_direction'])
        self.assertEqual(y['sample_depth_history'].shape,(2,3,3,15))
        torch.testing.assert_close(y['evidence_source_attention'].sum(-1),torch.ones(2,4))
        loss,_=localization_loss(y,dict(target_depth=x['mu']+.7,matched=x['member_valid'],gt_position=y['position_3d'].detach()+.1))
        loss.backward()
        for name,p in self.model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
        x['candidate_depth']=torch.ones(2,3,5)
        with self.assertRaisesRegex(ValueError,'fixed candidate'):self.model(x)

    def test_next_round_requeries_new_depth_and_expands_near_boundary(self):
        model=GSJEMNetwork(dict(hidden_dim=16,joint_rounds=3))
        with torch.no_grad():model.rounds[0].residual_head[-1].bias.fill_(2.)
        x=example(batch=1,members=1);y=model(x)
        self.assertTrue(y['search_expanded_history'][0,0,0])
        self.assertGreater(float(y['search_bounds_history'][0,0,1,1]),float(y['search_bounds_history'][0,0,0,1]))
        self.assertGreater(float(y['sample_depth_history'][0,0,1,5]),float(y['sample_depth_history'][0,0,0,3]))
        self.assertEqual(y['sample_count_history'][0,0].tolist(),[7.,11.,15.])

    def test_converged_scale_skips_later_numerical_queries(self):
        model=GSJEMNetwork(dict(hidden_dim=16,joint_rounds=3))
        with torch.no_grad():model.rounds[0].sigma_head[-1].bias.fill_(-2.)
        y=model(example(batch=1,members=1))
        self.assertEqual(y['sample_count_history'][0,0].tolist(),[7.,0.,0.])
        self.assertFalse(y['sample_valid_history'][0,0,1:].any())
        torch.testing.assert_close(y['depth_history'][...,1],y['depth_history'][...,-1])

    def test_individual_has_no_other_member_or_group_path(self):
        individual=GSJEMNetwork(dict(hidden_dim=16,joint_rounds=3),variant='Individual')
        individual.load_state_dict(self.model.state_dict());x=example();z=copy.deepcopy(x)
        for key in ('roi','geometry','mu','sigma','ray_origin','ray_direction','member_velocity','detection_confidence'):
            z[key][:,1:]+=3
        z['group_features']+=200;z['relation_context']+=200;z['relation_edges']+=200
        z['lomo_center_measurement_covariance'][:]=1e6;z['lomo_center_covariance_valid'][:]=True
        y=individual(x);yp=individual(z)
        torch.testing.assert_close(y['depth_mean_m'][:,0],yp['depth_mean_m'][:,0],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(y['depth_std_m'][:,0],yp['depth_std_m'][:,0],atol=1e-6,rtol=1e-6)
        self.assertTrue((y['evidence_source_attention'][...,:3]==0).all())
        self.assertTrue((y['observer_member_attention']==0).all())
        self.assertTrue((y['member_attention']==0).all())
        self.assertEqual(sum(p.numel() for p in individual.parameters()),sum(p.numel() for p in self.model.parameters()))
        full=self.model(x);full_changed=self.model(z)
        self.assertGreater(float((full['depth_mean_m'][:,0]-full_changed['depth_mean_m'][:,0]).abs().max()),1e-5)

    def test_permutation_equivariance(self):
        x=example();z=copy.deepcopy(x);p=torch.tensor([2,0,1]);ev=torch.tensor([3,1,0,2])
        pairs={'relation_edges','relation_edge_valid','relation_velocity_valid','relation_appearance_valid'}
        members={'roi','geometry','mu','sigma','ray_origin','ray_direction','member_valid','detection_confidence','member_velocity','member_velocity_valid',
                 'group_features','relation_context','lomo_center_measurement_covariance','lomo_center_covariance_valid'}
        for key in members:z[key]=x[key][:,p]
        for key in pairs:z[key]=x[key][:,p][:,:,p]
        for key in ('evidence_coordinates','evidence_profiles','evidence_profile_valid','evidence_valid'):z[key]=x[key][:,ev]
        y=self.model(x);yp=self.model(z)
        torch.testing.assert_close(y['depth_mean_m'][:,p],yp['depth_mean_m'],atol=3e-5,rtol=1e-5)
        torch.testing.assert_close(y['member_attention'][:,p][:,:,p],yp['member_attention'],atol=1e-6,rtol=1e-5)

    def test_invalid_fields_are_isolated(self):
        x=example();x['member_valid'][:,2]=False;x['evidence_valid'][:,3]=False;x['evidence_profile_valid'][:,:,2]=False
        z=copy.deepcopy(x);z['observer_state'][:,15:27]=1e8;z['lomo_center_measurement_covariance'][:]=1e8
        z['relation_edges'][...,7:10]=1e8;z['evidence_profiles'][:,:,2]=1e8
        for key in ('roi','geometry','mu','sigma','ray_origin','ray_direction','detection_confidence','group_features','relation_context'):z[key][:,2]=torch.nan
        z['evidence_profiles'][:,3]=torch.nan;z['evidence_coordinates'][:,3]=torch.nan
        y=self.model(x);yp=self.model(z)
        torch.testing.assert_close(y['depth_mean_m'][:,:2],yp['depth_mean_m'][:,:2],atol=1e-6,rtol=1e-6)
        self.assertTrue((yp['depth_mean_m'][:,2]==0).all())

    def test_single_empty_and_no_evidence(self):
        for variant in ('Full','Individual'):
            model=GSJEMNetwork(dict(hidden_dim=16,joint_rounds=2),variant)
            y=model(example(members=1,evidence=0));self.assertTrue(torch.isfinite(y['depth_mean_m']).all())
            self.assertTrue((y['member_attention']==0).all())
            y=model(example(members=0));self.assertEqual(y['position_3d'].shape,(2,0,3))

    def test_adaptive_interval_never_claims_outside_range(self):
        settings=self.model.settings
        low,high,_=adapt_interval(torch.tensor([100.]),torch.tensor([2.]),torch.tensor([5.]),torch.tensor([10.]),
            torch.tensor([.001]),torch.tensor([30.]),torch.tensor([True]),settings)
        self.assertLessEqual(float(high),30.);self.assertLessEqual(float(low),30.)


if __name__=='__main__':unittest.main()
