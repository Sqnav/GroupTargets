"""Learned fusion contracts: causal inputs, sharing, masks, gradients, geometry."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
try:
    import torch
    from multimodal_fusion.localization.model import LocalizationNetwork,masked_softmax
    from multimodal_fusion.localization.losses import localization_loss
except ImportError:
    torch=None


def inputs(n=3,e=4,k=5,b=2):
    torch.manual_seed(7)
    mu=torch.ones(b,n)*30.;sigma=torch.ones(b,n)*2.
    return dict(roi=torch.randn(b,n,1024),geometry=torch.randn(b,n,12),group_features=torch.randn(b,n,20),
        relation_context=torch.randn(b,n,14),mu=mu,sigma=sigma,detection_confidence=torch.ones(b,n)*.9,
        ray_origin=torch.zeros(b,n,3),ray_direction=torch.tensor([1.,0.,0.]).expand(b,n,3),
        member_valid=torch.ones(b,n,dtype=torch.bool),candidate_depth=mu[...,None]+torch.arange(-2,3)*sigma[...,None],
        candidate_valid=torch.ones(b,n,k,dtype=torch.bool),candidate_features=torch.randn(b,n,k,24),
        evidence_tokens=torch.randn(b,e,29),evidence_valid=torch.ones(b,e,dtype=torch.bool),
        edge_features=torch.randn(b,n,k,e,14),edge_valid=torch.ones(b,n,k,e,dtype=torch.bool),
        auxiliary_tokens=torch.randn(b,2,29),auxiliary_valid=torch.ones(b,2,dtype=torch.bool),
        doppler_verified=torch.zeros(b,dtype=torch.bool))


@unittest.skipIf(torch is None,'PyTorch is required for learned localization tests')
class LocalizationModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def model(self,variant='B2'):
        torch.manual_seed(0);return LocalizationNetwork(variant,dict(hidden_dim=24))

    def nontrivial(self,model):
        with torch.no_grad():
            model.residual_head[-1].weight.normal_(0,.1)
            model.candidate_score.weight.normal_(0,.1)
        return model

    def test_equal_parameters_and_ray_geometry(self):
        b1=self.model('B1');b2=self.model('B2')
        self.assertEqual(sum(p.numel() for p in b1.parameters()),sum(p.numel() for p in b2.parameters()))
        batch=inputs();out=b2(batch)
        torch.testing.assert_close(out['candidate_probability'].sum(-1),torch.ones(2,3))
        torch.testing.assert_close(out['position_3d'],batch['ray_origin']+out['depth_mean_m'][...,None]*batch['ray_direction'])
        self.assertTrue((out['depth_std_m']>0).all())

    def test_b1_independence_b2_sharing(self):
        batch=inputs();changed={k:v.clone() for k,v in batch.items()}
        changed['roi'][:,1]=torch.randn_like(changed['roi'][:,1])*10
        changed['geometry'][:,1]+=20
        a=self.nontrivial(self.model('B1'));b=self.model('B2');b.load_state_dict(a.state_dict())
        torch.testing.assert_close(a(batch)['depth_mean_m'][:,0],a(changed)['depth_mean_m'][:,0],atol=1e-6,rtol=0)
        self.assertGreater(float((b(batch)['depth_mean_m'][:,0]-b(changed)['depth_mean_m'][:,0]).abs().max()),1e-5)

    def test_no_shared_regions_no_other_member_dependency(self):
        batch=inputs();batch['edge_valid'][:]=False
        changed={k:v.clone() for k,v in batch.items()};changed['geometry'][:,1]+=20
        model=self.nontrivial(self.model())
        torch.testing.assert_close(model(batch)['depth_mean_m'][:,0],model(changed)['depth_mean_m'][:,0])

    def test_member_permutation_equivariance(self):
        batch=inputs();order=torch.tensor([2,0,1]);keys=set(batch)-{'evidence_tokens','evidence_valid','auxiliary_tokens','auxiliary_valid','doppler_verified'}
        changed={k:v[:,order] if k in keys else v for k,v in batch.items()}
        model=self.nontrivial(self.model());a=model(batch);b=model(changed)
        for name in ('depth_mean_m','depth_std_m','position_3d','candidate_probability'):
            torch.testing.assert_close(a[name][:,order],b[name],atol=1e-5,rtol=1e-5)

    def test_evidence_permutation_invariance(self):
        batch=inputs();order=torch.tensor([3,0,2,1]);changed={k:v.clone() for k,v in batch.items()}
        for key in ('evidence_tokens','evidence_valid'):changed[key]=batch[key][:,order]
        changed['edge_features']=batch['edge_features'][:,:,:,order];changed['edge_valid']=batch['edge_valid'][:,:,:,order]
        model=self.nontrivial(self.model())
        torch.testing.assert_close(model(batch)['depth_mean_m'],model(changed)['depth_mean_m'],atol=1e-5,rtol=1e-5)

    def test_missing_and_empty_inputs_are_finite(self):
        model=self.model()
        for batch in (inputs(e=0),inputs(n=0)):
            out=model(batch)
            for name in ('depth_mean_m','depth_std_m','position_3d','candidate_probability'):self.assertTrue(torch.isfinite(out[name]).all())
        batch=inputs();batch['member_valid'][:,1]=False;batch['candidate_valid'][:,2]=False
        for key in ('roi','candidate_features','edge_features','auxiliary_tokens'):batch[key][:]=float('nan')
        out=model(batch)
        self.assertTrue(torch.isfinite(out['position_3d']).all());self.assertFalse(out['localization_valid'][:,1].any())
        self.assertTrue((out['candidate_probability'][:,2]==0).all())

    def test_unverified_velocity_hypothesis_cannot_change_prediction(self):
        batch=inputs();changed={k:v.clone() for k,v in batch.items()}
        changed['candidate_features'][...,[9,17,20,21]]=1e8;changed['edge_features'][...,1]=-1e8
        model=self.nontrivial(self.model())
        torch.testing.assert_close(model(batch)['depth_mean_m'],model(changed)['depth_mean_m'])

    def test_continuous_residual_can_leave_candidate_interval(self):
        batch=inputs();batch['candidate_depth'][:]=batch['mu'][...,None]
        model=self.model()
        with torch.no_grad():model.residual_head[-1].bias.fill_(2.)
        self.assertTrue((model(batch)['depth_mean_m']>batch['candidate_depth'].max(-1).values).all())

    def test_optimizer_step_and_supervised_projection(self):
        batch=inputs();model=self.model();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        labels=dict(matched=torch.ones(2,3,dtype=torch.bool),target_depth=torch.full((2,3),33.),
            gt_position=torch.tensor([33.,4.,0.]).expand(2,3,3))
        before=model(batch)['depth_mean_m'].detach().clone()
        for _ in range(3):
            optimizer.zero_grad();out=model(batch);loss,terms=localization_loss(out,labels);self.assertEqual(terms['count'],6)
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()));optimizer.step()
        self.assertGreater(float((model(batch)['depth_mean_m']-before).abs().max()),0.)
        labels['matched'][:]=False;zero,terms=localization_loss(model(batch),labels)
        self.assertEqual(terms['count'],0);self.assertEqual(float(zero),0.)

    def test_ground_truth_not_accessed_by_forward(self):
        class ObservationDict(dict):
            def __getitem__(self,key):
                if key.startswith(('gt','target')):raise AssertionError('GT read in model')
                return super().__getitem__(key)
        batch=ObservationDict(inputs());batch['gt_position']='poison';batch['target_depth']='poison'
        self.model()(batch)


if __name__=='__main__':unittest.main()
