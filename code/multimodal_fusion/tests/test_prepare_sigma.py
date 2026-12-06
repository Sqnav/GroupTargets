"""Small OOF/calibration fixtures: no production cache, detector or GPU access."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.protocol import prepare_sigma
from multimodal_fusion.scripts.common import atomic_json,digest,sha_file
try:import torch
except ImportError:torch=None


def fixture(root):
    visual=root/'vision';baseline=visual/'localization/training';phase=root/'frozen';data=root/'data'
    baseline.mkdir(parents=True);phase.mkdir();data.mkdir()
    public=visual/'localization/prediction_results/current';public.mkdir(parents=True)
    (baseline/'best.pt').write_bytes(b'current depth head');detector=root/'detector.pt';detector.write_bytes(b'current detector')
    atomic_json(data/'protocol.json',dict(schema='fixture',episodes={}))
    split=dict(splits=dict(train=['e1','e2','e3','e4'],validation=['v1']),capture_protocol_sha256=sha_file(data/'protocol.json'))
    path=root/'splits.json';atomic_json(path,split)
    feature_binding=dict(detector_sha256=sha_file(detector),protocol_sha256=sha_file(data/'protocol.json'),splits=split['splits'])
    fingerprint=digest(feature_binding);cache=baseline/'features'/fingerprint[:16];cache.mkdir(parents=True)
    atomic_json(cache/'manifest.json',dict(binding=feature_binding))
    for name in split['splits']['train']:
        (cache/(name+'.pt')).write_bytes(name.encode())
        atomic_json(cache/(name+'.json'),dict(fingerprint=fingerprint,sha256=sha_file(cache/(name+'.pt'))))
    atomic_json(baseline/'run_config.json',dict(config=dict(data_root=str(data),detector_weights=str(detector)),feature_fingerprint=fingerprint))
    atomic_json(phase/'manifest.json',dict(checkpoint_sha=sha_file(baseline/'best.pt'),detector_sha=sha_file(detector),protocol_sha256=sha_file(data/'protocol.json')))
    atomic_json(public/'manifest.json',dict(phase_output=str(phase)))
    return visual,path,baseline,cache,detector


class SigmaPlanTests(unittest.TestCase):
    def test_plan_sources_are_train_only(self):
        with tempfile.TemporaryDirectory() as temp:
            visual,splits,_,cache,_=fixture(Path(temp))
            binding,_,train,_=prepare_sigma.plan(visual,splits,1,2)
            self.assertEqual(train,['e1','e2','e3','e4'])
            self.assertIn(str((cache/'e1.pt').resolve()),binding['sources'])
            self.assertNotIn(str((cache/'v1.pt').resolve()),binding['sources'])

    def test_changed_model_or_feature_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            visual,splits,baseline,cache,_=fixture(Path(temp))
            (cache/'e1.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'feature cache changed'):prepare_sigma.plan(visual,splits,1,2)
            (baseline/'best.pt').write_bytes(b'different checkpoint')
            with self.assertRaisesRegex(ValueError,'head differs'):prepare_sigma.plan(visual,splits,1,2)

    def test_check_only_missing_outputs_does_not_construct_training_store(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);visual,splits,_,_,_=fixture(root)
            args=argparse.Namespace(visual_root=visual,splits=splits,oof_epochs=1,oof_folds=2,sigma_output=root/'output',check_only=True,device='cuda')
            self.assertEqual(prepare_sigma.run(args),1);self.assertFalse(args.sigma_output.exists())


@unittest.skipIf(torch is None,'PyTorch is required for OOF training smoke')
class SigmaTrainingTests(unittest.TestCase):
    def test_train_only_crossfit_certificate_and_reuse(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);visual,splits,baseline,_,_=fixture(root)
            binding,_,names,split=prepare_sigma.plan(visual,splits,1,2)
            calls=[]
            class Store:
                def __init__(self,baseline):
                    self.splits=split['splits'];self.detector_sha=binding['detector_sha']
                    self.config=dict(seed=7,sigma_floor_m=.1,learning_rate=.01,weight_decay=0.)
                def tensors(self,episode_names):
                    if not set(episode_names)<=set(names):raise AssertionError('Validation reached OOF training')
                    calls.append(list(episode_names));count=2*len(episode_names)
                    return dict(roi=torch.ones(count,2),geometry=torch.ones(count,1),rho=torch.ones(count)*3.)
            class Head(torch.nn.Module):
                def __init__(self,floor):super().__init__();self.layer=torch.nn.Linear(3,2)
                def forward(self,roi,geometry):
                    x=self.layer(torch.cat((roi,geometry),dim=1));return x[:,0],torch.nn.functional.softplus(x[:,1])+.1
            def loss(mu,sigma,target,config):
                value=torch.nn.functional.huber_loss(mu,target)
                return value,value,value*0
            def predict(head,data,device):
                with torch.no_grad():mu,sigma=head(data['roi'].to(device),data['geometry'].to(device))
                return mu.cpu().numpy(),sigma.cpu().numpy()
            def module(**values):
                value=types.ModuleType('fixture');value.__dict__.update(values);return value
            replacements={
                'uav_vision.scripts.phase15.data':module(FeatureStore=Store,predict=predict),
                'uav_vision.scripts.phase15.oof':module(folds=lambda train,n:[train[i::n] for i in range(n)]),
                'uav_vision.scripts.model':module(DepthHead=Head,loss_terms=loss),
                'uav_vision.scripts.features':module(atomic_torch=lambda path,value:torch.save(value,path)),
            }
            args=argparse.Namespace(visual_root=visual,splits=splits,oof_epochs=1,oof_folds=2,sigma_output=root/'output',check_only=False,device='cpu')
            with patch.dict(sys.modules,replacements):self.assertEqual(prepare_sigma.run(args),0)
            certificate=json.loads((args.sigma_output/'sigma_calibration.json').read_text())
            self.assertFalse(certificate['validation_used_for_fit']);self.assertEqual(certificate['fit_episode_ids'],names)
            self.assertEqual(certificate['sample_count'],8)
            for fold in range(2):
                receipt=json.loads((args.sigma_output/f'fold_{fold}/complete.json').read_text())
                self.assertFalse(set(receipt['fit_episode_ids'])&set(receipt['heldout_episode_ids']))
                self.assertEqual(set(receipt['fit_episode_ids'])|set(receipt['heldout_episode_ids']),set(names))
            before=len(calls)
            with patch.dict(sys.modules,replacements):self.assertEqual(prepare_sigma.run(args),0)
            self.assertEqual(before,len(calls))
            args.check_only=True;self.assertEqual(prepare_sigma.run(args),0)


if __name__=='__main__':unittest.main()
