"""Small CPU optimizer/resume/export checks; no production data are opened."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
try:
    import torch
    from multimodal_fusion.localization import run
    from multimodal_fusion.scripts.common import atomic_json,digest,sha_file
    from test_localization_models import inputs
except ImportError:
    torch=None


class TinyFrames:
    def __init__(self):
        self.samples=[]
        batch=inputs(n=2,e=3,b=2)
        for i in range(2):
            frame={k:v[i].clone() for k,v in batch.items()}
            gt=torch.tensor([[33.,0,0],[33.,0,0]])
            self.samples.append(dict(inputs=frame,labels=dict(target_depth=gt[:,0],gt_position=gt,matched=torch.ones(2,dtype=torch.bool)),
                metadata=dict(episode_id=f'episode_{i+1:06d}',frame_idx=0,physical_time_s=0.,track_ids=[1,2],
                    detection_uids=[f'{i}:a',f'{i}:b'],detection_count=2,gt_count=2,group_size=2,visible_fraction=1.)))
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):return self.samples[i]


@unittest.skipIf(torch is None,'PyTorch is needed for training tests')
class LocalizationTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def config(self):
        p=Path(__file__).resolve().parents[1]/'configs/localization.json'
        return {**json.loads(p.read_text()),'epochs':2,'batch_size':2,'loader_workers':0,'hidden_dim':16,'bootstrap_replicates':10}

    def test_two_models_equal_budget_resume_and_gt_free_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=TinyFrames();config=self.config();binding=dict(inputs='synthetic',config=config)
            original=run.epoch_pass;calls=[]
            def interrupted(*a,**kw):
                calls.append(1)
                if len(calls)==3:raise RuntimeError('simulated interruption')
                return original(*a,**kw)
            with patch.object(run,'epoch_pass',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'interruption'):
                    run.train_variant('B1',data,data,root,config,binding,torch.device('cpu'))
            saved=run.checkpoint_load(root/'B1/last.pt',{**binding,'variant':'B1'})
            self.assertEqual(saved['epoch'],1)
            models={}
            for name in ('B1','B2'):
                models[name],_=run.train_variant(name,data,data,root,config,binding,torch.device('cpu'))
                saved=run.checkpoint_load(root/name/'last.pt',{**binding,'variant':name})
                self.assertEqual(saved['epoch'],2);self.assertEqual(len(saved['history']),2)
            self.assertEqual(sum(p.numel() for p in models['B1'].parameters()),sum(p.numel() for p in models['B2'].parameters()))
            before=sha_file(root/'B1/last.pt')
            run.train_variant('B1',data,data,root,config,binding,torch.device('cpu'))
            self.assertEqual(before,sha_file(root/'B1/last.pt'))
            result=run.evaluate_models(models,data,root,config,torch.device('cpu'))
            self.assertEqual(set(result['models']),{'B0','B1','B2'})
            self.assertEqual(result['paired_comparisons']['B2_minus_B1']['episode_count'],2)
            prediction=json.loads((root/'B2/validation_predictions.jsonl').read_text().splitlines()[0])
            self.assertNotIn('gt_ids',prediction);self.assertNotIn('gt_position',prediction)
            self.assertEqual(len(prediction['track_ids']),len(prediction['position_3d']))
            with self.assertRaisesRegex(ValueError,'changed'):
                run.checkpoint_load(root/'B1/last.pt',{**binding,'variant':'B2'})

    def test_protocol_gate_requires_train_only_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'manifest.json'
            for sigma in (dict(status='uncalibrated'),dict(status='calibrated',validation_used_for_fit=True)):
                manifest=dict(acceptance=dict(sigma=sigma));manifest['content_sha256']=digest(manifest);atomic_json(path,manifest)
                with self.assertRaises(ValueError):run.accepted_protocol(path)
            manifest=dict(acceptance=dict(sigma=dict(status='calibrated',validation_used_for_fit=False)))
            manifest['content_sha256']=digest(manifest);atomic_json(path,manifest)
            self.assertEqual(run.accepted_protocol(path)['acceptance']['sigma']['status'],'calibrated')


if __name__=='__main__':unittest.main()
