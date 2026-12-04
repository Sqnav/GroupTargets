import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from uav_vision.scripts.phase15.selfcheck import run_checks
from uav_vision.scripts.phase15.pipeline import export_episode
from uav_vision.scripts.phase15.data import FeatureStore
from uav_vision.scripts.phase15.oof import train_fold


class Phase15Tests(unittest.TestCase):
    def test_group_contracts(self):self.assertEqual(run_checks()['passed'],10)

    def test_TEST_episode_read_rejected_before_io(self):
        store=object.__new__(FeatureStore);store.splits=dict(train=['train'],val=['dev'],test=['test'])
        with self.assertRaisesRegex(ValueError,'TEST access prohibited'):store.episode('test')

    def test_export_is_invariant_to_GT_and_contains_no_GT(self):
        class Store:
            detector_sha='frozen-detector'
            def episode(self,name):return self.data,self.meta,self.frames
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=Store();store.root=root
            folder=root/'episode_000001/echoes';folder.mkdir(parents=True)
            (folder/'metadata.json').write_text(json.dumps(dict(station_position_ned_m=[0,0,0],array_basis_in_ned=np.eye(3).tolist())))
            store.meta=dict(resolution=[100,100],reported_camera_fov_deg=90.,frame_interval_s=.5)
            store.frames=[dict(frame_idx=0,group=dict(positions_ned=[[999,999,999]],ids=['secret']))]
            store.data=dict(roi=torch.ones(2,1024),geometry=torch.zeros(2,12),origins=torch.zeros(2,3),
                directions=torch.tensor([[1.,0,0],[1.,0,0]]),rho=torch.tensor([1000.,2000.]),positions=torch.ones(2,3)*999,
                matched=torch.ones(2,dtype=torch.bool),records=[dict(frame_index=0,detection_id=i,bbox_xyxy=[10+i*30,10,20+i*30,20],score=.9,target_id='secret') for i in range(2)])
            with patch('uav_vision.scripts.phase15.pipeline.predict',return_value=(np.array([10.,20.]),np.ones(2))):
                with patch('uav_vision.scripts.phase15.pipeline.tqdm') as progress:
                    export_episode(store,'episode_000001',None,'cpu',dict(scale=2.),'head',root/'first',None,progress,'dev')
                    store.data['rho']*=100;store.data['positions']*=100;store.data['matched'][:]=False
                    store.frames[0]['group']=dict(positions_ned=[[-999,-999,-999]],ids=['changed'])
                    for r in store.data['records']:r['target_id']='changed'
                    export_episode(store,'episode_000001',None,'cpu',dict(scale=2.),'head',root/'second',None,progress,'dev')
            a=json.loads((root/'first/dev/episode_000001/frames.jsonl').read_text())
            b=json.loads((root/'second/dev/episode_000001/frames.jsonl').read_text())
            self.assertEqual(a,b)
            self.assertNotIn('target_id',a['observations'][0]);self.assertFalse(a['observations'][0]['velocity_valid'])
            self.assertEqual(a['observations'][0]['depth_std_m'],2.)

    def test_oof_fit_and_calibration_exclude_heldout(self):
        config=json.loads((Path(__file__).parents[1]/'configs/depth.json').read_text())
        held=['episode_0','episode_1'];names=[f'episode_{i}' for i in range(10)]
        accessed=[]
        class Store:
            detector_sha='detector';run=dict(feature_fingerprint='features')
            def tensors(self,selected):
                accessed.extend(selected)
                assert not set(selected)&set(held)
                return dict(roi=torch.ones(len(selected),1024),geometry=torch.zeros(len(selected),12),rho=torch.full((len(selected),),30.))
        store=Store();store.config=config
        with tempfile.TemporaryDirectory() as tmp,patch('uav_vision.scripts.phase15.oof.FeatureStore',return_value=store):
            path=Path(tmp)/'fold.pt';train_fold('unused',path,held,names,1,'cpu')
            saved=torch.load(path,weights_only=False)
            self.assertEqual(set(accessed),set(names)-set(held))
            self.assertFalse(set(saved['fit_episodes'])&set(saved['calibration']['fit_episode_ids']))
            self.assertEqual(saved['heldout_episodes'],held)


if __name__=='__main__':unittest.main()
