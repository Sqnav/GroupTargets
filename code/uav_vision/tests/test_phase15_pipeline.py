"""End-to-end Phase 1.5 smoke checks using only synthetic /tmp data."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from uav_vision.scripts.model import DepthHead
from uav_vision.scripts.phase15 import pipeline
from uav_vision.scripts.dinov3_detector import sha256


class SyntheticStore:
    """Every read is tracked; no real dataset or checkpoint is opened."""
    def __init__(self, root):
        self.root = root/'data'
        self.config = dict(seed=7, sigma_floor_m=.1, learning_rate=.001,
            weight_decay=.0001, huber_delta_m=5., lambda_huber=1., lambda_nll=.1)
        self.run = dict(feature_fingerprint='synthetic-feature-fingerprint')
        self.detector_sha = 'synthetic-detector'
        self.splits = dict(train=[f'episode_{i:06d}' for i in range(6)],
                           val=['episode_000100','episode_000101'], test=['episode_999999'])
        self.protocol = dict(episodes={name:dict(frames=2) for names in self.splits.values() for name in names})
        self.accessed = []
        self.meta = dict(resolution=[100,100], reported_camera_fov_deg=90.,frame_interval_s=.5)
        for name in self.splits['train']+self.splits['val']:
            directory=self.root/name/'echoes';directory.mkdir(parents=True)
            (directory/'metadata.json').write_text(json.dumps(dict(
                station_position_ned_m=[0,0,0], array_basis_in_ned=np.eye(3).tolist())))

    def episode(self, name):
        if name not in self.splits['train']+self.splits['val']:
            raise AssertionError('TEST was accessed')
        self.accessed.append(name)
        boxes=[[30.,45.,40.,55.],[60.,45.,70.,55.]]
        rays=np.array([[1.,-.3,0.],[1.,.3,0.]],dtype=np.float32)
        rays/=np.linalg.norm(rays,axis=1,keepdims=True)
        positions=rays*30.
        generator=torch.Generator().manual_seed(int(name.split('_')[-1])+1)
        data=dict(roi=torch.randn(4,1024,generator=generator),geometry=torch.zeros(4,12),
            origins=torch.zeros(4,3),directions=torch.tensor(np.tile(rays,(2,1))),
            positions=torch.tensor(np.tile(positions,(2,1))),rho=torch.full((4,),30.),
            matched=torch.ones(4,dtype=torch.bool),records=[])
        frames=[]
        for frame in range(2):
            frames.append(dict(frame_idx=frame,camera=dict(camera_position_ned=[0,0,0]),
                group=dict(ids=['a','b'],asset_ids=['fixture_a','fixture_b'],
                    positions_ned=positions.tolist(),bboxes_xywh=[[30,45,10,10],[60,45,10,10]])))
            for i,box in enumerate(boxes):
                data['records'].append(dict(frame_index=frame,detection_id=i,bbox_xyxy=box,score=.95,target_id=['a','b'][i]))
        return data,self.meta,frames

    def tensors(self,names):
        values=[self.episode(name)[0] for name in names]
        return {key:torch.cat([value[key][value['matched']] for value in values]) for key in ('roi','geometry','rho')}


class Phase15PipelineSmoke(unittest.TestCase):
    def fixture(self, root):
        store=SyntheticStore(root)
        baseline=root/'baseline';baseline.mkdir()
        (baseline/'run_config.json').write_text(json.dumps(dict(config=store.config,**store.run)))
        (baseline/'.training.lock').touch()
        model=DepthHead()
        torch.save(dict(schema='visual_ray_depth_head_v1',config=store.config,model=model.state_dict(),
            feature_fingerprint=store.run['feature_fingerprint'],detector_weights_sha256=store.detector_sha),baseline/'best.pt')
        package=root/'package';(package/'docs').mkdir(parents=True)
        return store,baseline,package

    def patches(self,root,store,package):
        stack=ExitStack()
        stack.enter_context(patch.object(pipeline,'PROJECT',root))
        stack.enter_context(patch.object(pipeline,'PACKAGE',package))
        stack.enter_context(patch.object(pipeline,'source_hashes',return_value={'fixture.py':'fixed'}))
        stack.enter_context(patch.object(pipeline,'FeatureStore',return_value=store))
        stack.enter_context(patch('uav_vision.scripts.phase15.oof.FeatureStore',return_value=store))
        return stack

    def test_full_oof_export_resume_and_artifact_integrity(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root=Path(directory);store,baseline,package=self.fixture(root)
            args=['--phase15','--device','cpu','--baseline',str(baseline),'--oof-folds','2','--oof-epochs','1']
            with self.patches(root,store,package):
                self.assertEqual(pipeline.main(args),0)
                output=next((root/'results/uav_vision/localization/validation_oof_cache').iterdir())
                self.assertTrue((output/'complete.json').is_file())
                self.assertEqual(len(list((output/'dev').glob('*/frames.jsonl'))),2)
                self.assertEqual(len(list((output/'train_oof').glob('*/frames.jsonl'))),6)
                self.assertEqual(len(list((output/'oof').glob('fold_*.pt'))),2)
                self.assertNotIn('episode_999999',store.accessed)
                for path in (output/'oof').glob('fold_*.pt'):
                    saved=torch.load(path,weights_only=False)
                    held=set(saved['heldout_episodes']);fit=set(saved['fit_episodes']);cal=set(saved['calibration']['fit_episode_ids'])
                    self.assertFalse(held&fit or held&cal or fit&cal)
                    for episode in held:
                        frames=[json.loads(line) for line in (output/'train_oof'/episode/'frames.jsonl').read_text().splitlines()]
                        self.assertEqual(len(frames),2)
                        for frame in frames:
                            for observation in frame['observations']:
                                self.assertEqual(observation['checkpoint_sha'],sha256(path))
                                self.assertNotIn('target_id',observation)
                fold_hashes={str(path):sha256(path) for path in (output/'oof').glob('fold_*.pt')}
                (output/'complete.json').unlink()  # Simulate interruption before final completion marker.
                with patch('uav_vision.scripts.phase15.oof.torch.optim.AdamW',
                           side_effect=AssertionError('Completed OOF folds must not retrain')):
                    self.assertEqual(pipeline.main(args),0)
                self.assertEqual(fold_hashes,{path:sha256(path) for path in fold_hashes})
                previous_reads=len(store.accessed)
                self.assertEqual(pipeline.main(args),0)
                self.assertEqual(len(store.accessed),previous_reads)
                report=output/'acceptance.json';report.write_text(report.read_text()+'\n')
                with self.assertRaisesRegex(ValueError,'Completed artifact changed'):
                    pipeline.main(args)

    def test_active_baseline_training_blocks_phase15(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root=Path(directory);store,baseline,package=self.fixture(root)
            with (baseline/'.training.lock').open('a+') as lock, self.patches(root,store,package):
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaisesRegex(SystemExit,'Baseline training is active'):
                    pipeline.main(['--phase15','--device','cpu','--baseline',str(baseline),'--dev-only'])
                self.assertEqual(store.accessed,[])

    def test_shared_scheduler_uuid_injection_and_dev_only(self):
        import runtime_resources
        rows=[dict(index=i,uuid=f'GPU-fixture-{i}',util=util,free_mib=32768,total_mib=49152)
              for i,util in [(4,35),(0,49)]]
        with tempfile.TemporaryDirectory(dir='/tmp') as directory:
            root=Path(directory);store,baseline,package=self.fixture(root)
            command=[sys.executable,'-m','uav_vision.scripts.phase15.pipeline',
                '--phase15','--baseline',str(baseline),'--dev-only','--oof-folds','2']
            def child(cmd,env):
                self.assertEqual(cmd[-2:],['--gpus','GPU-fixture-4,GPU-fixture-0'])
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-fixture-4,GPU-fixture-0')
                # Validate the scheduler/CLI boundary while keeping this smoke CPU-only.
                with patch.dict(os.environ,env,clear=True):
                    return pipeline.main(cmd[3:]+['--device','cpu'])
            with self.patches(root,store,package),patch.dict(os.environ,{},clear=True), \
                    patch.object(runtime_resources,'PROJECT',root), \
                    patch.object(runtime_resources,'sampled_query',return_value=rows), \
                    patch.object(runtime_resources,'child_run',side_effect=child), \
                    patch.object(pipeline,'fold_worker') as folds:
                self.assertEqual(runtime_resources.run('training',command),0)
                folds.assert_not_called()
                output=next((root/'results/uav_vision/localization/validation_oof_cache').iterdir())
                self.assertFalse((output/'train_oof').exists())
                self.assertEqual(set(store.accessed),set(store.splits['val']))
                self.assertTrue((package/'docs/VISION_TO_GROUP_STATE_REPORT_CN.md').is_file())


if __name__=='__main__':unittest.main()
