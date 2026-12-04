import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from uav_vision.scripts.geometry import camera_geometry,projected_depth,match_boxes
from uav_vision.scripts.model import DepthHead,loss_terms,localize
from uav_vision.scripts import train

ROOT=Path(__file__).resolve().parents[1]


class DepthTests(unittest.TestCase):
    def test_global_extraction_counts_include_all_workers_and_cache_hits(self):
        from uav_vision.scripts.progress import ExtractionProgress
        with tempfile.TemporaryDirectory() as directory:
            with patch('uav_vision.scripts.progress.dist.barrier'), \
                    patch('uav_vision.scripts.progress.tqdm') as bars:
                bars.return_value.n=0
                with ExtractionProgress(directory,0,2,15,3) as first:
                    with ExtractionProgress(directory,1,2,15,3) as second:
                        first.advance(frames=10,episodes=2,reused_frames=5)
                        second.advance(frames=5,episodes=1)
                        self.assertEqual(first.totals(),dict(frames=15,episodes=3,reused_frames=5))
                self.assertEqual(bars.call_count,1)
                self.assertEqual(bars.call_args.kwargs['total'],15)

    def test_loss_display_is_sample_weighted_and_detached(self):
        from uav_vision.scripts.progress import global_loss_stats
        loss=torch.tensor(1.,requires_grad=True)
        # Local two samples: loss=1; remote one sample: loss=7 -> global loss=3.
        with patch('uav_vision.scripts.progress.dist.all_reduce',
                   side_effect=lambda values:values.add_(torch.tensor([7.,4.,3.,1.]))):
            stats=global_loss_stats(loss,loss*.6,loss*.4,2,2)
        self.assertFalse(stats.requires_grad)
        self.assertEqual(float(stats[0]/stats[3]),3.)
        self.assertIsNone(loss.grad)

    def test_scheduler_gpu_argument_reaches_launcher_not_workers(self):
        import runtime_resources
        from uav_vision.scripts import launch
        rows=[dict(index=i,uuid=f'GPU-test-{i}',util=util,free_mib=32768,total_mib=49152)
              for i,util in [(4,35),(0,49),(1,51)]]
        with tempfile.TemporaryDirectory() as directory:
            command=[sys.executable,'-m','uav_vision.scripts.launch',
                     '--config',str(ROOT/'configs/depth.json'),'--output',directory]
            def child(cmd,env):
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-test-4,GPU-test-0')
                self.assertEqual(cmd[-2:],['--gpus',env['CUDA_VISIBLE_DEVICES']])
                with patch.dict(os.environ,env,clear=True), patch.object(launch.torch.cuda,'device_count',return_value=2), \
                        patch.object(launch.subprocess,'call',return_value=0) as call:
                    self.assertEqual(launch.main(cmd[3:]),0)
                    worker=call.call_args.args[0]
                    self.assertIn('--nproc_per_node=2',worker)
                    self.assertNotIn('--gpus',worker)
                    start=worker.index('uav_vision.scripts.train')+1
                    self.assertEqual(train.arguments(worker[start:]).output,directory)
                return 0
            with patch.dict(os.environ,{},clear=True), patch.object(runtime_resources,'PROJECT',Path(directory)), \
                    patch.object(runtime_resources,'sampled_query',return_value=rows), \
                    patch.object(runtime_resources,'child_run',side_effect=child):
                self.assertEqual(runtime_resources.run('training',command),0)

    def test_ray_projection_not_euclidean_range(self):
        rho=projected_depth([[10,3,0]],[[0,0,0]],[[1,0,0]])
        self.assertEqual(float(rho[0]),10)
        self.assertNotEqual(float(rho[0]),float(np.linalg.norm([10,3,0])))
        with self.assertRaises(ValueError):projected_depth([10,3,0],[0,0,0],[2,0,0])

    def test_camera_optical_origin_and_rotation(self):
        frame=dict(camera=dict(camera_position_ned=[1,2,3],camera_orientation_wxyz=[2**-.5,0,0,2**-.5]),
                   observer=dict(position_ned=[99,99,99]))
        geometry,origins,rays=camera_geometry([[45,45,55,55]],frame,
            dict(resolution=[100,100],fov_deg=80,reported_camera_fov_deg=90))
        np.testing.assert_allclose(origins,[[1,2,3]])
        np.testing.assert_allclose(rays,[[0,1,0]],atol=1e-12)
        self.assertEqual(geometry.shape,(1,12))

    def test_matching_one_to_one_and_no_false_label(self):
        matches=match_boxes([[10,10,20,20],[10,10,20,20],[80,80,90,90]],[[10,10,10,10]],.5)
        self.assertEqual(len(matches),1)
        self.assertEqual(matches[0][1],0)
        self.assertEqual(match_boxes([],[[10,10,10,10]],.5),[])

    def test_positive_outputs_gradients_and_reconstruction(self):
        model=DepthHead();roi=torch.randn(4,1024);geometry=torch.randn(4,12)
        config=dict(huber_delta_m=5.,lambda_huber=1.,lambda_nll=.1)
        mu,sigma=model(roi,geometry)
        self.assertTrue((mu>0).all());self.assertTrue((sigma>=.1).all())
        loss,_,_=loss_terms(mu,sigma,torch.tensor([10.,20.,30.,40.]),config)
        loss.backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
        origin=torch.ones(4,3);rays=torch.tensor([[1.,0.,0.]]).repeat(4,1)
        mu,sigma,position=localize(model,roi,geometry,origin,rays)
        torch.testing.assert_close(position[:,0],mu+1)
        torch.testing.assert_close(position[:,1:],torch.ones(4,2))

    def test_training_save_resume_and_export(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cache=root/'cache';cache.mkdir()
            config=json.loads((ROOT/'configs/depth.json').read_text())
            weights=root/'detector.pt';weights.write_bytes(b'synthetic frozen detector')
            config.update(output=str(root/'out'),epochs=1,batch_per_gpu=4,detector_weights=str(weights))
            config_path=root/'config.json';config_path.write_text(json.dumps(config))
            splits={role:[role] for role in ('train','val','test')}
            for name in splits:
                n=8
                values=dict(roi=torch.randn(n,1024),geometry=torch.randn(n,12),origins=torch.zeros(n,3),
                    directions=torch.tensor([[1.,0.,0.]]).repeat(n,1),rho=torch.full((n,),30.),
                    positions=torch.tensor([[30.,2.,0.]]).repeat(n,1),matched=torch.tensor([True]*7+[False]),
                    records=[dict(episode=name,frame_index=0,detection_id=i,target_id=str(i) if i<7 else None) for i in range(n)],
                    counts=dict(frames=1,gt=7,detected=8,matched=7,false_positives=1,missed=0))
                torch.save(values,cache/f'{name}.pt')
            args=SimpleNamespace(config=config_path,output=None,epochs=None,batch_per_gpu=None,detector_weights=None,
                max_episodes_per_split=None,device='cpu',extract_only=False)
            with patch.object(train,'prepare_cache',return_value=(cache,splits,'test-fixture')):
                train.run(args)
                before=(root/'out/last.pt').read_bytes()
                train.run(args)
            self.assertEqual(before,(root/'out/last.pt').read_bytes())
            checkpoint=torch.load(root/'out/best.pt',weights_only=False)
            self.assertFalse(any(k.startswith('backbone') for k in checkpoint['model']))
            predictions=[json.loads(line) for line in (root/'out/test_predictions.jsonl').read_text().splitlines()]
            self.assertEqual(len(predictions),8)
            self.assertIsNone(predictions[-1]['rho_gt_m'])
            report=json.loads((root/'out/metrics.json').read_text())
            self.assertEqual(report['test']['counts']['false_positives'],1)
            self.assertAlmostEqual(report['test']['ray_lateral_floor_m'],2.)


if __name__=='__main__':unittest.main()
