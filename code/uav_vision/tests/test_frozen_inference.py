"""All-data frozen inference: one model, independent episodes, flat outputs."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from uav_vision.scripts import frozen_inference as frozen,workflow,module_outputs
from uav_vision.scripts.features import atomic_json
from uav_vision.scripts.dinov3_detector import sha256
from uav_vision.scripts.model import DepthHead
from uav_vision.scripts.member_visualization import render_members,visualization_status


class AllEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.data=self.root/'data';self.baseline=self.root/'baseline';self.baseline.mkdir()
        self.results=self.root/'results';self.weights=self.root/'detector.pt';self.weights.write_bytes(b'frozen detector')
        self.config=dict(data_root=str(self.data),detector_weights=str(self.weights),confidence=.8,match_iou=.5,output=str(self.baseline))
        atomic_json(self.baseline/'run_config.json',dict(config=self.config))
        torch.manual_seed(123);model=DepthHead();torch.save(dict(schema='visual_ray_depth_head_v1',model=model.state_dict(),config=dict(sigma_floor_m=.1)),self.baseline/'best.pt')
        episodes={};splits={}
        for i,split in enumerate(('train','val','test'),1):
            name=f'episode_{i:06d}';splits[split]=[name];folder=self.data/name;(folder/'rgb').mkdir(parents=True);(folder/'echoes').mkdir()
            frames=[];rgb=[]
            for fid in range(2):
                source=folder/f'rgb/frame_{fid:05d}.png';Image.new('RGB',(100,100),'black').save(source);st=source.stat()
                rgb.append(dict(path=str(source.relative_to(folder)),device=st.st_dev,inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns))
                frames.append(dict(frame_idx=fid,rgb_path=rgb[-1]['path'],camera=dict(camera_position_ned=[0,0,0],camera_orientation_wxyz=[1,0,0,0]),
                    group=dict(ids=['GT_DO_NOT_LEAK'],bboxes_xywh=[[40,40,20,20]],positions_ned=[[30,0,0]])))
            (folder/'frames.jsonl').write_text('\n'.join(map(json.dumps,frames)))
            atomic_json(folder/'metadata.json',dict(status='complete',frame_count=2,resolution=[100,100],reported_camera_fov_deg=90.,frame_interval_s=.5))
            atomic_json(folder/'echoes/metadata.json',dict(station_position_ned_m=[0,0,0],array_basis_in_ned=np.eye(3).tolist()))
            episodes[name]=dict(frames=2,rgb=rgb,files={f:sha256(folder/f) for f in ('metadata.json','frames.jsonl')})
        atomic_json(self.data/'protocol.json',dict(episodes=episodes,splits=splits))
        self.roi=self.root/'shared.npz';np.savez(self.roi,boxes=np.array([[40,40,60,60]],np.float32),scores=np.array([.9]),roi=np.ones((1,1024),np.float32))
        atomic_json(self.roi.with_suffix('.json'),dict(sha256=sha256(self.roi),identity=dict(source_rgb=str(self.data/'episode_000001/rgb/frame_00000.png'))))
        self.observation=dict(key='fixture',file=str(self.roi),boxes=np.array([[40,40,60,60]],np.float32),scores=np.array([.9]),roi=np.ones((1,1024),np.float32))

    def test_all_episodes_flat_export_and_pictures_then_reuse(self):
        with ExitStack() as stack:
            store=stack.enter_context(patch.object(frozen,'ObservationStore'));store.return_value.get.return_value=self.observation
            direct=stack.enter_context(patch('uav_vision.scripts.shared_observations.ObservationStore'));direct.return_value.get.return_value=self.observation
            output=frozen.run(self.baseline,self.results,workers=2)
            self.assertTrue(frozen.complete(output,json.loads((output/'manifest.json').read_text())))
            paths=frozen.episode_paths(output);self.assertEqual(len(paths),3)
            for p in paths:
                rows=list(map(json.loads,p.read_text().splitlines()))
                self.assertEqual(rows[0]['observations'][0]['track_id'],1)
                self.assertNotIn('GT_DO_NOT_LEAK',p.read_text())
            with patch.object(frozen,'load_head',side_effect=AssertionError('Do not infer twice')):
                self.assertEqual(frozen.run(self.baseline,self.results),output)
            exported=module_outputs.export_modules(self.baseline,output,None,self.results)
            for m in module_outputs.MODULES:
                predictions=module_outputs.module_folder(exported,m)/'predictions'
                self.assertEqual(sorted(p.name for p in predictions.iterdir()),[f'episode_{i:06d}' for i in range(1,4)])
            association=json.loads((module_outputs.module_folder(exported,'association')/'predictions/episode_000001/frames.jsonl').read_text().splitlines()[1])
            localization=json.loads((module_outputs.module_folder(exported,'localization')/'predictions/episode_000001/frames.jsonl').read_text().splitlines()[1])
            self.assertEqual(association['members'][0]['track_uid'],localization['observations'][0]['track_uid'])
            self.assertEqual(association['members'][0]['association_method'],'image_center_size_velocity_hungarian_v2')
            counts=render_members(output,self.results,self.config,workers=2);self.assertEqual(counts['frames'],6)
            self.assertEqual(visualization_status(output,self.results,self.config)['status'],'complete')
            for m in ('association','localization'):
                self.assertTrue((self.results/m/'visualizations/episode_000003/frame_00000.png').is_file())
                self.assertFalse((self.results/m/'visualizations/dev').exists())
            with patch('uav_vision.scripts.member_visualization.save_image',side_effect=AssertionError('Do not redraw')):
                render_members(output,self.results,self.config,workers=2)

    def test_deleted_episode_is_pending_and_only_that_episode_is_repaired(self):
        with patch.object(frozen,'ObservationStore') as store:
            store.return_value.get.return_value=self.observation
            output=frozen.run(self.baseline,self.results,workers=1)
            missing=output/'episodes/episode_000003/frames.jsonl';missing.unlink()
            self.assertEqual(frozen.status(self.baseline,self.results)['status'],'pending')
            original=frozen.export_episode;calls=[]
            def export(*args):calls.append(args[1]);return original(*args)
            with patch.object(frozen,'export_episode',side_effect=export):frozen.run(self.baseline,self.results,workers=1)
            self.assertEqual(calls,['episode_000003'])

    def test_default_workflow_uses_all_episode_inference_without_oof(self):
        args=workflow.arguments([])
        with patch.object(workflow,'baseline_status',return_value=dict(status='complete')),patch.object(workflow,'feature_status',return_value=dict(status='complete')), \
             patch.object(workflow.frozen_inference,'run',return_value=self.root/'frozen') as run,patch.object(workflow,'finish_outputs',return_value=0) as finish, \
             patch.object(workflow.runtime_resources,'run',side_effect=AssertionError('No OOF or training allowed')):
            self.assertEqual(workflow.execute(args,self.config),0)
            run.assert_called_once();finish.assert_called_once()
