import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from uav_vision.scripts.member_visualization import IdentityAudit,render_members,visualization_status
from uav_vision.scripts.features import atomic_json
from uav_vision.scripts.dinov3_detector import sha256
from uav_vision.tests.test_module_outputs import ModuleOutputTests
from uav_vision.scripts import module_outputs as modules


class IdentityTests(unittest.TestCase):
    def test_initial_new_and_low_confidence_are_not_gt_identity_failures(self):
        audit=IdentityAudit();truth={'ids':['a']}
        self.assertEqual(audit.update(0,[{'track_id':1}],truth,[(0,0)])[0],{})
        self.assertEqual(audit.update(1,[{'track_id':1}],truth,[(0,0)])[0],{})
        self.assertEqual(audit.update(2,[{'track_id':2}],{'ids':['b']},[(0,0)])[0],{})

    def test_switch_and_fragmentation(self):
        audit=IdentityAudit();truth={'ids':['a','b']}
        audit.update(0,[{'track_id':1},{'track_id':2}],truth,[(0,0),(1,1)])
        errors,counts=audit.update(1,[{'track_id':2},{'track_id':1}],truth,[(0,0),(1,1)])
        self.assertEqual(counts['id_switches'],2);self.assertIn('track_fragmentation',errors[0])


class UnifiedExportTests(ModuleOutputTests):
    def test_direct_roi_export_has_one_identity(self):
        atomic_json(self.baseline/'run_config.json',{'config':{'detector_weights':'fixture','confidence':.8,'data_root':str(self.root/'data')}})
        source=self.root/'data/episode_000001';source.mkdir(parents=True)
        (source/'frames.jsonl').write_text('\n'.join(json.dumps(dict(frame_idx=i,rgb_path=f'rgb/frame_{i:05d}.png')) for i in range(2)))
        observation=dict(key='fixture',file=self.ref['file'],boxes=np.array([[1,2,10,20]]),scores=np.array([.9]))
        with patch('uav_vision.scripts.shared_observations.ObservationStore') as store:
            store.return_value.get.return_value=observation
            output=modules.export_modules(self.baseline,self.phase,None,self.destination)
        rows=[json.loads(line) for line in (modules.module_folder(output,'association')/'predictions/dev/episode_000001/frames.jsonl').read_text().splitlines()]
        row=rows[1]['members'][0];self.assertEqual(row['track_uid'],'episode_000001/UAV007')
        self.assertNotIn('track_2d_uid',row);self.assertNotIn('mapping_status',row)


class PictureTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.data=self.root/'data';self.phase=self.root/'phase';self.results=self.root/'results'
        self.episode=self.phase/'dev/episode_000001';self.episode.mkdir(parents=True)
        folder=self.data/'episode_000001';(folder/'rgb').mkdir(parents=True)
        frames=[];predictions=[];rgb=[]
        for fid,tid in enumerate([1,2]):
            source=folder/f'rgb/frame_{fid:05d}.png';Image.new('RGB',(100,100),'black').save(source);st=source.stat()
            rgb.append(dict(path=str(source.relative_to(folder)),device=st.st_dev,inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns))
            frames.append(dict(frame_idx=fid,rgb_path=rgb[-1]['path'],group=dict(ids=['a'],bboxes_xywh=[[10,20,20,20]],positions_ned=[[10,0,0]])))
            predictions.append(dict(frame_idx=fid,observations=[dict(detection_id=0,track_id=tid,bbox_xyxy=[10,20,30,40],
                position_3d=[0,3,4],localization_valid=True,previous_observation_time_s=None,association_confidence=0.)]))
        (folder/'frames.jsonl').write_text('\n'.join(map(json.dumps,frames)));atomic_json(folder/'metadata.json',{})
        atomic_json(self.data/'protocol.json',dict(splits=dict(test=[]),episodes={'episode_000001':dict(frames=2,rgb=rgb,
            files={f:sha256(folder/f) for f in ('frames.jsonl','metadata.json')})}))
        atomic_json(self.phase/'complete.json',dict(fixture=True))
        atomic_json(self.results/'.workflow/current/complete.json',dict(fixture=True))
        atomic_json(self.episode/'coordinate_frame.json',dict(origin_ned=[10,0,0],basis_columns_in_ned=np.eye(3).tolist()))
        (self.episode/'frames.jsonl').write_text('\n'.join(map(json.dumps,predictions)))
        self.config=dict(data_root=str(self.data),match_iou=.5)

    def test_error_value_id_failure_and_resume(self):
        counts=render_members(self.phase,self.results,self.config,workers=2)
        self.assertEqual(counts['error_frames'],1)
        record=json.loads((self.results/'localization/visualizations/dev/episode_000001/frame_00000.json').read_text())
        self.assertEqual(record['observations'][0]['position_error_m'],5.)
        self.assertFalse((self.results/'association/association_errors/dev/episode_000001/frame_00000.png').exists())
        self.assertTrue((self.results/'association/association_errors/dev/episode_000001/frame_00001.png').is_file())
        self.assertEqual(visualization_status(self.phase,self.results,self.config)['status'],'complete')
        with patch('uav_vision.scripts.member_visualization.save_image',side_effect=AssertionError('No redraw')):
            render_members(self.phase,self.results,self.config,workers=2)
        missing=self.results/'association/visualizations/dev/episode_000001/frame_00001.png';missing.unlink()
        self.assertEqual(visualization_status(self.phase,self.results,self.config)['status'],'pending')
        render_members(self.phase,self.results,self.config,workers=2);self.assertTrue(missing.is_file())

    def test_stale_failure_images_and_empty_directories_are_removed(self):
        render_members(self.phase,self.results,self.config,workers=1)
        path=self.episode/'frames.jsonl';frames=list(map(json.loads,path.read_text().splitlines()))
        frames[1]['observations'][0]['track_id']=1;path.write_text('\n'.join(map(json.dumps,frames)))
        counts=render_members(self.phase,self.results,self.config,workers=1)
        self.assertEqual(counts['error_frames'],0)
        self.assertFalse((self.results/'association/association_errors/dev/episode_000001').exists())
