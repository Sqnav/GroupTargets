import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from uav_vision.scripts import module_outputs as modules
from uav_vision.scripts.features import atomic_json
from uav_vision.scripts.dinov3_detector import sha256


class ModuleOutputTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.phase=self.root/'phase';self.baseline=self.root/'baseline';self.baseline.mkdir()
        self.episode=self.phase/'dev/episode_000001';self.episode.mkdir(parents=True)
        self.destination=self.root/'separated'
        shared=self.root/'shared.npz'
        np.savez_compressed(shared,boxes=np.array([[1,2,10,20]],np.float32),scores=np.array([.9],np.float32),roi=np.ones((1,1024),np.float32))
        atomic_json(shared.with_suffix('.json'),dict(sha256=sha256(shared),identity=dict(source_rgb='/fixture/rgb/frame_00001.png')))
        self.ref=dict(file=str(shared),key='roi',row=0)
        obs={k:None for k in modules.LOCAL_FIELDS+modules.ASSOCIATION_FIELDS}
        obs.update(detection_id=0,track_id=7,bbox_xyxy=[1,2,10,20],detection_confidence=.9,
            position_3d=[1,2,3],depth_mean_m=4.,depth_std_m=.2,velocity=[0,0,0],velocity_valid=False,
            association_confidence=0.,coordinate_frame='base_local',target_id='GT_MUST_NOT_LEAK')
        self.frames=[]
        for fid,rows in [(0,[]),(1,[obs])]:
            n=len(rows);npz=f'frame_{fid:05d}.npz'
            np.savez_compressed(self.episode/npz,track_ids=np.array([7] if n else [],dtype=int),
                roi_features=np.ones((n,1024)),edge_features=np.zeros((n,n,14)),edge_valid=np.zeros((n,n),bool),
                edge_velocity_valid=np.zeros((n,n),bool),edge_appearance_valid=np.zeros((n,n),bool),
                attention=np.zeros((n,n)),member_relation_context=np.zeros((n,14)))
            self.frames.append(dict(episode_id='episode_000001',frame_idx=fid,physical_time_s=float(fid),
                coordinate_frame='base_local',observations=rows,group=dict(valid=bool(n),member_count=n,center=[1,2,3] if n else None),
                relations=dict(file=npz,edge_count=0)))
        (self.episode/'frames.jsonl').write_text(''.join(json.dumps(f)+'\n' for f in self.frames))
        atomic_json(self.episode/'coordinate_frame.json',dict(coordinate_frame='base_local'))
        atomic_json(self.phase/'acceptance.json',dict(dev_all=dict(gt=1,box_matched=1,false_positive_detections=0,unmatched_gt=0,frames=2,group=dict(center_error_m=dict(mae=0.)))))
        artifacts={str(p.relative_to(self.phase)):sha256(p) for p in self.phase.rglob('*') if p.is_file()}
        atomic_json(self.phase/'artifacts.json',artifacts)
        atomic_json(self.phase/'complete.json',dict(run_fingerprint='fixture',artifacts_sha=sha256(self.phase/'artifacts.json')))
        self.link=dict(episode_id='episode_000001',frame_idx=1,detection_id=0,detection_uid='fixture:0',
            roi_feature_ref=self.ref,track_3d_id=7,track_3d_uid='run/episode_000001/3d/7',track_2d_uid='episode_000001/UAV002',
            association_status='linked',detection_receipt='fixture.json',detection_receipt_sha256='fixture')
        self.linkpath=self.root/'links.jsonl';self.write_links()

    def write_links(self):
        self.linkpath.write_text(json.dumps(self.link)+'\n')
        self.links=dict(file=str(self.linkpath),sha256=sha256(self.linkpath))

    def run_export(self):
        with patch('uav_vision.scripts.shared_observations.FrozenROIExtractor',side_effect=AssertionError('No detector allowed')):
            return modules.export_modules(self.baseline,self.phase,self.links,self.destination)

    def test_contracts_reference_shared_roi_and_preserve_empty_frames(self):
        output=self.run_export()
        self.assertEqual(output,self.destination/'.workflow/current')
        self.assertEqual({p.name for p in self.destination.iterdir() if p.is_dir() and not p.name.startswith('.')},set(modules.MODULES))
        for m in modules.MODULES:
            self.assertTrue(modules.module_complete(modules.module_folder(output,m)))
            text=(modules.module_folder(output,m)/'predictions/dev/episode_000001/frames.jsonl').read_text()
            self.assertNotIn('GT_MUST_NOT_LEAK',text)
            frames=[json.loads(s) for s in text.splitlines()];self.assertEqual(len(frames),2)
            if m=='detection':
                self.assertEqual(frames[1]['detections'][0]['roi_feature_ref'],self.ref)
                self.assertNotIn('depth_mean_m',text);self.assertNotIn('track_id',text)
            elif m=='localization':
                self.assertNotIn('track_id',text);self.assertNotIn('velocity',text)
                self.assertEqual(frames[1]['observations'][0]['position_3d'],[1,2,3])
            elif m=='association':
                self.assertNotIn('depth_mean_m',text)
                self.assertEqual(frames[1]['members'][0]['track_2d_uid'],'episode_000001/UAV002')
            else:
                self.assertEqual(frames[1]['member_track_ids'],[7])
                with np.load(modules.module_folder(output,m)/'predictions/dev/episode_000001/frame_00001.npz') as arrays:
                    self.assertNotIn('roi_features',arrays.files)
                    np.testing.assert_array_equal(arrays['track_ids'],[7])

    def test_repeat_skips_and_missing_group_file_repairs_only_group(self):
        output=self.run_export();pred=modules.module_folder(output,'detection')/'predictions/dev/episode_000001/frames.jsonl'
        timestamp=pred.stat().st_mtime_ns
        self.assertEqual(self.run_export(),output);self.assertEqual(timestamp,pred.stat().st_mtime_ns)
        (modules.module_folder(output,'group_state')/'predictions/dev/episode_000001/frame_00001.npz').unlink()
        self.run_export();self.assertTrue(modules.module_complete(modules.module_folder(output,'group_state')))
        self.assertEqual(timestamp,pred.stat().st_mtime_ns)
        pred.write_text('corrupt')
        with self.assertRaisesRegex(ValueError,'Module artifact changed'):self.run_export()

    def test_wrong_identity_mapping_is_rejected(self):
        self.link['track_3d_id']=8;self.write_links()
        with self.assertRaisesRegex(ValueError,'another track export'):self.run_export()

    def test_finished_episode_survives_interruption_before_module_publication(self):
        with patch.object(modules,'metrics_for',side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):self.run_export()
        _,output=modules.plan(self.baseline,self.phase,self.links,self.destination)
        graph=modules.module_folder(output,'group_state')/'predictions/dev/episode_000001/frame_00001.npz'
        timestamp=graph.stat().st_mtime_ns
        with patch.object(modules.np,'savez_compressed',side_effect=AssertionError('Completed episode must be reused')):
            self.assertEqual(self.run_export(),output.parent/'current')
        output=output.parent/'current'
        graph=modules.module_folder(output,'group_state')/'predictions/dev/episode_000001/frame_00001.npz'
        self.assertEqual(graph.stat().st_mtime_ns,timestamp)
        counts=json.loads((modules.module_folder(output,'group_state')/'metrics.json').read_text())['counts']
        self.assertEqual(counts['frames'],2)

    def test_unregistered_missing_graph_rejected_before_any_export(self):
        self.frames[1]['relations']['file']='absent.npz'
        (self.episode/'frames.jsonl').write_text(''.join(json.dumps(f)+'\n' for f in self.frames))
        artifacts=json.loads((self.phase/'artifacts.json').read_text())
        artifacts['dev/episode_000001/frames.jsonl']=sha256(self.episode/'frames.jsonl')
        atomic_json(self.phase/'artifacts.json',artifacts)
        atomic_json(self.phase/'complete.json',dict(run_fingerprint='fixture',artifacts_sha=sha256(self.phase/'artifacts.json')))
        with self.assertRaisesRegex(ValueError,'Missing/unregistered graph'):self.run_export()
        self.assertFalse(any(self.destination.glob('*/prediction_results/*')))

    def test_source_writer_blocks_export_and_reader_blocks_migration(self):
        import fcntl
        from uav_vision.scripts.result_integrity import phase_read_lock
        with (self.phase/'.phase15.lock').open('a+') as writer:
            fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError,'写入或迁移'):self.run_export()
        with phase_read_lock(self.phase):
            with (self.phase/'.phase15.lock').open('a+') as migration:
                with self.assertRaises(BlockingIOError):fcntl.flock(migration,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test_update_failure_preserves_current_then_replaces(self):
        output=self.run_export()
        marker=modules.module_folder(output,'localization')/'complete.json'
        previous=marker.read_bytes()
        (self.baseline/'loss_curves.png').write_bytes(b'new plot')
        with patch.object(modules,'metrics_for',side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):self.run_export()
        self.assertEqual(marker.read_bytes(),previous)
        self.assertTrue(modules.module_complete(marker.parent))
        self.assertEqual(self.run_export(),output)
        self.assertNotEqual(marker.read_bytes(),previous)
        for m in modules.MODULES:
            folder=modules.module_folder(output,m)
            self.assertEqual([p.name for p in folder.parent.iterdir() if p.is_dir()],['current'])
        frame=json.loads((marker.parent/'predictions/dev/episode_000001/frames.jsonl').read_text().splitlines()[1])
        self.assertTrue(Path(frame['coordinate_frame_ref']).is_file())

    def test_interrupted_publication_rolls_forward(self):
        output=self.run_export()
        (self.baseline/'loss_curves.png').write_bytes(b'updated')
        rename=Path.rename
        def interrupt(path,target):
            if path.name=='.pending' and 'association' in path.parts:
                raise OSError('publication interrupted')
            return rename(path,target)
        with patch.object(Path,'rename',interrupt):
            with self.assertRaisesRegex(OSError,'publication interrupted'):self.run_export()
        self.assertTrue((output.parent/'.publication.json').exists())
        self.assertEqual(self.run_export(),output)
        self.assertFalse((output.parent/'.publication.json').exists())
        for m in modules.MODULES:self.assertTrue(modules.module_complete(modules.module_folder(output,m)))

    def test_moved_source_keeps_existing_export_directory(self):
        binding,output=modules.plan(self.baseline,self.phase,self.links,self.destination)
        output.mkdir(parents=True);atomic_json(output/'manifest.json',binding)
        old=self.phase;new=self.root/'moved';old.rename(new)
        original=modules.result_path
        def resolve(value):return new if Path(value)==old else original(value)
        with patch.object(modules,'result_path',side_effect=resolve):
            resumed,resume_output=modules.plan(self.baseline,new,self.links,self.destination)
        self.assertEqual(resume_output,output);self.assertEqual(resumed,binding)


if __name__=='__main__':unittest.main()
