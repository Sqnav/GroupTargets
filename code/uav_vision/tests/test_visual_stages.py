from contextlib import ExitStack,redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

from uav_vision.scripts import visual_stages as stages,workflow
from uav_vision.scripts.features import atomic_json,digest
from uav_vision.scripts.dinov3_detector import sha256
from uav_vision.layout import source_sha256,PACKAGE
from results_layout import result_path,result_references,PROJECT


class DetectionCompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.data=self.root/'data';self.output=self.root/'out';self.output.mkdir()
        self.source=self.data/'episode_000001/rgb/frame_00000.png';self.source.parent.mkdir(parents=True)
        Image.new('RGB',(20,20),'white').save(self.source);st=self.source.stat()
        atomic_json(self.data/'protocol.json',dict(episodes={'episode_000001':dict(rgb=[dict(path='rgb/frame_00000.png',device=st.st_dev,inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns)])}))
        self.config=dict(data_root=str(self.data),detector_weights='fixture.pt',confidence=.8)
        identity=dict(weights_sha256='weights',confidence=.8,duplicate_filter=stages.exclusion_metadata(),implementation={n:source_sha256(PACKAGE/'scripts'/n) for n in ('dinov3_inference.py','dinov3_detector.py','vision.py')})
        cfg=stages.stream_configuration(True)
        self.image=self.output/'episode_000001/frame_00000.png';self.image.parent.mkdir()
        self.image.write_bytes(self.source.read_bytes());rows=[dict(bbox_xyxy=[1,1,8,8],detection_score=.9)]
        receipt=self.image.with_suffix('.json')
        atomic_json(receipt,dict(identity=dict(identity,source_rgb=str(self.source),source_rgb_sha256=sha256(self.source)),detections=rows,
            detected_count=1,detections_sha256=digest(rows),single_frame_detections=rows,single_frame_detections_sha256=digest(rows),image_sha256=sha256(self.image),temporal_filter=dict(configuration=cfg)))
        index=self.output/'frame_index.jsonl';index.write_text(json.dumps(dict(receipt=str(receipt.relative_to(self.output)),sha256=sha256(receipt)))+'\n')
        (self.output/'detections.jsonl').write_text('')
        errors=self.root/'errors';errors.mkdir();atomic_json(errors/'manifest.json',dict(error_file_sha256=sha256(self.output/'detections.jsonl'),frames=0,images=[]))
        atomic_json(self.output/'detection_report.json',dict(status='complete'))
        atomic_json(self.output/'summary.json',dict(status='complete',report_status='complete',identity=identity,input=str(self.data),tracking=False,identity_owner='association',
            temporal_filter=dict(configuration=cfg),frames=1,completed_frames=1,frame_index_sha256=sha256(index),error_visualizations=dict(directory=str(errors))))

    def check(self,**kw):return stages.detection_status(self.config,self.output,'weights',progress=False,**kw)

    def test_complete_skip_and_unchanged_image_digest_reuse(self):
        self.assertEqual(self.check()['status'],'complete')
        self.assertFalse((self.output/'.verified_files.json').exists())
        self.assertEqual(self.check(save_checks=True)['status'],'complete')
        original=stages.sha256
        def no_image_read(path):
            if Path(path) in (self.source,self.image):raise AssertionError('Unchanged image rehashed')
            return original(path)
        with patch.object(stages,'sha256',side_effect=no_image_read):self.assertEqual(self.check()['status'],'complete')

    def test_deleted_picture_and_same_mtime_corruption_require_repair(self):
        self.check(save_checks=True);original=self.image.stat();raw=bytearray(self.image.read_bytes());raw[10]^=1
        self.image.write_bytes(raw);os.utime(self.image,ns=(original.st_atime_ns,original.st_mtime_ns))
        self.assertEqual(self.check()['status'],'pending')
        self.image.unlink();self.assertEqual(self.check()['status'],'pending')

    def test_incomplete_coverage_never_skips(self):
        path=self.output/'summary.json';s=json.loads(path.read_text());s['completed_frames']=0;atomic_json(path,s)
        self.assertEqual(self.check()['status'],'pending')

    def test_error_manifest_accepts_moved_source_directory(self):
        from uav_vision.scripts import detection_report
        old=self.root/'old_output';new=self.root/'moved_output';new.mkdir()
        (new/'detections.jsonl').write_text('')
        error_dir=new.with_name(new.name+'_errors');error_dir.mkdir()
        atomic_json(error_dir/'manifest.json',dict(schema='dinov3_error_images_v1',source_output=str(old),images=[]))
        report=dict(error_file_sha256=sha256(new/'detections.jsonl'),error_frames=0)
        with patch.object(detection_report,'result_path',side_effect=lambda p:new if Path(p)==old else Path(p)):
            result=detection_report.export_error_images(new,{},report)
        self.assertEqual(result['frames'],0)
        self.assertEqual(json.loads((error_dir/'manifest.json').read_text())['source_output'],str(new))


class StageOrderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.detconfig=self.root/'detector.json';self.detconfig.write_text(json.dumps(dict(output=str(self.root/'detector'))))
        self.config=dict(detector_weights=str(self.root/'missing.pt'),output=str(self.root/'depth'),data_root=str(self.root/'data'),confidence=.8)
    def args(self,*args):return workflow.arguments(['--detector-config',str(self.detconfig),*args])

    def test_only_missing_detection_runs_before_depth(self):
        args=self.args()
        with patch.object(workflow,'detector_status',return_value=dict(status='complete',weights_sha256='sha')), \
             patch.object(workflow,'refresh_cached_detection',return_value=False), \
             patch.object(workflow,'detection_status',side_effect=[dict(status='pending',reason='missing'),dict(status='complete')]), \
             patch.object(workflow.runtime_resources,'run',return_value=0) as run,patch.object(workflow,'execute',return_value=0) as depth,redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.run_all(args,self.config),0)
        self.assertEqual(run.call_count,1);self.assertEqual(run.call_args.args[0],'detection')
        self.assertIn('uav_vision.scripts.dinov3_pipeline',run.call_args.args[1]);depth.assert_called_once()

    def test_failed_detector_stops_later_stages(self):
        with patch.object(workflow,'detector_status',return_value=dict(status='pending')), \
             patch.object(workflow.runtime_resources,'run',return_value=17),patch.object(workflow,'detection_status') as detect,patch.object(workflow,'execute') as depth,redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.run_all(self.args(),self.config),17)
        detect.assert_not_called();depth.assert_not_called()

    def test_resource_plan_missing_detector_does_not_continue(self):
        with patch.object(workflow,'detector_status',return_value=dict(status='pending')), \
             patch.object(workflow.runtime_resources,'run',return_value=0) as run,patch.object(workflow,'execute') as depth,redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.run_all(self.args('--resource-plan'),self.config),0)
        self.assertIn('--resource-plan',run.call_args.args[1]);depth.assert_not_called()

    def test_missing_roi_is_repaired_without_retraining_depth(self):
        args=self.args();self.config['epochs']=50
        with patch.object(workflow,'baseline_status',return_value=dict(status='complete')), \
             patch.object(workflow,'feature_status',side_effect=[dict(status='pending',reason='missing'),dict(status='complete')]), \
             patch.object(workflow,'phase_status',return_value=dict(status='complete',output='fixture')), \
             patch.object(workflow.runtime_resources,'run',return_value=0) as run,patch.object(workflow,'finish_outputs',return_value=0),redirect_stdout(io.StringIO()):
            args.phase15=True
            self.assertEqual(workflow.execute(args,self.config),0)
        self.assertEqual(run.call_count,1);self.assertIn('--extract-only',run.call_args.args[1])

    def test_old_result_references_resolve_without_rewriting_payloads(self):
        old=PROJECT/'results/shared_visual/observations/frame.npz'
        self.assertEqual(result_path(old),PROJECT/'results/uav_vision/detection/frame_features_cache/frame.npz')
        record=dict(file=str(old),value=2);new=result_references(record)
        self.assertEqual(record['file'],str(old));self.assertNotEqual(new['file'],record['file']);self.assertEqual(new['value'],2)
        for prefix in ('shared_visual','uav_vision/shared'):
            for previous,current in (('observations','detection/frame_features_cache'),
                    ('associations','association/target_id_mapping'),('identity_audit','association/evaluation')):
                before=PROJECT/'results'/prefix/previous/'run/file.json'
                after=PROJECT/'results/uav_vision'/current/'run/file.json'
                with self.subTest(prefix=prefix,previous=previous):
                    self.assertEqual(result_path(before),after)
                    self.assertEqual(result_path(after),after)

if __name__=='__main__':unittest.main()
