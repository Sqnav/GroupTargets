"""Regression tests for the new detector's source, sampling and evaluation contracts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from uav_vision.scripts.dinov3_training import (
    EpisodeSampler, FrameDataset, match_predictions, operating_metrics, prepare, publication_ready, summarize,
)
from uav_vision.scripts.dinov3_inference import DINOv3Detector, exclusive_indices, center_distance_indices
from uav_vision.scripts.vision import Detection


class DetectorContracts(unittest.TestCase):
    def test_episode_sampling_balanced_and_covers_long_tracks(self):
        records = [dict(episode_id=e) for e, n in [("a", 3), ("b", 31)] for _ in range(n)]
        seen = set()
        for epoch in range(3):
            sampler = EpisodeSampler(records, 16, 20)
            sampler.epoch = epoch
            indices = list(sampler)
            self.assertEqual(sum(records[i]["episode_id"] == "a" for i in indices), 16)
            self.assertEqual(sum(records[i]["episode_id"] == "b" for i in indices), 16)
            seen.update(indices)
            parts = []
            for rank in range(3):
                distributed = EpisodeSampler(records, 16, 20, rank, 3)
                distributed.epoch = epoch
                parts.append(list(distributed))
            self.assertEqual(len({len(p) for p in parts}), 1)
            self.assertEqual(set(sum(parts, [])), set(indices))
        self.assertEqual(seen, set(range(34)))

    def test_rgb_binding_and_flip_box_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"image.png"
            Image.new("RGB", (100, 60), color="white").save(path)
            row = dict(id=1, source_rgb=str(path), rgb_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       width=100, height=60, boxes_xywh=[[10, 20, 30, 15]])
            with patch("random.random", return_value=0), patch("random.uniform", return_value=1):
                image, target = FrameDataset([row], True)[0]
            np.testing.assert_allclose(target["boxes"].numpy(), [[60, 20, 90, 35]])
            self.assertEqual(tuple(image.shape), (3, 60, 100))
            Image.new("RGB", (100, 60), color="black").save(path)
            with self.assertRaisesRegex(ValueError, "RGB changed"):
                FrameDataset([row])[0]

    def test_duplicates_are_false_positives_and_empty_detection_is_retained(self):
        rows = [dict(id=1, episode_id="a", width=100, height=100, boxes_xywh=[[10, 10, 20, 20]]),
                dict(id=2, episode_id="b", width=100, height=100, boxes_xywh=[[10, 10, 20, 20]])]
        predictions = [dict(image_id=1, category_id=1, bbox=[10, 10, 20, 20], score=s) for s in [.9, .7]]
        result = operating_metrics(rows, predictions, .5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["all_members_detected_frame_fraction"], .5)
        self.assertEqual(operating_metrics(rows, predictions, .8)["fp"], 0)
        self.assertEqual(summarize(rows, [])["operating_point"]["recall"], 0)

    def _published_fixture(self, root):
        data=root/'data';data.mkdir()
        from uav_vision.scripts.dinov3_detector import sha256
        protocol=dict(schema='optical_center_dataset_v1',episodes={},splits={},counts=dict(episodes=3,frames=3))
        indexed=[]
        for number,role in enumerate(['train','val','test'],1):
            name=f'episode_{number:06d}';folder=data/name;folder.mkdir();(folder/'rgb').mkdir()
            rgb=folder/'rgb/frame_00000.png';Image.new('RGB',(16,16),color='white').save(rgb)
            meta=dict(status='complete',frame_count=1,resolution=[16,16],scenario_spec=dict(scene_family_id=name))
            (folder/'metadata.json').write_text(json.dumps(meta))
            row=dict(frame_idx=0,phase='approach',rgb_path='rgb/frame_00000.png',group=dict(bboxes_xywh=[[1,2,4,5]]))
            (folder/'frames.jsonl').write_text(json.dumps(row)+'\n')
            info=rgb.stat()
            protocol['episodes'][name]=dict(frames=1,files={n:sha256(folder/n) for n in ['metadata.json','frames.jsonl']},
                rgb=[dict(path=row['rgb_path'],device=info.st_dev,inode=info.st_ino,size=info.st_size,mtime_ns=info.st_mtime_ns)])
            protocol['splits'][role]=[name];indexed.append(dict(episode_id=name,frames=1))
        (data/'protocol.json').write_text(json.dumps(protocol))
        (data/'dataset.json').write_text(json.dumps(dict(protocol_sha256=sha256(data/'protocol.json'),counts=protocol['counts'],episodes=indexed)))
        (data/'splits.json').write_text(json.dumps(protocol['splits']))
        return dict(data_root=str(data),output=str(root/'output'),expected_episodes=3,seed=1)

    def test_publication_gate_rejects_old_or_partial_batch(self):
        with tempfile.TemporaryDirectory() as d:
            config=self._published_fixture(Path(d))
            self.assertTrue(publication_ready(config))
            (Path(config['data_root'])/'episode_000001/frames.jsonl').write_text('{}\n')
            self.assertFalse(publication_ready(config))
            with self.assertRaises(ValueError):prepare(config)

    def test_prepare_preserves_current_splits_and_rejects_changed_rgb(self):
        with tempfile.TemporaryDirectory() as d:
            config=self._published_fixture(Path(d));output=Path(config['output'])
            summary=prepare(config)
            self.assertEqual({k:v['frames'] for k,v in summary.items()},dict(train=1,val=1,test=1))
            manifest=(output/'split_manifest.json').read_bytes()
            self.assertEqual(prepare(config),summary)
            self.assertEqual((output/'split_manifest.json').read_bytes(),manifest)
            self.assertEqual(json.loads(manifest)['splits']['test']['episode_ids'],['episode_000003'])
            rgb=Path(config['data_root'])/'episode_000001/rgb/frame_00000.png'
            Image.new('RGB',(16,16),color='black').save(rgb)
            with self.assertRaisesRegex(ValueError,'RGB identity'):prepare(config)



    def test_fixed_checkpoint_evaluation_uses_current_split_and_frozen_threshold(self):
        import torch
        from uav_vision.scripts.dinov3_training import evaluate_checkpoint
        from uav_vision.scripts.dinov3_detector import ARCHITECTURE
        class Model(torch.nn.Module):
            def forward(self, images):
                return [dict(boxes=torch.tensor([[1.,2.,5.,7.]]),scores=torch.tensor([.9])) for image in images]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);config=self._published_fixture(root)
            config.update(batch_per_gpu=1,workers_per_gpu=0)
            weights=root/'weights.pt'
            torch.save(dict(architecture=ARCHITECTURE,steps=1,config={},model={},
                validation=dict(operating_point=dict(threshold=.45)),split_manifest_sha256='older-training'),weights)
            with patch('uav_vision.scripts.dinov3_training.build_model',return_value=Model()):
                result=evaluate_checkpoint(config,weights,'cpu','test')
            self.assertEqual(result['frames'],1)
            self.assertEqual(result['operating_point']['threshold'],.45)
            self.assertEqual(result['operating_point']['recall'],1.)
            self.assertEqual(result['checkpoint_training_manifest_sha256'],'older-training')
            self.assertTrue((Path(config['output'])/'evaluation/test/metrics.json').exists())

    def test_scene_family_overlap_is_rejected(self):
        from uav_vision.scripts.dinov3_detector import sha256
        with tempfile.TemporaryDirectory() as d:
            config=self._published_fixture(Path(d));data=Path(config['data_root'])
            path=data/'episode_000003/metadata.json';meta=json.loads(path.read_text())
            meta['scenario_spec']['scene_family_id']='episode_000001';path.write_text(json.dumps(meta))
            protocol=json.loads((data/'protocol.json').read_text())
            protocol['episodes']['episode_000003']['files']['metadata.json']=sha256(path)
            (data/'protocol.json').write_text(json.dumps(protocol))
            index=json.loads((data/'dataset.json').read_text());index['protocol_sha256']=sha256(data/'protocol.json')
            (data/'dataset.json').write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError,'family crosses'):prepare(config)



class TemporalContracts(unittest.TestCase):
    def _row(self,x,y=40,size=12):
        return dict(detection_id=0,bbox_xyxy=[x,y,x+size,y+size],
            center_px=[x+size/2,y+size/2],detection_score=.95)

    def test_camera_motion_keeps_moving_target_and_filters_isolated_middle_box(self):
        from uav_vision.scripts.temporal_filter import support_masks,configuration
        matrix=np.eye(3);matrix[0,2]=30
        rows=[[self._row(10)],[self._row(40),self._row(160,100)],[self._row(70)]]
        masks,_,_=support_masks(rows,[matrix,matrix],[True,True],configuration())
        self.assertEqual(masks,[[True],[True,False],[True]])

    def test_temporal_matching_is_one_to_one_and_size_gated(self):
        from uav_vision.scripts.temporal_filter import associate,configuration
        pairs=associate([self._row(10),self._row(12)],[self._row(11)],np.eye(3),configuration())
        self.assertEqual(len(pairs),1)
        self.assertEqual(associate([self._row(10,size=12)],[self._row(10,size=120)],np.eye(3),configuration()),[])

    def test_one_frame_dropout_is_bridged_and_uncertain_motion_is_preserved(self):
        from uav_vision.scripts.temporal_filter import support_masks,configuration
        rows=[[self._row(10)],[],[self._row(10)],[],[self._row(10)]]
        masks,_,_=support_masks(rows,[np.eye(3)]*4,[True]*4,configuration())
        self.assertEqual(masks,[[True],[],[True],[],[True]])
        rows=[[],[self._row(100)],[]]
        masks,_,_=support_masks(rows,[np.eye(3)]*2,[False,True],configuration())
        self.assertEqual(masks,[[],[True],[]])

    def test_sequences_do_not_cross_episodes_or_missing_frame_numbers(self):
        from uav_vision.scripts.temporal_filter import group_sequences
        records=[dict(identity=dict(source_rgb=f'/data/{episode}/rgb/frame_{frame:05d}.png'))
            for episode,frame in [('a',0),('a',1),('b',0),('a',4)]]
        self.assertEqual(sorted(map(len,group_sequences(records))),[1,1,2])

    def test_cached_temporal_cli_is_idempotent_recoverable_and_can_restore_raw_boxes(self):
        from uav_vision.scripts import dinov3_pipeline as pipeline
        from uav_vision.scripts.dinov3_detector import sha256
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';output=root/'output';output.mkdir()
            binding=dict(confidence=.8,weights_sha256='fixture');results=[]
            for frame in range(5):
                source=data/'episode_000001/rgb'/f'frame_{frame:05d}.png';source.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(220,140),'white').save(source)
                identity=dict(binding,source_rgb=str(source),source_rgb_sha256=sha256(source))
                rows=[self._row(20)]
                if frame==2:rows.append(dict(self._row(160,100),detection_id=1))
                stem=output/'episode_000001'/source.stem
                pipeline.save((stem.with_suffix('.png'),stem.with_suffix('.json'),identity,
                    np.asarray(Image.open(source).convert('RGB'))),rows,pipeline.execution())
                results.append(json.loads(stem.with_suffix('.json').read_text()))
            state=dict(status='complete',frames=5,completed_frames=5,reused_frames=0,identity=binding,
                input=str(data),output=str(output),started_unix=1.,finished_unix=2.)
            (output/'summary.json').write_text(json.dumps(state))
            (output/'detections.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
            args=['--temporal-only','--temporal-workers','2','--output',str(output),'--export-error-images']
            with patch('uav_vision.scripts.temporal_filter.prepare_inputs',side_effect=RuntimeError('simulated preparation interruption')):
                with self.assertRaisesRegex(RuntimeError,'simulated preparation interruption'):
                    pipeline.main(args)
            self.assertEqual(json.loads((output/'summary.json').read_text())['processing_stage'],'prepare_temporal')
            with patch('uav_vision.scripts.temporal_filter.estimate_motion',return_value=(np.eye(3),True)):
                self.assertEqual(pipeline.main(args),0)
            state=json.loads((output/'summary.json').read_text())
            self.assertEqual(state['temporal_filter']['removed_detections'],1)
            self.assertNotIn('report_error',state)
            self.assertEqual(json.loads((output/'detection_report.json').read_text())['total_detections'],5)
            with patch('uav_vision.scripts.temporal_filter.estimate_motion',side_effect=AssertionError('Cached sequence recomputed')):
                self.assertEqual(pipeline.main(args),0)
            self.assertEqual(json.loads((output/'summary.json').read_text())['temporal_filter']['reused_frames'],5)
            # Simulate interruption with an obsolete index and a partially committed receipt.
            state=json.loads((output/'summary.json').read_text())
            state.update(status='failed',processing_stage='temporal',frame_index_sha256='obsolete')
            (output/'summary.json').write_text(json.dumps(state))
            receipt=output/'episode_000001/frame_00002.json';saved=json.loads(receipt.read_text())
            saved['temporal_filter']['input_key']='interrupted';receipt.write_text(json.dumps(saved))
            with patch('uav_vision.scripts.temporal_filter.estimate_motion',return_value=(np.eye(3),True)):
                self.assertEqual(pipeline.main(args),0)
            self.assertEqual(json.loads((output/'summary.json').read_text())['temporal_filter']['removed_detections'],1)
            self.assertEqual(pipeline.main(args+['--no-temporal-filter']),0)
            restored=json.loads((output/'detection_report.json').read_text())
            self.assertEqual(restored['total_detections'],6)
            self.assertEqual(len(json.loads(receipt.read_text())['detections']),2)


class OnlineDetectionContracts(unittest.TestCase):
    def test_failed_association_does_not_demote_existing_target(self):
        from uav_vision.scripts.online_detection import TemporalStream,stream_configuration
        row=lambda x:dict(bbox_xyxy=[x,40,x+12,52],detection_score=.95)
        sequence=[[row(20),row(60)],[row(20),row(150)],
                  [row(20),row(150),row(210)]]
        stream=TemporalStream(3,stream_configuration())
        with patch('uav_vision.scripts.online_detection.estimate_motion',return_value=(np.eye(3),True)):
            outputs=[stream.push(self._node(t,rows))[0] for t,rows in enumerate(sequence)]
        self.assertEqual([len(rows) for _,rows,_ in outputs],[2,2,2])
        self.assertEqual(outputs[1][2]['removed_indices'],[])
        self.assertEqual(outputs[2][2]['removed_indices'],[2])

    def test_surplus_gate_requires_all_established_targets_to_match(self):
        from uav_vision.scripts.online_detection import surplus_pending
        self.assertEqual(surplus_pending([True,False,False],[True,True],{0}),[])
        self.assertEqual(surplus_pending([True,True,False],[True,True],{0,1}),[2])
        self.assertEqual(surplus_pending([False,False],[True,True],set()),[])

    def test_seventh_candidate_requires_consecutive_hits_and_confirmed_target_recovers(self):
        from uav_vision.scripts.online_detection import TemporalStream,stream_configuration
        row=lambda x:dict(bbox_xyxy=[x,40,x+12,52],detection_score=.95)
        established=[row(20+i*40) for i in range(6)]
        new=row(400)
        sequence=[established,established+[new],established,established+[new],
                  established+[new],established,established+[new]]
        stream=TemporalStream(len(sequence),stream_configuration())
        outputs=[]
        with patch('uav_vision.scripts.online_detection.estimate_motion',return_value=(np.eye(3),True)):
            for t,rows in enumerate(sequence):
                outputs.append(stream.push(self._node(t,rows))[0])
        self.assertEqual([len(rows) for _,rows,_ in outputs],[6,6,6,6,7,6,7])
        self.assertEqual(outputs[3][2]['tentative_indices'],[6])
        self.assertIn(6,outputs[6][2]['confirmed_indices'])

    def test_temporal_duplicate_gate_preserves_isolated_and_supported_targets(self):
        from uav_vision.scripts.online_detection import duplicate_indices,stream_configuration
        rows = [
            dict(bbox_xyxy=[0,0,30,10],detection_score=.99),
            dict(bbox_xyxy=[0,5,30,15],detection_score=.9),
            dict(bbox_xyxy=[100,100,130,110],detection_score=.9),
        ]
        self.assertEqual(duplicate_indices(rows,[[0],[],[]],stream_configuration()),[1])
        self.assertEqual(duplicate_indices(rows,[[0],[0],[]],stream_configuration()),[])

    def _node(self,index,rows):
        return dict(identity=dict(source_rgb=f'/rgb/frame_{index:05d}.png',source_rgb_sha256=str(index)),
            raw_rows=rows,gray=np.zeros((180,240),np.uint8),scale=1.,frame_id=index)

    def test_each_frame_is_finalized_using_only_past_support(self):
        from uav_vision.scripts.online_detection import TemporalStream,stream_configuration
        row=lambda x:dict(bbox_xyxy=[x,40,x+12,52],detection_score=.95)
        stream=TemporalStream(7,stream_configuration());outputs=[]
        with patch('uav_vision.scripts.online_detection.estimate_motion',return_value=(np.eye(3),True)):
            for t in range(7):
                rows=[row(20)]
                if t in (2,3):rows.append(row(160))
                ready=stream.push(self._node(t,rows));outputs.extend(ready)
                self.assertEqual([node['index'] for node,_,_ in ready],[t])
                self.assertLessEqual(len(stream.history),2)
            self.assertEqual(stream.finish(),[])
        self.assertEqual([node['index'] for node,_,_ in outputs],list(range(7)))
        self.assertEqual(len(outputs[2][1]),1)
        self.assertEqual(outputs[2][2]['removed_indices'],[1])
        self.assertEqual(len(outputs[3][1]),2)
        self.assertEqual(outputs[3][2]['neighbor_frame_indices'][1],[2])

    def test_gpu_partition_keeps_whole_episodes_and_separate_frame_gaps(self):
        from uav_vision.scripts.online_detection import group_jobs,assign_jobs
        jobs=[(f'/data/{episode}/rgb/frame_{t:05d}.png',f'/out/{episode}/frame_{t:05d}')
            for episode in ['a','b','c'] for t in range(4)]
        groups=group_jobs(jobs);partitions=assign_jobs(groups,2)
        owners={}
        for rank,partition in enumerate(partitions):
            for source,_ in partition:
                episode=Path(source).parent.parent.name
                self.assertEqual(owners.setdefault(episode,rank),rank)
        self.assertEqual(sum(map(len,partitions)),12)

    def test_online_worker_saves_final_result_while_later_frames_are_still_being_detected(self):
        from queue import SimpleQueue
        import threading
        from uav_vision.scripts import online_detection as online
        from uav_vision.scripts import shared_observations as shared
        from uav_vision.scripts.dinov3_detector import sha256
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);first_saved=threading.Event();jobs=[]
            weights=root/'weights.pt';weights.write_bytes(b'fixture');binding=dict(weights_sha256=sha256(weights),confidence=.8)
            for frame in range(5):
                source=root/'data/episode_000001/rgb'/f'frame_{frame:05d}.png';source.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(240,180),'white').save(source)
                jobs.append((str(source),str(root/'out/episode_000001'/source.stem)))
            class Detector:
                def __init__(self,*args):self.frame=0;self.metadata=dict(weights_sha256=binding['weights_sha256'])
                def __call__(self,rgb):
                    if self.frame==1:
                        if not first_saved.wait(3):raise AssertionError('First output waited for a future detection')
                    rows=[Detection([20,40,32,52],.99)]
                    if self.frame==2:rows.append(Detection([160,100,172,112],.9))
                    self.frame+=1
                    return np.asarray([r.bbox_xyxy for r in rows],np.float32),np.asarray([r.score for r in rows],np.float32),np.ones((len(rows),1024),np.float32)
            original_save=online.save_final
            def save(node,*args):
                result=original_save(node,*args)
                if node['frame_id']==0:first_saved.set()
                return result
            queue=SimpleQueue()
            with patch.object(shared,'FrozenROIExtractor',Detector),patch.object(shared,'DEFAULT_ROOT',root/'shared'),patch.object(shared.ObservationStore,'_legacy_frame',return_value=None),patch.object(online,'save_final',side_effect=save), \
                 patch.object(online,'estimate_motion',return_value=(np.eye(3),True)):
                online.worker(jobs,str(weights),'cpu',.8,binding,queue)
            events=[]
            while not queue.empty():events.append(queue.get())
            self.assertEqual(sum(kind=='written' for kind,_ in events),5)
            stats=next(value for kind,value in events if kind=='temporal_stats')
            self.assertEqual(stats['removed_detections'],1)
            receipt=Path(jobs[2][1]+'.json');saved=json.loads(receipt.read_text())
            self.assertEqual((len(saved['detections']),len(saved['single_frame_detections'])),(1,2))
            queue=SimpleQueue()
            with patch.object(shared,'FrozenROIExtractor',side_effect=AssertionError('Cached native detections were not reused')),patch.object(shared,'DEFAULT_ROOT',root/'shared'), \
                 patch.object(online,'estimate_motion',return_value=(np.eye(3),True)):
                online.worker(jobs,str(weights),'cpu',.8,binding,queue)
            events=[]
            while not queue.empty():events.append(queue.get())
            self.assertEqual(sum(kind=='reused' for kind,_ in events),5)


class RelaxedEvaluationContracts(unittest.TestCase):
    @staticmethod
    def evaluate(boxes, gt, relaxed=True):
        from uav_vision.scripts.detection_report import frame_errors
        return frame_errors([dict(bbox_xyxy=b,detection_score=1-i*.01) for i,b in enumerate(boxes)],
            dict(boxes=gt,target_ids=list(range(len(gt)))),relaxed=relaxed)

    def test_near_small_box_is_rescued_without_changing_standard_metric(self):
        boxes=[[0,3,26,9]];gt=[[0,0,26,6]]
        strict=self.evaluate(boxes,gt,False);relaxed=self.evaluate(boxes,gt)
        self.assertEqual((strict['fp'],strict['fn']),(1,1))
        self.assertEqual((relaxed['fp'],relaxed['fn']),(0,0))
        self.assertEqual(relaxed['center_matches'][0]['distance_pixels'],3.)

    def test_distance_size_and_relative_radius_gates(self):
        for boxes,gt in [([[0,6.1,26,12.1]],[[0,0,26,6]]),
                         ([[0,2.1,4,6.1]],[[0,0,4,4]]),
                         ([[0,2.5,26,3.5]],[[0,0,26,6]])]:
            with self.subTest(boxes=boxes):
                e=self.evaluate(boxes,gt);self.assertEqual((e['fp'],e['fn']),(1,1))
        e=self.evaluate([[0,6,26,12]],[[0,0,26,6]])
        self.assertEqual((e['fp'],e['fn']),(0,0))

    def test_standard_matches_have_priority_and_gt_is_not_reused(self):
        e=self.evaluate([[0,3,26,9],[0,0,26,6]],[[0,0,26,6]])
        self.assertEqual((e['fp'],e['fn']),(1,0))
        self.assertEqual(e['false_positive_detections'][0]['prediction_index'],0)
        self.assertEqual(e['center_matches'],[])
        e=self.evaluate([[0,3,26,9],[0,3,26,9]],[[0,0,26,6]])
        self.assertEqual((e['fp'],e['fn'],len(e['center_matches'])),(1,0,1))

    def test_fallback_maximizes_one_to_one_matches_and_handles_empty_inputs(self):
        # First prediction can match either GT; second can only match GT 0.
        e=self.evaluate([[0,3,26,9],[-5,3,21,9]],[[0,0,26,6],[5,0,26,6]])
        self.assertEqual((e['fp'],e['fn'],len(e['center_matches'])),(0,0,2))
        for boxes,gt,expected in [([],[],(0,0)),([],[[0,0,4,4]],(0,1)),([[0,0,4,4]],[],(1,0))]:
            e=self.evaluate(boxes,gt);self.assertEqual((e['fp'],e['fn']),expected)

    def test_report_only_refreshes_metrics_images_and_removes_obsolete_directory(self):
        from uav_vision.scripts import dinov3_pipeline as pipeline, detection_report as report
        from uav_vision.scripts.dinov3_detector import sha256
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';output=root/'output';output.mkdir()
            binding=dict(confidence=.8,weights_sha256='fixture');results=[]
            for i,offset in enumerate([3,10]):
                source=data/f'episode_{i}/rgb/frame_00000.png';source.parent.mkdir(parents=True)
                Image.new('RGB',(120,80),'white').save(source)
                identity=dict(binding,source_rgb=str(source),source_rgb_sha256=sha256(source))
                rows=[dict(bbox_xyxy=[20,20+offset,46,26+offset],center_px=[33,23+offset],detection_score=.99)]
                stem=output/f'episode_{i}/frame_00000'
                pipeline.save((stem.with_suffix('.png'),stem.with_suffix('.json'),identity,np.asarray(Image.open(source))),rows,pipeline.execution())
                results.append(json.loads(stem.with_suffix('.json').read_text()))
            state=dict(status='complete',frames=2,completed_frames=2,reused_frames=0,identity=binding,
                input=str(data),output=str(output),started_unix=1.,finished_unix=2.)
            (output/'summary.json').write_text(json.dumps(state))
            (output/'detections.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
            truth=dict(episode='fixture',frame_idx=0,width=120,height=80,boxes=[[20,20,26,6]],role='test',target_ids=['a'])
            args=['--report-only','--export-error-images','--output',str(output)]
            with patch.object(report,'labels_for',return_value=truth):
                with patch.dict(report.RELAXED_MATCHING,center_max_pixels=0.):
                    pipeline.main(args)
                self.assertTrue((root/'output_errors/episode_0/frame_00000.png').exists())
                pipeline.main(args)
                current=json.loads((output/'summary.json').read_text())
                self.assertEqual(current['detection_metrics']['fn'],2)
                self.assertEqual(current['relaxed_detection_metrics']['fn'],1)
                self.assertEqual(current['error_frames'],1)
                self.assertFalse((root/'output_errors/episode_0').exists())
                self.assertTrue((root/'output_errors/episode_1/frame_00000.png').exists())
                self.assertEqual(len((output/'detections.jsonl').read_text().splitlines()),1)
                pipeline.main(args)
                self.assertEqual(json.loads((output/'summary.json').read_text())['error_visualizations']['reused'],1)


class GeometricExclusionContracts(unittest.TestCase):
    def test_error_view_distinguishes_tp_fp_and_missed_gt_without_changing_rgb(self):
        from uav_vision.scripts.detection_report import draw_error_image,ERROR_COLORS
        from uav_vision.scripts.dinov3_detector import sha256
        with tempfile.TemporaryDirectory() as temporary:
            source=Path(temporary)/'rgb.png';Image.new('RGB',(240,120),'white').save(source)
            original=source.read_bytes()
            saved=dict(identity=dict(source_rgb=str(source),source_rgb_sha256=sha256(source)),detections=[
                dict(bbox_xyxy=[20,50,50,75],detection_score=.99),
                dict(bbox_xyxy=[80,50,110,75],detection_score=.9)])
            errors=dict(fp=1,fn=1,false_positive_detections=[dict(prediction_index=1)],
                missed_ground_truth=[dict(target_id='target2',bbox_xyxy=[140,50,170,75])])
            with draw_error_image(saved,errors) as image:
                self.assertEqual(image.getpixel((20,60)),ERROR_COLORS['tp'])
                self.assertEqual(image.getpixel((80,60)),ERROR_COLORS['fp'])
                self.assertEqual(image.getpixel((140,60)),ERROR_COLORS['fn'])
            saved['detections']=[];errors.update(fp=0,false_positive_detections=[])
            with draw_error_image(saved,errors) as image:
                self.assertEqual(image.getpixel((140,60)),ERROR_COLORS['fn'])
            self.assertEqual(source.read_bytes(),original)

    def test_center_distance_uses_inclusive_euclidean_radius_without_overlap(self):
        # Second center is exactly 8 pixels away; diagonal third is farther.
        boxes=[[0,0,2,2],[8,0,10,2],[6,6,8,8]]
        np.testing.assert_array_equal(center_distance_indices(boxes,[.99,.95,.9]),[0,2])

    def test_center_distance_compares_only_retained_boxes_and_breaks_ties_stably(self):
        boxes=[[0,0,2,2],[6,0,8,2],[12,0,14,2]]
        np.testing.assert_array_equal(center_distance_indices(boxes,[.9,.9,.9]),[0,2])
        np.testing.assert_array_equal(center_distance_indices(boxes,[.9,.99,.9]),[1])
        self.assertEqual(center_distance_indices([],[]).dtype,np.dtype('int64'))
        for radius in [-1,np.nan,np.inf]:
            with self.subTest(radius=radius),self.assertRaises(ValueError):
                center_distance_indices(boxes,[.9,.9,.9],radius)

    def test_center_distance_runs_after_geometry_without_reviving_suppressed_boxes(self):
        candidates=[Detection([9,9,11,11],.99),Detection([9,15,11,17],.95),Detection([9,14,11,24],.9)]
        detector=object.__new__(DINOv3Detector)
        with patch('uav_vision.scripts.dinov3_detector.DINOv3Detector.detect',return_value=candidates):
            self.assertEqual(detector.detect(np.zeros((30,30,3),np.uint8)),[candidates[0]])

    def test_pipeline_defaults_to_confidence08_and_accepts_override(self):
        from uav_vision.scripts import dinov3_pipeline as pipeline
        with patch.object(pipeline.base,'main',return_value=0) as main, \
             patch.object(pipeline.base,'_worker'),patch.object(pipeline.base,'_write'):
            self.assertEqual(pipeline.main(['--export-error-images']),0)
            self.assertEqual(main.call_args.args[0],['--confidence','0.8'])
            self.assertEqual(pipeline.main(['--confidence','0.8','--confidence','0.9']),0)
            self.assertEqual(main.call_args.args[0],['--confidence','0.9'])
        self.assertEqual(pipeline.base.DEFAULT_OUTPUT.name,'dinov3_rgb')
        self.assertEqual(pipeline.base.exclusion_metadata()['center_distance_pixels'],8.)

    def test_different_input_is_rejected_before_summary_is_overwritten(self):
        from uav_vision.scripts import dinov3_inference as inference
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'rgb';source.mkdir()
            Image.new('RGB',(8,8)).save(source/'frame.png')
            weights=root/'weights.pt';weights.write_bytes(b'not loaded')
            output=root/'output';output.mkdir();summary=output/'summary.json'
            summary.write_text(json.dumps(dict(input=str(root/'other_input'),identity=dict(confidence=.45),status='complete')))
            before=summary.read_bytes()
            with self.assertRaisesRegex(ValueError,'different input directory'):
                inference.main(['--input',str(source),'--output',str(output),'--weights',str(weights),'--device','cpu'])
            self.assertEqual(summary.read_bytes(),before)

    def test_frame_settings_change_overwrites_and_matching_results_are_reused(self):
        from uav_vision.scripts.dinov3_pipeline import load,save,execution
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'frame.png';Image.new('RGB',(16,16)).save(source)
            stem=root/'output/frame';job=(source,stem)
            old=dict(confidence=.45);new=dict(confidence=.8)
            rows=[dict(detection_id=0,bbox_xyxy=[1,2,5,7],center_px=[3,4.5],detection_score=.7)]
            save(load(job,old),rows,execution())
            self.assertIsNone(load(job,old))
            save(load(job,new),[],execution())
            saved=json.loads(stem.with_suffix('.json').read_text())
            self.assertEqual(saved['identity']['confidence'],.8)
            self.assertEqual(saved['detections'],[])
            self.assertIsNone(load(job,new))
            stem.with_suffix('.png').write_bytes(b'incomplete image')
            save(load(job,new),[],execution())
            self.assertIsNone(load(job,new))

    def test_thin_duplicate_with_low_box_iou_keeps_highest_score(self):
        # Actual remaining pair from episode_000920/frame_00009, with IoU 0.313.
        boxes = np.array([
            [712.646728515625, 532.2752075195312, 743.353271484375, 539.7247924804688],
            [711.9892578125, 527.9156494140625, 744.0107421875, 536.0843505859375],
        ])
        kept = exclusive_indices(boxes, [.9999792575836182, .9985221028327942])
        np.testing.assert_array_equal(kept, [0])

    def test_two_close_disjoint_targets_are_preserved(self):
        boxes = [[10, 10, 40, 18], [10, 19, 40, 27]]
        np.testing.assert_array_equal(exclusive_indices(boxes, [.8, .9]), [1, 0])

    def test_equal_scores_preserve_input_order_and_empty_result_has_index_dtype(self):
        boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [30, 0, 40, 10]]
        np.testing.assert_array_equal(exclusive_indices(boxes, [.8, .8, .9]), [2, 0])
        kept = exclusive_indices(np.empty((0, 4)), np.empty(0))
        self.assertEqual(kept.shape, (0,))
        self.assertEqual(kept.dtype, np.dtype('int64'))

    def test_suppressed_box_cannot_suppress_a_neighbor(self):
        # A overlaps B, B overlaps C, while A and C pass the exclusion rule.
        boxes = [[0, 0, 10, 10], [4, 0, 14, 10], [8, 0, 18, 10]]
        np.testing.assert_array_equal(exclusive_indices(boxes, [.9, .8, .7]), [0, 2])

    def test_invalid_geometry_and_scores_are_rejected(self):
        invalid = [
            ([[0, 0, 0, 10]], [.9]),
            ([[10, 0, 0, 10]], [.9]),
            ([[0, 10, 10, 0]], [.9]),
            ([[0, 0, np.nan, 10]], [.9]),
            ([[0, 0, np.inf, 10]], [.9]),
            ([[0, 0, 10]], [.9]),
            ([[0, 0, 10, 10]], []),
            ([[0, 0, 10, 10]], [[.9]]),
            ([[0, 0, 10, 10]], [np.nan]),
            ([[0, 0, 10, 10]], [np.inf]),
        ]
        for boxes, scores in invalid:
            with self.subTest(boxes=boxes, scores=scores), self.assertRaises(ValueError):
                exclusive_indices(boxes, scores)

    def test_detect_filters_native_rgb_results_and_preserves_selected_objects(self):
        candidates = [
            Detection([10, 10, 40, 18], .8, label='drone'),
            Detection([10, 14, 40, 22], .9, label='drone'),
            Detection([70, 10, 100, 18], .7, label='drone'),
        ]
        detector = object.__new__(DINOv3Detector)
        rgb = np.zeros((40, 120, 3), np.uint8)
        with patch('uav_vision.scripts.dinov3_detector.DINOv3Detector.detect',
                   return_value=candidates) as native_detect:
            result = detector.detect(rgb)
        native_detect.assert_called_once_with(rgb)
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], candidates[1])
        self.assertIs(result[1], candidates[2])
        np.testing.assert_array_equal(result[0].center_px, [25, 18])
        with patch('uav_vision.scripts.dinov3_detector.DINOv3Detector.detect', return_value=[]):
            self.assertEqual(detector.detect(rgb), [])


if __name__ == "__main__":
    unittest.main()
