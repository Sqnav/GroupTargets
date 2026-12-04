"""Shared cache and cross-pipeline identity contracts; no real GPU/model needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from uav_vision.scripts import shared_observations as shared
from uav_vision.scripts.observation_links import link_frame
from uav_vision.scripts import observation_links, module_outputs


class SharedObservationsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.weights=self.root/'weights';self.weights.write_bytes(b'weights')
        self.source=self.root/'episode_000001/rgb/frame_00000.png';self.source.parent.mkdir(parents=True)
        Image.new('RGB',(32,32)).save(self.source)
        self.values=(np.array([[1,2,11,12],[16,2,26,12]],np.float32),np.array([.9,.95],np.float32),np.ones((2,1024),np.float32))

    def store(self,**kw):
        return shared.ObservationStore(self.weights,root=self.root/'shared',baseline=self.root/'absent',**kw)

    def test_two_consumers_reuse_without_detector_and_corruption_rejected(self):
        with patch.object(shared,'FrozenROIExtractor') as constructor:
            constructor.return_value.return_value=self.values
            first=self.store().get(self.source)
            second=self.store().get(self.source)
            self.assertEqual(constructor.call_count,1)
        self.assertEqual(shared.rows_for(first),shared.rows_for(second))
        self.assertEqual(set(np.load(first['file']).files),{'boxes','scores','roi'})
        Path(first['file']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError,'corrupted'):self.store().get(self.source)

    def test_weight_confidence_rgb_changes_never_reuse(self):
        with patch.object(shared,'FrozenROIExtractor') as constructor:
            constructor.return_value.return_value=self.values
            keys=[self.store().get(self.source)['key'],self.store(confidence=.9).get(self.source)['key']]
            self.weights.write_bytes(b'other weights');keys.append(self.store().get(self.source)['key'])
            Image.new('RGB',(32,32),'red').save(self.source);keys.append(self.store().get(self.source)['key'])
            self.assertEqual(len(set(keys)),4);self.assertEqual(constructor.call_count,4)

    def test_readable_frame_names_keep_old_configurations_reusable(self):
        with patch.object(shared,'FrozenROIExtractor') as constructor:
            constructor.return_value.return_value=self.values
            first=self.store().get(self.source)
            second=self.store(confidence=.9).get(self.source)
            reused=self.store().get(self.source)
        self.assertEqual(Path(first['file']).name,'frame_00000.npz')
        self.assertEqual(Path(first['file']).parent.name,'episode_000001')
        self.assertEqual(Path(second['file']).name,'frame_00000__version_002.npz')
        self.assertEqual(first['key'],reused['key'])
        self.assertEqual(first['file'],reused['file'])
        self.assertEqual(constructor.call_count,2)

    def test_read_only_missing_cache_never_constructs_model(self):
        with patch.object(shared,'FrozenROIExtractor',side_effect=AssertionError('GPU forbidden')):
            self.assertIsNone(self.store().get(self.source,allow_compute=False))

    def test_moving_cache_owner_preserves_identity_and_never_recomputes(self):
        with patch.object(shared.ObservationStore,'_legacy_frame',return_value=self.values):
            before=self.store().get(self.source)
        old=Path(before['file']);checksum=shared.sha256(old);receipt=old.with_suffix('.json').read_bytes()
        destination=self.root/'detection';destination.mkdir()
        (self.root/'shared/frame_features_cache').rename(destination/'frame_features_cache')
        with patch.object(shared,'DEFAULT_ROOT',destination), \
             patch.object(shared,'FrozenROIExtractor',side_effect=AssertionError('Must reuse moved cache')), \
             patch.object(shared.ObservationStore,'_legacy_frame',side_effect=AssertionError('Must reuse moved cache')):
            after=shared.ObservationStore(self.weights).get(self.source,allow_compute=False)
        self.assertEqual(before['key'],after['key'])
        self.assertEqual(before['identity'],after['identity'])
        self.assertEqual(shared.sha256(after['file']),checksum)
        self.assertEqual(Path(after['file']).with_suffix('.json').read_bytes(),receipt)
        for name in ('boxes','scores','roi'):np.testing.assert_array_equal(before[name],after[name])
        self.assertTrue(Path(shared.rows_for(after)[0]['roi_feature_ref']['file']).is_relative_to(destination))

    def test_identity_export_owns_mapping_but_reuses_detection_roi(self):
        detection=self.root/'detection';mapping=self.root/'association/id_mapping'
        baseline=self.root/'baseline';baseline.mkdir();phase=self.root/'phase/run1'
        episode=phase/'dev/episode_000001';episode.mkdir(parents=True)
        config=dict(detector_weights=str(self.weights),confidence=.8,data_root=str(self.root))
        (baseline/'run_config.json').write_text(json.dumps(dict(config=config)))
        source_index=self.source.parent.parent/'frames.jsonl'
        source_index.write_text(json.dumps(dict(frame_idx=0,rgb_path='rgb/frame_00000.png'))+'\n')
        with patch.object(shared.ObservationStore,'_legacy_frame',return_value=self.values):
            obs=shared.ObservationStore(self.weights,root=detection).get(self.source)
        frame=dict(episode_id='episode_000001',frame_idx=0,observations=[
            dict(r,track_id=i+1) for i,r in enumerate(shared.rows_for(obs))])
        (episode/'frames.jsonl').write_text(json.dumps(frame)+'\n')
        artifacts={'dev/episode_000001/frames.jsonl':shared.sha256(episode/'frames.jsonl')}
        (phase/'artifacts.json').write_text(json.dumps(artifacts))
        (phase/'complete.json').write_text(json.dumps(dict(run_fingerprint='fixture',artifacts_sha=shared.sha256(phase/'artifacts.json'))))
        with patch.object(shared,'DEFAULT_ROOT',detection), \
             patch.object(observation_links,'ID_MAPPING_ROOT',mapping),patch.object(module_outputs,'ID_MAPPING_ROOT',mapping), \
             patch.object(shared,'FrozenROIExtractor',side_effect=AssertionError('Cache required')):
            meta=observation_links.export_links(baseline,phase,detection/'absent')
            reused=module_outputs.reusable_links(phase,detection/'absent')
        self.assertTrue(Path(meta['file']).is_relative_to(mapping))
        self.assertEqual(reused['sha256'],meta['sha256'])
        rows=[json.loads(s) for s in Path(meta['file']).read_text().splitlines()]
        self.assertEqual(len(rows),2)
        self.assertTrue(all(Path(row['roi_feature_ref']['file']).is_relative_to(detection/'frame_features_cache') for row in rows))
        self.assertFalse(list(mapping.rglob('*.npz')))
        self.assertFalse((detection/'associations').exists())

    def test_links_do_not_confuse_same_numbered_2d_and_3d_tracks(self):
        with patch.object(shared.ObservationStore,'_legacy_frame',return_value=self.values):obs=self.store().get(self.source)
        rows=shared.rows_for(obs)
        old=dict(obs['identity']['binding'],source_rgb=str(self.source),source_rgb_sha256=obs['identity']['source_rgb_sha256'])
        old['duplicate_filter']=old.pop('exclusion')
        kept=[dict(rows[0],track_uid='episode_000001/UAV009')]
        receipt=dict(identity=old,single_frame_detections=rows,single_frame_detections_sha256=shared.digest(rows),detections=kept,detections_sha256=shared.digest(kept))
        frame=dict(episode_id='episode_000001',frame_idx=0,observations=[dict(r,track_id=i+1) for i,r in enumerate(rows)])
        links=link_frame(frame,obs,receipt)
        self.assertEqual(links[0]['track_2d_uid'],'episode_000001/UAV009')
        self.assertEqual(links[0]['track_3d_id'],1)
        self.assertEqual(links[1]['association_status'],'filtered_by_detection_temporal_rules')
        self.assertIsNone(links[1]['track_2d_uid'])
        self.assertTrue(all(r['track_2d_uid'] is None for r in link_frame(frame,obs)))
        receipt['identity']['confidence']=.5
        self.assertEqual(link_frame(frame,obs,receipt)[0]['association_status'],'detection_provenance_mismatch')

    def test_localization_box_mismatch_is_not_nearest_neighbor_matched(self):
        with patch.object(shared.ObservationStore,'_legacy_frame',return_value=self.values):obs=self.store().get(self.source)
        frame=dict(episode_id='episode_000001',frame_idx=0,observations=[dict(bbox_xyxy=[1,2,10,12],detection_confidence=.9,detection_id=0,track_id=1)])
        with self.assertRaisesRegex(ValueError,'uniquely match'):link_frame(frame,obs)


if __name__=='__main__':unittest.main()
