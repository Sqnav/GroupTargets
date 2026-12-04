import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uav_vision import layout

class LayoutTests(unittest.TestCase):
    def test_workflow_metadata_and_old_aliases(self):
        from results_layout import result_path
        with tempfile.TemporaryDirectory() as d:
            project=Path(d);vision=project/'results/uav_vision'
            metadata=vision/'.workflow';metadata.mkdir(parents=True)
            (metadata/'path_aliases.json').write_text(json.dumps({'paths':{
                'results/uav_vision/detection/observations/old':'results/uav_vision/detection/frame_features_cache/episode_000001/frame_00000',
                'results/uav_vision/localization/_exports/old':'results/uav_vision/.workflow/current'}}))
            self.assertEqual(result_path(vision/'localization/export_status/current/complete.json',project),metadata/'current/complete.json')
            self.assertEqual(result_path(vision/'localization/_exports/old/manifest.json',project),metadata/'current/manifest.json')
            self.assertEqual(result_path(vision/'detection/observations/old.npz',project),vision/'detection/frame_features_cache/episode_000001/frame_00000.npz')

    def test_old_completed_inputs_are_read_without_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/'results/uav_vision/history/radar_vision_localization/visual_depth';old.mkdir(parents=True)
            self.assertEqual(layout.baseline_path(root),old)
            new=root/'results/uav_vision/localization/training';new.mkdir(parents=True)
            self.assertEqual(layout.baseline_path(root),new)
            oldphase=root/'results/uav_vision/history/radar_vision_localization/phase15/abcdef';oldphase.mkdir(parents=True)
            self.assertEqual(layout.phase_path(root,'abcdef'),oldphase)
            self.assertEqual(layout.phase_path(root,'new'),root/'results/uav_vision/localization/validation_oof_cache/validation_000001')

    def test_work_cache_migration_waits_for_writer_and_preserves_artifacts(self):
        import fcntl
        from results_layout import result_path
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'results/uav_vision/phase15/abcdef'
            run.mkdir(parents=True);file=run/'acceptance.json';file.write_bytes(b'{"score": 1}\n')
            inode=file.stat().st_ino
            with (run/'.phase15.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                layout.organize_work_cache(root)
                self.assertTrue(file.exists())
                self.assertEqual(layout.phase_path(root,'abcdef'),run)
                self.assertEqual(result_path(file,root),file)
            layout.organize_work_cache(root)
            target=root/'results/uav_vision/localization/validation_oof_cache/abcdef'
            self.assertFalse(run.parent.exists())
            self.assertEqual((target/'acceptance.json').read_bytes(),b'{"score": 1}\n')
            self.assertEqual((target/'acceptance.json').stat().st_ino,inode)
            self.assertEqual(result_path(file,root),target/'acceptance.json')
            self.assertEqual(layout.phase_path(root,'abcdef'),target)
            layout.organize_work_cache(root)
            self.assertEqual((target/'acceptance.json').stat().st_ino,inode)

    def test_unrecognized_source_edit_invalidates_migration_pair(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'configs').mkdir();p=root/'example.py';p.write_text('value=1\n')
            current=hashlib.sha256(p.read_bytes()).hexdigest()
            (root/'configs/source_migration.json').write_text(json.dumps(dict(files={'example.py':dict(current_sha=current,previous_sha='old-hash',previous_path='code/old/example.py')})))
            layout._migration.cache_clear()
            try:
                with patch.object(layout,'PACKAGE',root):
                    self.assertEqual(layout.source_sha256(p),'old-hash')
                    self.assertEqual(layout.source_name(p,root),'code/old/example.py')
                    p.write_text('value=2\n')
                    self.assertNotEqual(layout.source_sha256(p),'old-hash')
                    self.assertEqual(layout.source_name(p,root),'example.py')
            finally:layout._migration.cache_clear()

    def test_long_running_process_refreshes_published_source_pairs(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'configs').mkdir();source=root/'example.py'
            manifest=root/'configs/source_migration.json'
            def publish():
                checksum=hashlib.sha256(source.read_bytes()).hexdigest()
                tmp=manifest.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(files={'example.py':dict(current_sha=checksum,
                    previous_sha='stable-numerical-identity',previous_path='old/example.py')})))
                tmp.replace(manifest)
            source.write_text('value=1\n');publish()
            with patch.object(layout,'PACKAGE',root):
                self.assertEqual(layout.source_sha256(source),'stable-numerical-identity')
                source.write_text('# storage-only edit\nvalue=1\n')
                self.assertNotEqual(layout.source_sha256(source),'stable-numerical-identity')
                publish()  # same process, without manually clearing its cache
                self.assertEqual(layout.source_sha256(source),'stable-numerical-identity')
                source.write_text('value=2\n')
                self.assertNotEqual(layout.source_sha256(source),'stable-numerical-identity')

if __name__=='__main__':unittest.main()
