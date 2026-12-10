import ast
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from world_model.scripts import source_compatibility as compatibility, workflow


class LayoutTests(unittest.TestCase):
    def test_relative_imports_including_deferred_visualization(self):
        root = compatibility.ROOT
        for path in root.rglob('*.py'):
            if 'tests' in path.parts:
                continue
            package = 'world_model.' + '.'.join(path.parent.relative_to(root).parts)
            package = package.rstrip('.')
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level:
                    name = importlib.util.resolve_name('.' * node.level + (node.module or ''), package)
                    with self.subTest(file=str(path.relative_to(root)), module=name):
                        self.assertIsNotNone(importlib.util.find_spec(name))

    def test_source_edit_invalidates_historical_identity(self):
        path = compatibility.ROOT / 'src/data.py'
        before = compatibility.source_sha(path)
        original = compatibility._sha
        with patch.object(compatibility, '_sha', side_effect=lambda p: 'changed' if Path(p) == path else original(p)):
            self.assertEqual(compatibility.source_sha(path), 'changed')
            self.assertNotEqual(compatibility.source_sha(path), before)

    def test_world_model_does_not_import_legacy_motion_filter(self):
        for path in compatibility.ROOT.rglob('*.py'):
            if 'tests' in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual((node.module or '').split('.')[-1], 'motion', str(path))
                    self.assertNotIn('IMM', [alias.name for alias in node.names], str(path))

    def invoke(self, arguments, return_value=0):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'complete.json').write_text('{}')
            with patch.object(workflow, 'launch', return_value=return_value) as launch:
                status = workflow.main(['--localization-root', directory, *arguments])
        return status, launch.call_args_list

    def test_completed_stages_are_only_checked_in_order(self):
        status, calls = self.invoke([])
        self.assertEqual(status, 0)
        self.assertEqual([call.args[0] for call in calls], [
            'world_model.scripts.run_state',
            'world_model.scripts.prepare_oof',
            'world_model.scripts.train_dynamics',
        ])
        self.assertTrue(all(call.kwargs.get('check') for call in calls))

    def test_read_only_stops_without_training(self):
        status, calls = self.invoke(['--check-only'], return_value=1)
        self.assertEqual(status, 1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0].kwargs['check'])

    def test_g1_only_does_not_start_training(self):
        status, calls = self.invoke(['--g1-only'])
        self.assertEqual(status, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[0], 'world_model.scripts.run_state')


if __name__ == '__main__':
    unittest.main()
