"""Source moves retain identities only for a complete exact audited package."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from WAM import layout


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='wam_layout_')
        self.addCleanup(self.temporary.cleanup)
        self.package = Path(self.temporary.name) / 'WAM'
        shutil.copytree(layout.PACKAGE, self.package,
                        ignore=shutil.ignore_patterns('__pycache__', 'tests'))
        self.manifest_path = self.package / 'configs/source_migration.json'
        self.manifest = dict(schema=layout.MIGRATION_SCHEMA,
            files={name: dict(previous_sha256=value, current_path=layout.SOURCE_MOVES[name])
                   for name, value in layout.LEGACY_SOURCES.items()},
            current_sources_sha256={Path(path).relative_to(self.package).as_posix(): value
                                    for path, value in layout._runtime_sources(self.package).items()},
            equivalent_previous_sha256={'workflow.py': [layout.LEGACY_WORKFLOW_50_SHA]})
        self.write_manifest()

    def write_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2))

    def binding(self):
        return dict(schema='group_wam_gt_v1', model={'backend': 'native', 'horizon': 8},
                    episodes={'train': ['episode_000001'], 'validation': ['episode_000801']},
                    sources_sha256={**layout.source_bindings(self.package), '/fixture/frames.jsonl': 'gt-sha'})

    def test_layout_constants(self):
        self.assertEqual(layout.PROJECT, layout.PACKAGE.parents[1])
        for name in ('configs', 'docs', 'scripts', 'src'):
            self.assertEqual(getattr(layout, name.upper()), layout.PACKAGE / name)
        self.assertEqual(layout.DATA, layout.PROJECT / 'data')
        self.assertEqual(layout.RESULTS, layout.PROJECT / 'results/joint_processing/WAM')
        self.assertEqual(layout.DEFAULT_OUTPUT, layout.RESULTS / 'gt_native')
        self.assertEqual(layout.SPLITS, layout.PROJECT / 'code/uav_vision/configs/dataset_split.json')

    def test_audited_package_retains_all_nine_old_logical_sources(self):
        values = layout.source_bindings(self.package)
        self.assertEqual(values, {str(self.package / name): value for name, value in layout.LEGACY_SOURCES.items()})
        self.assertEqual(set(self.manifest['current_sources_sha256']), layout.EXPECTED_RUNTIME)

    def test_actual_execution_includes_src_helper_inits_and_manifest(self):
        values = layout.execution_sources(self.package)
        self.assertIn(str(self.package / 'src/model.py'), values)
        self.assertIn(str(self.package / 'scripts/workflow.py'), values)
        self.assertIn(str(self.package / 'layout.py'), values)
        self.assertIn(str(self.package / 'src/__init__.py'), values)
        self.assertEqual(values[str(self.manifest_path)], hashlib.sha256(self.manifest_path.read_bytes()).hexdigest())

    def test_changed_src_disables_logical_hash_reuse(self):
        model = self.package / 'src/model.py'
        model.write_text(model.read_text() + '\n# source drift\n')
        values = layout.source_bindings(self.package)
        self.assertIn(str(model), values)
        self.assertNotIn(str(self.package / 'model.py'), values)
        self.assertEqual(values[str(model)], hashlib.sha256(model.read_bytes()).hexdigest())

    def test_added_runtime_file_is_in_fallback_and_disables_compatibility(self):
        for name in ('src/new_module.py', 'new_root.py'):
            with self.subTest(name=name):
                path = self.package / name
                path.write_text('VALUE = 1\n')
                values = layout.source_bindings(self.package)
                self.assertIn(str(path), values)
                self.assertIn(str(self.package / 'src/model.py'), values)
                path.unlink()

    def test_manifest_drift_or_invalid_json_disables_reuse(self):
        self.manifest['files']['model.py']['previous_sha256'] = 'unknown'
        self.write_manifest()
        self.assertIn(str(self.package / 'src/model.py'), layout.source_bindings(self.package))
        self.manifest_path.write_text('{')
        self.assertIn(str(self.package / 'src/model.py'), layout.source_bindings(self.package))

    def test_proven_default_50_binding_matches_without_mutation(self):
        current = self.binding()
        previous = deepcopy(current)
        previous['sources_sha256'][str(self.package / 'workflow.py')] = layout.LEGACY_WORKFLOW_50_SHA
        saved = deepcopy(previous)
        self.assertTrue(layout.bindings_match(previous, current, self.package))
        self.assertEqual(previous, saved)

    def test_unknown_sha_gt_scope_and_config_changes_are_rejected(self):
        current = self.binding()
        changes = (
            lambda item: item['sources_sha256'].__setitem__(str(self.package / 'workflow.py'), 'unknown'),
            lambda item: item['sources_sha256'].__setitem__('/fixture/frames.jsonl', 'changed-gt'),
            lambda item: item['model'].__setitem__('horizon', 5),
            lambda item: item['episodes'].__setitem__('train', ['episode_000002']),
        )
        for change in changes:
            previous = deepcopy(current)
            previous['sources_sha256'][str(self.package / 'workflow.py')] = layout.LEGACY_WORKFLOW_50_SHA
            change(previous)
            self.assertFalse(layout.bindings_match(previous, current, self.package))

    def test_legacy_equivalence_requires_all_current_runtime_files_unchanged(self):
        current = self.binding()
        previous = deepcopy(current)
        previous['sources_sha256'][str(self.package / 'workflow.py')] = layout.LEGACY_WORKFLOW_50_SHA
        path = self.package / 'src/model.py'
        path.write_text(path.read_text() + '\n# changed\n')
        self.assertFalse(layout.bindings_match(previous, current, self.package))
        actual = self.binding()
        self.assertTrue(layout.bindings_match(actual, deepcopy(actual), self.package))


if __name__ == '__main__':
    unittest.main()
