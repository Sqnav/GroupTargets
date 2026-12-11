"""Only continuous GS-JEM is launched; frozen baselines are evaluation inputs."""
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

from multimodal_fusion import workflow


class WorkflowRouting(unittest.TestCase):
    def invoke(self, arguments, completed=False):
        calls = []
        def launch(module, args, device, resources, check=False):
            calls.append((module, args, device, resources, check))
            return 0 if completed or not check else 1
        with patch.object(workflow, 'launch', side_effect=launch):
            result = workflow.main(['--parallel-mode', 'ddp', *arguments])
        return result, calls

    def test_default_routes_only_continuous_model(self):
        status, calls = self.invoke([])
        self.assertEqual(status, 0)
        self.assertEqual([x[0] for x in calls], ['multimodal_fusion.gs_jem.run']*2)
        args = calls[-1][1]
        self.assertTrue(args[args.index('--localization-output')+1].endswith('/localization/GS_JEM_CONTINUOUS'))
        for flag in ('--baseline-root', '--radar-root', '--sigma-calibration-file', '--output', '--shared-output'):
            self.assertIn(flag, args)

    def test_completed_gsjem_skips_resource_allocation_and_training(self):
        status, calls = self.invoke(['--train-only', '--no-plots'], completed=True)
        self.assertEqual(status, 0)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][-1])
        self.assertEqual(calls[0][3], [])

    def test_check_only_does_not_train(self):
        status, calls = self.invoke(['--check-only'])
        self.assertEqual(status, 1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][-1])

    def test_removed_producers_and_unknown_arguments_are_rejected(self):
        for arguments in (['--model', 'b2'], ['--queries-only'], ['--shared-only'],
                          ['--diagnostics-only'], ['--misspelled-option']):
            with self.subTest(arguments=arguments), redirect_stderr(StringIO()), \
                 patch.object(workflow, 'launch') as launch, self.assertRaises(SystemExit) as error:
                workflow.main(arguments)
            self.assertEqual(error.exception.code, 2)
            launch.assert_not_called()

    def test_read_only_inputs_and_training_overrides_are_forwarded(self):
        status, calls = self.invoke(['--protocol-data-root', '/tmp/data', '--protocol-splits', '/tmp/splits.json',
                                    '--output', '/tmp/frozen_queries', '--shared-output', '/tmp/frozen_evidence',
                                    '--sigma-calibration-file', '/tmp/calibration.json', '--epochs', '2',
                                    '--batch-size', '8', '--max-episodes-per-split', '1'])
        self.assertEqual(status, 0)
        args = calls[-1][1]
        expected = {'--data-root': '/tmp/data', '--splits': '/tmp/splits.json', '--output': '/tmp/frozen_queries',
                    '--shared-output': '/tmp/frozen_evidence', '--sigma-calibration-file': '/tmp/calibration.json',
                    '--epochs': '2', '--batch-size': '8', '--max-episodes-per-split': '1'}
        for flag, value in expected.items():
            self.assertEqual(args[args.index(flag)+1], value)

    def test_single_gpu_mode_and_resource_overrides(self):
        calls = []
        with patch.object(workflow, 'launch', side_effect=lambda *a, **kw: calls.append((a, kw)) or 0):
            workflow.main(['--parallel-mode', 'single', '--resource-plan', '--gpu-min-free-gib', '20'])
        self.assertEqual(len(calls), 1)
        resources = calls[0][0][3]
        self.assertEqual(resources, ['--gpu-min-free-gib', '20', '--gpu-count', '1', '--resource-plan'])

    def test_visualization_only_uses_continuous_figures(self):
        with patch.object(workflow.subprocess, 'call', return_value=0) as call, \
             patch.object(workflow, 'launch') as launch:
            result = workflow.main(['--visualize-only', '--check-only', '--localization-output', '/tmp/continuous'])
        self.assertEqual(result, 0)
        self.assertEqual(call.call_args.args[0][-4:],
                         ['multimodal_fusion.gs_jem.visualize', '--root', '/tmp/continuous', '--check-only'])
        launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
