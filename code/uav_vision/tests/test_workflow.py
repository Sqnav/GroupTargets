"""Automatic entry routing contracts; no training, GPU query or real data read."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from uav_vision.scripts.phase15 import pipeline
from uav_vision.scripts.phase15 import data as phase_data
import runtime_resources


class AutomaticWorkflowTests(unittest.TestCase):
    def setUp(self):
        from uav_vision.scripts import workflow
        self.workflow=workflow
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.output=self.root/'baseline'
        self.output.mkdir()
        config=json.loads((Path(__file__).resolve().parents[1]/'configs/depth.json').read_text())
        config['output']=str(self.output)
        self.config_path=self.root/'depth.json'
        self.config_path.write_text(json.dumps(config))
        self.config=config

    def exercise(self,args=(),complete=True,phase_complete=False,world_size=2):
        state={'complete':complete}
        calls=[]
        def status(config):
            return dict(status='complete' if state['complete'] else 'needs_training',
                completed_epochs=50 if state['complete'] else 20,world_size=world_size,reason='fixture incomplete')
        def execute(kind,command):
            calls.append((kind,list(command)))
            if self.is_training(command):state['complete']=True
            return 0
        store=MagicMock()
        store.config=self.config
        store.run=dict(feature_fingerprint='fixture-features')
        manifest=dict(run_fingerprint='fixture-run',mode='dev_and_train_oof')
        with ExitStack() as stack:
            stack.enter_context(patch.object(self.workflow,'organize_work_cache'))
            stack.enter_context(patch.object(self.workflow,'baseline_status',side_effect=status))
            stack.enter_context(patch.object(self.workflow,'detector_status',return_value=dict(status='complete',weights_sha256='fixture')))
            stack.enter_context(patch.object(self.workflow,'detection_status',return_value=dict(status='complete')))
            stack.enter_context(patch.object(self.workflow,'feature_status',return_value=dict(status='complete')))
            finish=stack.enter_context(patch.object(self.workflow,'finish_outputs',return_value=0))
            stack.enter_context(patch.object(self.workflow,'output_status',return_value=dict(status='complete')))
            stack.enter_context(patch.object(self.workflow,'visualization_status',return_value=dict(status='complete')))
            # Keep this routing fixture independent of real, already-generated 3-D images.
            stack.enter_context(patch.object(self.workflow,'group_visualization_status',return_value=dict(status='complete')))
            run=stack.enter_context(patch.object(runtime_resources,'run',side_effect=execute))
            stack.enter_context(patch.object(phase_data,'FeatureStore',return_value=store))
            stack.enter_context(patch.object(pipeline,'execution_plan',return_value=(manifest,self.root/'phase')))
            stack.enter_context(patch.object(pipeline,'verify_complete',return_value=phase_complete))
            # Accept either module-level imports or lazy imports from the canonical modules.
            if hasattr(self.workflow,'FeatureStore'):
                stack.enter_context(patch.object(self.workflow,'FeatureStore',return_value=store))
            if hasattr(self.workflow,'execution_plan'):
                stack.enter_context(patch.object(self.workflow,'execution_plan',return_value=(manifest,self.root/'phase')))
            if hasattr(self.workflow,'verify_complete'):
                stack.enter_context(patch.object(self.workflow,'verify_complete',return_value=phase_complete))
            if hasattr(self.workflow,'run_resources'):
                stack.enter_context(patch.object(self.workflow,'run_resources',side_effect=execute))
            with redirect_stdout(io.StringIO()):
                result=self.workflow.main(['--config',str(self.config_path),'--phase15',*args])
            self.finished_calls=finish.call_args_list
        self.assertIn(result,(None,0))
        return calls

    @staticmethod
    def is_training(command):
        return any(str(token) in ('uav_vision.scripts.launch',
            'uav_vision.scripts.train') for token in command)

    @staticmethod
    def option(command,name):
        for i,token in enumerate(command):
            if token==name:return str(command[i+1])
            if str(token).startswith(name+'='):return str(token).split('=',1)[1]
        return None

    def test_complete_baseline_skips_depth_training(self):
        calls=self.exercise(complete=True)
        self.assertEqual(len(calls),1)
        self.assertFalse(self.is_training(calls[0][1]))
        self.assertIn('uav_vision.scripts.phase15.pipeline',calls[0][1])

    def test_incomplete_baseline_trains_then_enters_phase(self):
        calls=self.exercise(complete=False)
        self.assertEqual(len(calls),2)
        self.assertTrue(self.is_training(calls[0][1]))
        self.assertFalse(self.is_training(calls[1][1]))
        self.assertEqual(self.option(calls[0][1],'--gpu-count'),'2')

    def test_explicit_epoch_extension_preserves_resume_gpu_count(self):
        calls=self.exercise(['--epochs','100'],complete=False,world_size=3)
        self.assertEqual(len(calls),2)
        self.assertEqual(self.option(calls[0][1],'--epochs'),'100')
        self.assertEqual(self.option(calls[0][1],'--gpu-count'),'3')
        self.assertIsNone(self.option(calls[1][1],'--epochs'))

    def test_extract_only_does_not_enter_phase(self):
        calls=self.exercise(['--extract-only'],complete=False)
        self.assertEqual(len(calls),1)
        self.assertTrue(self.is_training(calls[0][1]))
        self.assertIn('--extract-only',calls[0][1])

    def test_small_smoke_run_does_not_enter_full_phase(self):
        calls=self.exercise(['--max-episodes-per-split','1'],complete=False)
        self.assertEqual(len(calls),1)
        self.assertTrue(self.is_training(calls[0][1]))
        self.assertEqual(self.option(calls[0][1],'--max-episodes-per-split'),'1')

    def test_output_override_is_forwarded_as_phase_baseline(self):
        custom=self.root/'custom'
        custom.mkdir()
        calls=self.exercise(['--output',str(custom)],complete=True)
        self.assertEqual(len(calls),1)
        self.assertEqual(Path(self.option(calls[0][1],'--baseline')),custom)
        self.assertNotIn('--output',calls[0][1])

    def test_completed_phase_reuses_without_gpu_allocation(self):
        self.assertEqual(self.exercise(complete=True,phase_complete=True),[])

    def test_status_and_plan_do_not_execute_stages(self):
        for option in ('--status','--resource-plan'):
            with self.subTest(option=option):
                calls=self.exercise([option],complete=False)
                if option=='--status':self.assertEqual(calls,[])
                else:
                    self.assertEqual(len(calls),1)
                    self.assertIn('--resource-plan',calls[0][1])

    def test_completed_stage_checks_do_not_export_modules(self):
        for flag in ('--status','--resource-plan'):
            self.assertEqual(self.exercise([flag],complete=True,phase_complete=True),[])
            self.assertEqual(self.finished_calls,[])

    def test_completed_phase_exports_to_custom_results_root(self):
        target=self.root/'four_modules'
        self.exercise(['--results-root',str(target)],complete=True,phase_complete=True)
        self.assertEqual(len(self.finished_calls),1)
        self.assertEqual(self.finished_calls[0].args[0].results_root,target)


if __name__=='__main__':unittest.main()
