"""Workflow ordering and resource checks are isolated from real datasets/GPUs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion import workflow


class TrainingWorkflowTests(unittest.TestCase):
    def setUp(self):
        patcher=patch.object(workflow,'has_frozen_localization',return_value=False)
        patcher.start();self.addCleanup(patcher.stop)

    def test_launch_check_never_requests_gpu_resources(self):
        with patch.object(workflow.subprocess,'call',return_value=0) as call:
            self.assertEqual(workflow.launch('example.module',['--device','cuda'],'cuda',['--gpu-count','2'],check=True),0)
        command=call.call_args.args[0]
        self.assertIn('--check-only',command)
        self.assertFalse(any('runtime_resources' in value for value in command))
        self.assertNotIn('--gpu-count',command)

    def test_completed_default_workflow_never_allocates_gpu(self):
        events=[]
        def launch(module,args,device,resource_args,check=False):
            events.append((module,check));return 0
        with patch.object(workflow,'launch',side_effect=launch),patch.object(workflow.subprocess,'call',return_value=0) as evidence:
            self.assertEqual(workflow.main([]),0)
        self.assertEqual(events,[('multimodal_fusion.protocol.prepare_sigma',True),('multimodal_fusion.localization.run',True),
                                 ('multimodal_fusion.world_model.run',True),
                                 ('multimodal_fusion.world_model.learning.oof',True),
                                 ('multimodal_fusion.world_model.learning.run',True)])
        self.assertEqual(evidence.call_count,1)
        self.assertIn('multimodal_fusion.plotting',evidence.call_args.args[0])

    def test_missing_stages_train_in_dependency_order(self):
        events=[]
        def launch(module,args,device,resource_args,check=False):
            stage=('sigma' if module.endswith('prepare_sigma') else 'OOF' if module.endswith('.oof')
                   else 'G2' if '.learning.' in module else 'G1' if 'world_model' in module else 'F')
            events.append((stage,check))
            return 1 if check else 0
        def evidence(command):events.append(('E',False));return 0
        with patch.object(workflow,'launch',side_effect=launch),patch.object(workflow.subprocess,'call',side_effect=evidence):
            self.assertEqual(workflow.main(['--device','cpu','--epochs','2']),0)
        self.assertEqual(events,[('sigma',True),('sigma',False),('E',False),('F',True),('F',False),
                                 ('G1',True),('G1',False),('OOF',True),('OOF',False),('G2',True),('G2',False)])

    def test_read_only_missing_calibration_stops_without_evidence_or_training(self):
        with patch.object(workflow,'launch',return_value=1) as launch,patch.object(workflow.subprocess,'call') as evidence:
            self.assertEqual(workflow.main(['--check-only']),1)
        self.assertEqual(launch.call_count,1);self.assertTrue(launch.call_args.kwargs['check'])
        evidence.assert_not_called()

    def test_train_only_never_launches_sigma_or_evidence(self):
        with patch.object(workflow,'launch',return_value=0) as launch,patch.object(workflow.subprocess,'call') as evidence:
            self.assertEqual(workflow.main(['--train-only']),0)
        self.assertEqual(launch.call_count,1)
        self.assertEqual(launch.call_args.args[0],'multimodal_fusion.localization.run');evidence.assert_not_called()

    def test_legacy_queries_only_uses_cpu_evidence_interpreter(self):
        with patch.object(workflow,'launch') as launch,patch.object(workflow.subprocess,'call',return_value=0) as evidence:
            self.assertEqual(workflow.main(['--queries-only','--episode','1','--frame','0']),0)
        launch.assert_not_called();self.assertIn('--episode',evidence.call_args.args[0])
        self.assertIn('--frame',evidence.call_args.args[0])

    def test_partial_training_selection_rejected_before_any_work(self):
        with patch.object(workflow,'launch') as launch,patch.object(workflow.subprocess,'call') as call:
            with self.assertRaisesRegex(ValueError,'Partial evidence'):workflow.main(['--episode','1'])
        launch.assert_not_called();call.assert_not_called()


if __name__=='__main__':unittest.main()
