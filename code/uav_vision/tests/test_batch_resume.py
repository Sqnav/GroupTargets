"""Batch-only detector resumption without losing optimizer/epoch progress."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import torch
from uav_vision.scripts import dinov3_training as training,visual_stages
from uav_vision.scripts.dinov3_detector import ARCHITECTURE,sha256


class BatchResumeTests(unittest.TestCase):
    def config(self,batch=4,gpus=None):
        return dict(batch_per_gpu=batch,gpus=gpus or ['A','B'],epochs=30,head_lr=.0002,backbone_lr=.00001,data_root='fixture')

    def test_only_batch_and_same_count_gpu_relocation_are_compatible(self):
        old=self.config();new=self.config(16,['C','D'])
        self.assertTrue(training.compatible_resume_config(old,new))
        self.assertFalse(training.compatible_resume_config(old,dict(new,head_lr=.01)))
        self.assertFalse(training.compatible_resume_config(old,dict(new,data_root='different')))
        self.assertFalse(training.compatible_resume_config(old,self.config(16,['C'])))

    def test_epoch_fraction_optimizer_steps_and_warmup_samples_are_preserved(self):
        saved=dict(epoch=5,steps=9600,config=self.config())
        resumed=training.resumed_progress(saved,400,32)
        self.assertEqual(resumed,dict(step=2400,optimizer_steps=9600,reference_global_batch=8))
        a=training.learning_rate_multiplier(9600,48000,500,8,8)
        b=training.learning_rate_multiplier(2400,12000,500,32,8)
        self.assertAlmostEqual(a,b)
        # Four small batches and one large batch consume equal warmup images.
        import math
        a=training.learning_rate_multiplier(3,48000,500,8,8)/(.5*(1+math.cos(math.pi*3/48000)))
        b=training.learning_rate_multiplier(0,12000,500,32,8)
        self.assertAlmostEqual(a,b)
        saved.update(steps=2800,optimizer_steps=10000,schedule_reference_global_batch=8,config=self.config(16),epoch=6)
        self.assertEqual(training.resumed_progress(saved,400,32)['optimizer_steps'],10000)

    def test_manifest_records_pinned_source_migration_and_rejects_other_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);file=folder/'run_manifest.json';(folder/'last.pt').write_bytes(b'checkpoint preserved')
            key=str(Path(training.__file__).relative_to(training.WORKSPACE))
            old=dict(config=self.config(),source_sha256={key:training.BATCH_RESUME_PREVIOUS_SHA,'vendor.py':'same'},split_manifest_sha256='data')
            candidate=dict(old,config=self.config(16),source_sha256={key:sha256(training.__file__),'vendor.py':'same'})
            training.write(file,old);training.publish_run_manifest(file,candidate)
            saved=training.read(file);self.assertEqual(len(saved['configuration_transitions']),1)
            self.assertEqual(saved['configuration_transitions'][0]['resumed_checkpoint_sha256'],sha256(folder/'last.pt'))
            before=file.read_bytes();training.publish_run_manifest(file,candidate);self.assertEqual(file.read_bytes(),before)
            with self.assertRaisesRegex(ValueError,'source changed'):
                training.publish_run_manifest(file,dict(candidate,source_sha256={key:sha256(training.__file__),'vendor.py':'changed'}))
            with self.assertRaisesRegex(ValueError,'binding changed'):
                training.publish_run_manifest(file,dict(candidate,split_manifest_sha256='other data'))
            training.write(file,dict(old,source_sha256={key:'unapproved','vendor.py':'same'}))
            with self.assertRaisesRegex(ValueError,'Unapproved'):training.publish_run_manifest(file,candidate)

    def test_batch16_to8_keeps_epoch_fraction_and_pinned_manifest(self):
        old=self.config(16);new=self.config(8)
        self.assertTrue(training.compatible_resume_config(old,new))
        state=dict(epoch=11,steps=4800,optimizer_steps=14400,schedule_reference_global_batch=8,config=old)
        resumed=training.resumed_progress(state,800,16)
        self.assertEqual(resumed['step'],9600);self.assertEqual(resumed['optimizer_steps'],14400)
        self.assertAlmostEqual(training.learning_rate_multiplier(4800,12000,500,32,8),
            training.learning_rate_multiplier(9600,24000,500,16,8))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'run_manifest.json';key=str(Path(training.__file__).relative_to(training.WORKSPACE))
            previous=dict(config=old,source_sha256={key:training.BATCH_RESUME_BATCH16_SHA},split_manifest_sha256='same data')
            candidate=dict(previous,config=new,source_sha256={key:sha256(training.__file__)})
            training.write(path,previous);training.publish_run_manifest(path,candidate)
            self.assertEqual(training.read(path)['configuration_transitions'][0]['batch_per_gpu'],8)

    def test_mid_training_best_checkpoint_does_not_skip_remaining_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);weights=folder/'best.pt';config=self.config()
            torch.save(dict(architecture=ARCHITECTURE,model=dict(weight=torch.zeros(1)),steps=8000,epoch=4,config=config),weights)
            training.write(folder/'training_status.json',dict(status='training',epoch=7))
            wanted=dict(config,output=str(folder),batch_per_gpu=16)
            status=visual_stages.detector_status(weights,training_config=wanted)
            self.assertEqual(status['status'],'pending');self.assertEqual(status['world_size'],2)
            training.write(folder/'training_status.json',dict(status='complete'))
            self.assertEqual(visual_stages.detector_status(weights,training_config=wanted)['status'],'complete')
