"""Calibration provenance, physical controls and workflow ordering contracts."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.protocol.calibration import fit_scale,compatible_oof,validate_sigma_binding
from multimodal_fusion.protocol.run import transform_acceptance
from multimodal_fusion.protocol.coherence import matched_pulse_coherence
from multimodal_fusion.plotting.__main__ import main as workflow

RF=dict(iq_shape=[40,128,16,16],carrier_hz=4.9e9,bandwidth_hz=32e6,pulse_interval_s=.0025)


class InputProtocolTests(unittest.TestCase):
    def test_calibration_train_only_and_no_narrowing(self):
        result=fit_scale([3.,-3.],[1.,1.],['a','b'],['a','b'],['v'])
        self.assertGreaterEqual(result['scale'],3/1.96)
        self.assertFalse(result['validation_used_for_fit'])
        self.assertEqual(fit_scale([.1,.2],[1,1],['a','b'],['a','b'],[])['scale'],1.)
        with self.assertRaisesRegex(ValueError,'TRAIN'):fit_scale([3,3],[1,1],['a','v'],['a','b'],['v'])
        with self.assertRaises(ValueError):fit_scale([1,2],[1,0],['a','b'],['a','b'],[])

    def test_stale_oof_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);current=dict(checkpoint_sha='new',detector_sha='d')
            (root/'manifest.json').write_text(json.dumps(dict(checkpoint_sha='old',detector_sha='d')))
            with self.assertRaisesRegex(ValueError,'depth checkpoint'):compatible_oof(root,current,dict(splits=dict(train=['a','b'],validation=['v'])))
            (root/'manifest.json').write_text(json.dumps(dict(checkpoint_sha='new',detector_sha='old')))
            with self.assertRaisesRegex(ValueError,'detector'):compatible_oof(root,current,dict(splits=dict(train=['a','b'],validation=['v'])))

    def test_new_sigma_protocol_cannot_bind_old_d1(self):
        raw=dict(acceptance=dict(sigma=dict(status='uncalibrated')))
        validate_sigma_binding(dict(config={}),raw)
        calibrated=dict(acceptance=dict(sigma=dict(status='calibrated',scale=2.,content_sha256='new')))
        with self.assertRaisesRegex(ValueError,'older sigma'):validate_sigma_binding(dict(config={}),calibrated)
        query=dict(config=dict(sigma_calibration=dict(scale=2.,certificate_content_sha256='new')))
        validate_sigma_binding(query,calibrated)
        with self.assertRaisesRegex(ValueError,'differs'):validate_sigma_binding(query,raw)

    def test_synthetic_control_does_not_certify_mixed_iq(self):
        result=transform_acceptance(RF)
        self.assertTrue(result['transform_convention_passed'])
        self.assertFalse(result['physical_velocity_axis_verified'])

    def test_mixed_iq_motion_phase_audit(self):
        q,k,ny,nz=RF['iq_shape'];wave=299792458./RF['carrier_hz']
        velocity=np.array([.306,0,0]);position=np.array([100.,0,0]);ranges=100+np.arange(q)*RF['pulse_interval_s']*velocity[0]
        f=(np.arange(k)-k//2)*RF['bandwidth_hz']/k
        reference=np.exp(-4j*np.pi*(RF['carrier_hz']+f[None,:])*ranges[:,None]/299792458.)
        iq=np.broadcast_to(reference[:,:,None,None],(q,k,ny,nz)).astype(np.complex64)
        result=matched_pulse_coherence(iq,position,velocity,RF)
        self.assertGreater(result['expected_motion_phase_coherence'],.999)
        self.assertLess(result['circular_doppler_error_hz'],1.)
        randomized=iq*np.exp(1j*np.random.default_rng(0).uniform(-np.pi,np.pi,q))[:,None,None,None]
        self.assertLess(matched_pulse_coherence(randomized,position,velocity,RF)['expected_motion_phase_coherence'],.5)

    def test_diagnostic_mode_skips_d1_and_shared_training(self):
        calls=[]
        with patch('multimodal_fusion.protocol.run.main',side_effect=lambda a:calls.append('protocol') or 0), \
             patch('multimodal_fusion.scripts.query_radar.main',side_effect=lambda a:calls.append('D1') or 0), \
             patch('multimodal_fusion.diagnostics.run.main',side_effect=lambda a:calls.append('D2') or 0):
            self.assertEqual(workflow(['--diagnostics-only']),0)
        self.assertEqual(calls,['protocol','D2'])


if __name__=='__main__':unittest.main()
