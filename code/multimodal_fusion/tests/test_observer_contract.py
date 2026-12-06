"""Reference provenance and pulse-aggregated, verified-Doppler interpolation."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.observer.query import (
    OPTICAL_SCHEMA,OPTICAL_REFERENCE,validate_optical_center_reference,cpi_interpolation,
)
from multimodal_fusion.scripts.radar import RadarVolume
from test_queries import CONFIG,radar_fixture,candidate


class ReferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.metadata=dict(schema_version=OPTICAL_SCHEMA,
            observer_reference=dict(position_reference=OPTICAL_REFERENCE,included_in_group=False))
        self.capture=[dict(frame_idx=0,camera=dict(camera_position_ned=[10.,2.,3.]))]
        self.echo=[dict(frame_idx=0,observer_reference=dict(position_reference=OPTICAL_REFERENCE+'; body navigation retained separately',
            included_in_iq=True,included_in_group=False,position_ned_m=[10.,2.,3.],body_position_ned_m=[9.54,2.,3.]))]

    def test_optical_point_validated_body_kept_separate(self):
        result=validate_optical_center_reference(self.metadata,self.capture,self.echo)
        self.assertEqual(result['validated_frames'],1)
        self.assertEqual(result['maximum_position_error_m'],0.)
        self.assertEqual(result['reference_body_positions_ned_m'],{'0':[9.54,2.,3.]})
        self.assertFalse(result['body_reference_used_for_query'])
        self.assertEqual(self.echo[0]['observer_reference']['position_ned_m'],[10.,2.,3.])

    def test_body_reference_schema_and_reference_name_rejected(self):
        wrong=copy.deepcopy(self.metadata);wrong['schema_version']='group_plus_observer_direct_channel_v2'
        with self.assertRaisesRegex(ValueError,'RF reference'):validate_optical_center_reference(wrong,self.capture,self.echo)
        wrong=copy.deepcopy(self.echo);wrong[0]['observer_reference']['position_reference']='body center'
        with self.assertRaisesRegex(ValueError,'optical center'):validate_optical_center_reference(self.metadata,self.capture,wrong)

    def test_optical_label_cannot_hide_body_coordinates(self):
        wrong=copy.deepcopy(self.echo);wrong[0]['observer_reference']['position_ned_m']=[9.54,2.,3.]
        with self.assertRaisesRegex(ValueError,'differs'):validate_optical_center_reference(self.metadata,self.capture,wrong)
        wrong[0]['observer_reference']['position_ned_m']=[10.,2.,np.nan]
        with self.assertRaisesRegex(ValueError,'finite'):validate_optical_center_reference(self.metadata,self.capture,wrong)

    def test_missing_and_duplicate_frames_rejected(self):
        with self.assertRaisesRegex(ValueError,'indices differ'):validate_optical_center_reference(self.metadata,self.capture,[])
        with self.assertRaisesRegex(ValueError,'Duplicate'):validate_optical_center_reference(self.metadata,self.capture+self.capture,self.echo)


class InterpolationContractTests(unittest.TestCase):
    def test_every_valid_pulse_is_queried_not_just_first(self):
        queries=np.array([[10,0,0,0],[11,0,0,0],[12,0,0,0],[13,np.nan,0,0]],float)
        volume=Mock(velocity_axis_verified=True)
        volume.interpolate.side_effect=[(1.,1.),(5.,1.),(None,.6)]
        result=cpi_interpolation(volume,dict(queries=queries))
        self.assertEqual(volume.interpolate.call_count,3)
        np.testing.assert_allclose(volume.interpolate.call_args_list[1].args[0],queries[1])
        self.assertEqual(result['mean_power'],3.)
        self.assertEqual(result['max_power'],5.)
        self.assertEqual(result['valid_pulse_fraction'],.5)
        self.assertAlmostEqual(result['mean_valid_weight'],2.6/3)
        np.testing.assert_array_equal(result['pulse_valid'],[True,True,False,False])

    def test_unverified_doppler_never_uses_finite_velocity_hypothesis(self):
        volume=Mock(velocity_axis_verified=False)
        result=cpi_interpolation(volume,dict(queries=np.array([[10,20,0,0],[11,20,0,0]])))
        volume.interpolate.assert_not_called()
        self.assertIsNone(result['mean_power']);self.assertIsNone(result['max_power'])
        self.assertEqual(result['valid_pulse_fraction'],0.)
        self.assertEqual(result['status'],'disabled_physical_velocity_axis_unverified')

    def test_member_interpolation_is_invalid_until_velocity_axis_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'frame_00000.h5';radar_fixture(path,verified=False)
            # Even an explicitly enabled experimental narrow prior does not
            # promote an unverified interpolated score into physical evidence.
            config=dict(CONFIG,allow_unverified_doppler_prior=True)
            with RadarVolume(path,config) as volume:
                features,_,_,metadata=volume.query(candidate([100.,10.,0.,0.]))
                self.assertTrue(np.isnan(features[20:22]).all())
                self.assertEqual(metadata['interpolation_status'],'disabled_physical_velocity_axis_unverified')
            radar_fixture(path,verified=True)
            with RadarVolume(path,CONFIG) as volume:
                features,_,_,metadata=volume.query(candidate([100.,10.,0.,0.]))
                np.testing.assert_allclose(features[20:22],[1.,1.])
                self.assertEqual(metadata['interpolation_status'],'verified_velocity_conditioned')


if __name__=='__main__':unittest.main()
