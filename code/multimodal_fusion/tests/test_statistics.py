"""Predeclared hypotheses and whole-episode paired uncertainty estimates."""
import copy
from pathlib import Path
import sys
import tempfile
import json
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.diagnostics.metrics import (
    feature_statistics, spearman, row_spearman, episode_paired_bootstrap,
    FEATURE_DIRECTIONS, ABSOLUTE_FEATURES,
)
from multimodal_fusion.diagnostics.run import config_read,DIRECTORY

CONFIG=config_read(DIRECTORY.parent/'configs/diagnostics.json')


class FeatureHypothesisTests(unittest.TestCase):
    def test_lower_spread_and_absolute_offset_are_predeclared(self):
        # A negative signed offset with a large magnitude must not get high credit.
        values=np.array([[[1.,-.1],[2.,-2.],[3.,.9]]])
        errors=np.array([[0.,2.,1.]])
        names=['std_range_bins','peak_offset_range_m']
        _,pairs,rho=feature_statistics(values,errors,CONFIG,names)
        np.testing.assert_array_equal(pairs[1],[3,0,0])
        self.assertEqual(FEATURE_DIRECTIONS['std_range_bins'],-1)
        self.assertIn('peak_offset_range_m',ABSOLUTE_FEATURES)
        self.assertAlmostEqual(rho[0,1],.5)

    def test_unknown_direction_is_not_fitted_on_validation(self):
        values=np.array([[[0.],[1.],[2.]]]);errors=np.array([[0.,1.,2.]])
        _,pairs,rho=feature_statistics(values,errors,CONFIG,['background_median_power'])
        np.testing.assert_array_equal(pairs,np.zeros((1,3),int))
        np.testing.assert_allclose(rho,[[1,1,1]])
        self.assertEqual(CONFIG['feature_directions']['background_median_power'],0)

    def test_spearman_ties_constants_and_invalid_pairs(self):
        self.assertAlmostEqual(spearman([1,1,3,4],[1,1,3,4]),1.)
        self.assertAlmostEqual(spearman([4,3,2,1],[1,2,3,4]),-1.)
        self.assertIsNone(spearman([1,1,1],[0,1,2]))
        self.assertIsNone(spearman([1,np.nan,3],[0,1,2]))
        self.assertAlmostEqual(spearman([1,99,3,4],[1,np.nan,3,4]),1.)
        rows=row_spearman(np.array([[1,1,3],[3,2,1],[np.nan]*3]),np.array([[0,0,2],[0,1,2],[0,1,2]]))
        np.testing.assert_allclose(rows[:2],[1,-1]);self.assertTrue(np.isnan(rows[2]))

    def test_nonfinite_features_do_not_contribute_statistics(self):
        values=np.array([[[np.nan],[3.],[np.inf],[1.]]])
        errors=np.array([[0.,2.,1.,0.]])
        groups,pairs,rho=feature_statistics(values,errors,CONFIG,['local_max_power'])
        self.assertEqual(groups[0,:,0].sum(),2)
        self.assertEqual(pairs.sum(),1)
        self.assertEqual(rho[0,0],0)

    def test_unverified_interpolation_is_not_default_ranking(self):
        self.assertNotIn('interpolated_power',CONFIG['ranking_features'])


class EpisodeBootstrapTests(unittest.TestCase):
    def test_paired_episode_units_preserve_correlated_members(self):
        # Each episode has 100 identical, fully correlated members. Resampling
        # 200 member rows independently would produce a falsely narrow interval.
        episodes={'episode_1':[0,20,300,100,100], 'episode_2':[100,20,0,100,100]}
        result=episode_paired_bootstrap(episodes,dict(bootstrap_replicates=1000,bootstrap_seed=17))
        top=result['top1_minus_uniform'];mae=result['mae_minus_visual_m']
        self.assertAlmostEqual(top['estimate'],.3)
        self.assertAlmostEqual(top['lower'],-.2);self.assertAlmostEqual(top['upper'],.8)
        self.assertAlmostEqual(mae['estimate'],.5)
        self.assertAlmostEqual(mae['lower'],-1.);self.assertAlmostEqual(mae['upper'],2.)
        self.assertEqual(result['episodes'],2);self.assertEqual(result['paired_members'],200)

    def test_member_weighted_ratio_and_deterministic_episode_order(self):
        episodes={'b':[1,.2,3,1,1], 'a':[0,2,10,20,10]}
        options=dict(bootstrap_replicates=100,bootstrap_seed=27)
        result=episode_paired_bootstrap(episodes,options)
        self.assertAlmostEqual(result['paired_score_mae_m'],13/11)
        self.assertAlmostEqual(result['paired_visual_mae_m'],21/11)
        self.assertAlmostEqual(result['mae_minus_visual_m']['estimate'],-8/11)
        self.assertEqual(result,episode_paired_bootstrap(dict(reversed(list(episodes.items()))),options))
        self.assertIsNone(episode_paired_bootstrap({}))

    def test_one_episode_is_explicitly_degenerate(self):
        result=episode_paired_bootstrap({'one':[1,.2,2,1,1]},dict(bootstrap_replicates=20))
        interval=result['top1_minus_uniform']
        self.assertEqual(interval['lower'],interval['upper'])
        self.assertIn('single-episode',result['limitations'])

    def test_config_rejects_fitted_or_invalid_direction(self):
        config=copy.deepcopy(CONFIG);config['feature_directions']['local_max_power']=2
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/'config.json';file.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'directions'):config_read(file)


if __name__=='__main__':unittest.main()
