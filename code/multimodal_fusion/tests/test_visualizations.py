"""Plot-stage isolation, physical slicing, cache repair and real image export."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.plotting import __main__ as workflow
from multimodal_fusion.plotting import render
from multimodal_fusion.scripts.common import atomic_json,sha_file
from multimodal_fusion.scripts.query_radar import main as query_main
from test_queries import visual_fixture,radar_fixture,META


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.diagnostics=patch('multimodal_fusion.diagnostics.run.main',return_value=0).start()
        self.protocol=patch('multimodal_fusion.protocol.run.main',return_value=0).start()
        self.shared=patch('multimodal_fusion.shared_evidence.run.main',return_value=0).start()
        self.addCleanup(patch.stopall)

    def test_visualize_only_does_not_recompute_queries(self):
        with patch('multimodal_fusion.scripts.query_radar.main') as query,patch.object(render,'main',return_value=0) as plot:
            self.assertEqual(workflow.main(['--visualize-only','--episode','1','--plot-workers','2']),0)
            query.assert_not_called();plot.assert_called_once_with(['--episode','1','--plot-workers','2'])

    def test_no_visualizations_and_query_failure_stop_stage(self):
        with patch('multimodal_fusion.scripts.query_radar.main',return_value=0) as query,patch.object(render,'main') as plot:
            self.assertEqual(workflow.main(['--no-visualizations','--count','1']),0)
            query.assert_called_once_with(['--count','1']);plot.assert_not_called()
        with patch('multimodal_fusion.scripts.query_radar.main',return_value=2),patch.object(render,'main') as plot:
            self.assertEqual(workflow.main([]),2);plot.assert_not_called()

    def test_help_includes_plot_flags(self):
        with patch('multimodal_fusion.scripts.query_radar.main',side_effect=SystemExit(0)),patch('sys.stdout',new_callable=io.StringIO) as output:
            self.assertEqual(workflow.main(['--help']),0)
            self.assertIn('--visualize-only',output.getvalue())
            self.assertIn('--plot-episodes',output.getvalue())

    def test_sampling_options_do_not_filter_numerical_queries(self):
        with patch('multimodal_fusion.scripts.query_radar.main',return_value=0) as query,patch.object(render,'main',return_value=0) as plot:
            self.assertEqual(workflow.main(['--plot-episodes','2','--plot-frames','1']),0)
            query.assert_called_once_with([])
            plot.assert_called_once_with(['--plot-workers','4','--plot-episodes','2','--plot-frames','1'])

    def test_full_visualization_requires_explicit_flag(self):
        with patch('multimodal_fusion.scripts.query_radar.main',return_value=0) as query,patch.object(render,'main',return_value=0) as plot:
            self.assertEqual(workflow.main(['--all-visualizations']),0)
            query.assert_called_once_with([])
            plot.assert_called_once_with(['--plot-workers','4','--all-visualizations'])


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        artifacts=[f'{window}/episode_{episode:06d}/frame_{fid:05d}.npz'
            for window in ('rectangular','hann') for episode in range(1,1001) for fid in range(15)]
        atomic_json(self.root/'summary.json',dict(artifacts=artifacts))
        for episode in (1,250,500,750,1000):
            for fid in (0,7,14):self.frame(episode,fid)

    def tearDown(self):self.temp.cleanup()

    def frame(self,episode,fid):
        for window in ('rectangular','hann'):
            folder=self.root/window/f'episode_{episode:06d}';folder.mkdir(parents=True,exist_ok=True)
            for suffix in ('npz','json'):(folder/f'frame_{fid:05d}.{suffix}').touch()

    def plan(self,*arguments):
        return render.visualization_plan(render.parser().parse_args(['--output',str(self.root),*arguments]))

    def test_default_budget_is_30_not_30000_images(self):
        jobs,scope=self.plan()
        self.assertEqual(len(jobs),30)
        self.assertEqual(scope['episodes'],['episode_000001','episode_000250','episode_000500','episode_000750','episode_001000'])
        self.assertEqual(scope['selected_frames']['rectangular']['episode_000001'],[0,7,14])
        self.assertFalse(scope['all_visualizations'])

    def test_custom_sample_sizes_and_short_sequences(self):
        jobs,scope=self.plan('--plot-episodes','2','--plot-frames','2')
        self.assertEqual(len(jobs),8)
        self.assertEqual(scope['episodes'],['episode_000001','episode_001000'])
        self.assertEqual(render.evenly_spaced([0,1],3),[0,1])
        self.assertEqual(render.evenly_spaced(range(15),1),[7])
        self.assertEqual(render.evenly_spaced([2,7,9,20],3),[2,7,20])

    def test_explicit_episode_and_frame_override_sample_limits(self):
        jobs,scope=self.plan('--episode','1','--episode','1000','--frame','14','--plot-episodes','1','--plot-frames','1')
        self.assertEqual(len(jobs),4)
        self.assertEqual(scope['episode_selection'],'explicit');self.assertEqual(scope['frame_selection'],'explicit')

    def test_full_scope_is_opt_in(self):
        for fid in range(15):self.frame(1,fid)
        jobs,scope=self.plan('--episode','1','--all-visualizations')
        self.assertEqual(len(jobs),30)
        self.assertEqual(scope['frame_selection'],'all')
        self.assertTrue(scope['all_visualizations'])

    def test_scheduling_keeps_existing_drawing_identity(self):
        self.assertEqual(render.drawing_implementation_sha(),render.LEGACY_IMPLEMENTATION_SHA)
        with patch.object(render,'DEFAULT_SAMPLE_EPISODES',99):
            self.assertEqual(render.drawing_implementation_sha(),render.LEGACY_IMPLEMENTATION_SHA)


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        visual=self.root/'visual';visual_fixture(visual,frames=1,members=2)
        self.radar=self.root/'radar';self.hdf5=self.radar/'episode_000001/frame_00000.h5'
        radar_fixture(self.hdf5,verified=False)
        atomic_json(self.radar/'summary.json',dict(schema='radar_joint_power_v2',status='complete',
            options=dict(window='rectangular'),sources={'episode_000001':dict(metadata_sha256=META)}))
        self.output=self.root/'queries'
        query_args=['--visual-root',str(visual),'--radar-rectangular',str(self.radar),'--window','rectangular',
            '--output',str(self.output),'--workers','1']
        self.assertEqual(query_main(query_args),0)
        self.query=self.output/'rectangular/episode_000001/frame_00000.npz'
        self.image=self.output/'visualizations/rectangular/episode_000001/frame_00000.png'
        self.args=['--output',str(self.output),'--window','rectangular','--plot-workers','1']

    def tearDown(self):self.temp.cleanup()

    def test_display_normalization_does_not_mutate_power(self):
        power=np.array([100.,10.,0.,np.nan]);before=power.copy()
        result=render.relative_db(power)
        np.testing.assert_allclose(result[:2],[0.,-10.]);self.assertTrue(np.isnan(result[2:]).all())
        np.testing.assert_array_equal(power,before)

    def test_conditioned_ae_uses_actual_doppler_window(self):
        record,arrays=render.load_query(self.query);nominal=copy.deepcopy(record['members'][0]['candidates'][2])
        nominal['window_indices'][1]=[20]
        with h5py.File(self.hdf5,'r+') as h:
            for r in nominal['window_indices'][0]:h['joint_power'][r,30,8,8]=1e6
        with h5py.File(self.hdf5,'r') as h:
            slices=render.conditioned_slices(h,arrays,0,nominal)
        self.assertEqual(slices['ae'][8,8],len(nominal['window_indices'][0]))
        self.assertTrue(np.isnan(slices['ae'][0,0]))
        self.assertEqual(slices['doppler_indices'].tolist(),[20])

    def test_missing_plots_check_only_does_not_write(self):
        self.assertEqual(render.main(self.args+['--check-only']),1)
        self.assertFalse((self.output/'visualizations').exists())

    def test_render_cache_repair_preserves_numerical_outputs(self):
        protected={p:sha_file(p) for p in (self.query,self.query.with_suffix('.json'),self.output/'summary.json',self.hdf5)}
        self.assertEqual(render.main(self.args),0)
        with Image.open(self.image) as img:
            self.assertGreaterEqual(img.width,2000);self.assertGreater(img.height,700);img.verify()
        receipt=json.loads(self.image.with_suffix('.json').read_text())
        self.assertEqual([m['track_id'] for m in receipt['members']],[1,2]);self.assertFalse(receipt['GT_used'])
        self.assertFalse(receipt['data_normalized']);self.assertTrue(receipt['display_normalized'])
        self.assertFalse(receipt['members'][0]['velocity_valid'])
        modified=self.image.stat().st_mtime_ns
        self.assertEqual(render.main(self.args),0);self.assertEqual(self.image.stat().st_mtime_ns,modified)
        self.image.write_bytes(b'corrupt image')
        self.assertEqual(render.main(self.args+['--check-only']),1);self.assertEqual(self.image.read_bytes(),b'corrupt image')
        self.assertEqual(render.main(self.args),0)
        self.assertEqual(render.main(self.args+['--check-only']),0)
        for path,expected in protected.items():self.assertEqual(sha_file(path),expected)

    def test_source_change_rejected(self):
        with h5py.File(self.hdf5,'r+') as h:h['joint_power'][0,0,8,8]=999
        with self.assertRaisesRegex(ValueError,'Radar source changed'):render.main(self.args)
        self.assertFalse(self.image.exists())

    def test_missing_registered_query_is_not_silently_skipped(self):
        path=self.output/'summary.json';summary=json.loads(path.read_text())
        summary['artifacts'].append('rectangular/episode_000001/frame_00001.npz');atomic_json(path,summary)
        with self.assertRaisesRegex(ValueError,'Query frame/receipt is missing'):render.main(self.args)
        self.assertFalse(self.image.exists())

    def test_empty_and_invalid_nominal_frames_render(self):
        record,arrays=render.load_query(self.query)
        record=copy.deepcopy(record);arrays={key:value.copy() for key,value in arrays.items()}
        for member in record['members']:
            member['depth_mean_m']=None;member['depth_std_m']=None
            for candidate in member['candidates']:
                candidate.update(valid=False,reasons=['visual_localization_invalid'])
        arrays['candidate_valid'][:]=False;arrays['candidate_depth_m'][:]=np.nan
        arrays['query_r_fD_u_v'][:]=np.nan;arrays['doppler_profile_valid'][:]=False
        with h5py.File(self.hdf5,'r') as h:
            descriptions=render.draw_frame(self.root/'invalid.png',record,arrays,h)
            self.assertFalse(descriptions[0]['nominal_candidate_valid'])
            record['members']=[];arrays['track_ids']=np.empty(0,dtype=int)
            self.assertEqual(render.draw_frame(self.root/'empty.png',record,arrays,h),[])
        for name in ('empty.png','invalid.png'):
            with Image.open(self.root/name) as image:image.verify()


if __name__=='__main__':unittest.main()
