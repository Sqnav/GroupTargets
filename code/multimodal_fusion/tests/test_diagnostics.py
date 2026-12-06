"""Exact shared support, causal observer queries and GT-only D2 evaluation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.scripts.common import atomic_json,sha_file
from multimodal_fusion.scripts.query_radar import main as query_main
from multimodal_fusion.scripts.radar import RadarVolume
from multimodal_fusion.diagnostics import run
from multimodal_fusion.diagnostics.inputs import read_query
from multimodal_fusion.diagnostics.metrics import ranking,Accumulator,analyze_frame
from multimodal_fusion.diagnostics.windows import WindowGeometry
from multimodal_fusion.observer.query import navigation_state,cpi_support,support_features,ensure_observer_query
from multimodal_fusion.plotting import __main__ as workflow
from test_queries import CONFIG,COORD,visual_fixture,refresh_visual,radar_fixture,candidate

D2_CONFIG=run.config_read(run.DIRECTORY.parent/'configs/diagnostics.json')


class MathematicsTests(unittest.TestCase):
    def geometry(self):
        axes=[np.arange(8,dtype=float),np.arange(-2,2,dtype=float),np.arange(-2,2)/2,np.arange(-2,2)/2]
        u,v=np.meshgrid(axes[2],axes[3],indexing='ij');rd=np.ones((8,4),bool);rd[2,1]=False
        return WindowGeometry(axes,rd,u*u+v*v<=1)

    def test_exact_masked_intersection_matches_bruteforce(self):
        geometry=self.geometry();a=geometry.key([[1,2,3],[0,1,3],[0,1,2],[1,2,3]])
        b=geometry.key([[2,3,4],[1,2,3],[1,2,3],[0,1,2]])
        expected=len(np.intersect1d(geometry.cells(a),geometry.cells(b)))
        self.assertEqual(geometry.count(geometry.intersect(a,b)),expected)
        self.assertNotIn(np.ravel_multi_index((2,1,2,2),geometry.shape),geometry.cells(a))

    def test_effective_window_duplicates_and_member_equivariance(self):
        geometry=self.geometry()
        entry=lambda index:dict(valid=True,window_indices=index)
        a=entry([[1,2],[0,1,2,3],[1,2],[1,2]])
        b=entry([[2,3],[0,1,2,3],[1,2],[1,2]])
        first,_=geometry.analyze([[a,a],[b,b]],2)
        second,_=geometry.analyze([[b,b],[a,a]],2)
        np.testing.assert_array_equal(first['unique_effective_windows'],[1,1])
        self.assertEqual(first['candidate_iou'][0,0,0,1],1)
        np.testing.assert_allclose(first['member_union_iou'][::-1,::-1],second['member_union_iou'])

    def test_empty_windows_are_invalid_not_perfect_matches(self):
        matrices,_=self.geometry().analyze([[dict(valid=False),dict(valid=False)]],2)
        self.assertTrue(np.isnan(matrices['candidate_iou']).all())
        self.assertEqual(matrices['unique_effective_windows'][0],0)
        empty,_=self.geometry().analyze([],5);self.assertEqual(empty['candidate_iou'].shape,(0,5,0,5))

    def test_ranking_ties_have_fractional_credit(self):
        errors=np.array([0.,1.,2.,3.,4.]);result=ranking(errors,np.ones(5),D2_CONFIG)
        self.assertEqual(result['oracle_top1_credit'],.2);self.assertEqual(result['expected_abs_depth_error_m'],2.)
        self.assertEqual(result['regret_m'],2.)
        self.assertIsNone(ranking(errors,np.array([1,np.nan,np.nan,np.nan,np.nan]),D2_CONFIG))

    def test_navigation_is_causal_and_does_not_read_group_truth(self):
        class PoseOnly(dict):
            def __getitem__(self,key):
                if key!='camera':raise AssertionError('Observer consumed GT')
                return super().__getitem__(key)
        frame=lambda x:PoseOnly(camera=dict(camera_position_ned=[x,0,0],camera_orientation_wxyz=[1,0,0,0]))
        rows={0:frame(10),1:frame(12),2:frame(999)}
        nav=navigation_state(rows,1,2.,COORD)
        np.testing.assert_allclose(nav['velocity_base_local'],[1,0,0]);self.assertTrue(nav['velocity_valid'])
        first=navigation_state(rows,0,2.,COORD);self.assertFalse(first['velocity_valid']);self.assertTrue(np.isnan(first['velocity_base_local']).all())


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data=self.root/'data';self.visual=self.root/'vision';self.output=self.root/'queries'
        self.analysis=self.root/'analysis';self.observer=self.root/'observer';name='episode_000001'
        visual_fixture(self.visual,frames=2,members=2)
        raw=[];echo=[];detections=[]
        loc=self.visual/'localization/prediction_results/current/predictions'/name
        rows=list(map(json.loads,(loc/'frames.jsonl').read_text().splitlines()))
        for fid,row in enumerate(rows):
            origin=[10.+fid*.1,0.,0.];boxes=[];members=[]
            for i,o in enumerate(row['observations']):
                o.update(ray_origin=origin,position_3d=[origin[0]+o['depth_mean_m'],0,0])
                box=[10+20*i,10,20+20*i,20];boxes.append([box[0],box[1],10,10])
                members.append(dict(detection_uid=o['detection_uid'],bbox_xyxy=box))
            raw.append(dict(frame_idx=fid,camera=dict(camera_position_ned=origin,camera_orientation_wxyz=[1,0,0,0]),
                group=dict(ids=['truth_A','truth_B'],bboxes_xywh=boxes,positions_ned=[[110+fid*.1,0,0],[111+fid*.1,0,0]])))
            echo.append(dict(frame_idx=fid,physical_time_s=fid*.1,iq_sha256='a'*64,
                observer_reference=dict(object_id='observer_self',included_in_iq=True,included_in_group=False,
                    position_reference='reported camera optical center',position_ned_m=origin,position_array_m=origin,velocity_ned_m_s=[1,0,0],apparent_range_m=origin[0],apparent_doppler_hz=-2/(299792458/4.9e9))))
            detections.append(dict(frame_idx=fid,detections=members))
        folder=self.data/name;folder.mkdir(parents=True)
        (folder/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw))
        atomic_json(folder/'metadata.json',dict(frame_interval_s=.1))
        (folder/'echoes').mkdir();atomic_json(folder/'echoes/metadata.json',dict(schema_version='group_plus_observer_camera_optical_center_v1',observer_reference=dict(position_reference='reported camera optical center',included_in_group=False)))
        (folder/'echoes/frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in echo))
        metadata_sha=sha_file(folder/'echoes/metadata.json')
        coordinate=copy.deepcopy(COORD);coordinate['extrinsics_sha256']=metadata_sha
        atomic_json(loc/'coordinate_frame.json',coordinate)
        (loc/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));refresh_visual(self.visual,'localization')
        det=self.visual/'detection/prediction_results/current';(det/'predictions'/name).mkdir(parents=True)
        (det/'predictions'/name/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in detections))
        atomic_json(det/'manifest.json',dict(phase_complete_sha256='c'*64,GT_in_predictions=False));refresh_visual(self.visual,'detection')
        protocol=dict(episodes={name:dict(files={relative:sha_file(folder/relative) for relative in ('frames.jsonl','metadata.json','echoes/frames.jsonl','echoes/metadata.json')})})
        atomic_json(self.data/'protocol.json',protocol)
        self.splits=self.root/'splits.json';atomic_json(self.splits,dict(capture_protocol_sha256=sha_file(self.data/'protocol.json'),splits=dict(train=[name],validation=[])))
        self.radars={}
        for window in ('rectangular','hann'):
            directory=self.root/window;self.radars[window]=directory
            for fid in range(2):radar_fixture(directory/name/f'frame_{fid:05d}.h5',window,False,fid)
            atomic_json(directory/'summary.json',dict(schema='radar_joint_power_v2',status='complete',options=dict(window=window),
                sources={name:dict(metadata_sha256=metadata_sha,frames_sha256=sha_file(folder/'echoes/frames.jsonl'))}))
        query_args=['--visual-root',str(self.visual),'--radar-rectangular',str(self.radars['rectangular']),
            '--radar-hann',str(self.radars['hann']),'--output',str(self.output),'--workers','1']
        self.assertEqual(query_main(query_args),0)
        self.query=self.output/'rectangular'/name/'frame_00001.npz'
        self.args=['--output',str(self.output),'--diagnostics-output',str(self.analysis),'--observer-output',str(self.observer),
            '--diagnostics-data-root',str(self.data),'--diagnostics-splits',str(self.splits),'--visual-root',str(self.visual),
            '--radar-rectangular',str(self.radars['rectangular']),'--radar-hann',str(self.radars['hann']),
            '--diagnostics-workers','1','--no-plots']

    def tearDown(self):self.temp.cleanup()

    def test_full_d2_observer_cache_repair_and_gt_denominator(self):
        protected={p:sha_file(p) for p in [self.query,self.query.with_suffix('.json'),self.output/'summary.json',self.data/'episode_000001/frames.jsonl']}
        self.assertEqual(run.main(self.args),0)
        metric=json.loads((self.analysis/'metrics.json').read_text())['by_window_and_split']['rectangular']['train']
        self.assertEqual(metric['counts']['gt'],4);self.assertEqual(metric['coverage']['interval']['among_all_gt'],1.)
        self.assertEqual(metric['counts']['observer_cpi_valid_frames'],1);self.assertEqual(metric['counts']['observer_position_only_frames'],1)
        raw=json.loads((self.analysis/'rectangular/episode_000001/frames.jsonl').read_text().splitlines()[0])
        self.assertEqual(raw['members'][0]['gt_id'],'truth_A')
        observer_path=self.observer/'rectangular/episode_000001/frame_00001.npz';modified=observer_path.stat().st_mtime_ns
        self.assertEqual(run.main(self.args),0);self.assertEqual(observer_path.stat().st_mtime_ns,modified)
        self.assertEqual(run.main(self.args+['--check-only']),0)
        observer_path.unlink();self.assertEqual(run.main(self.args+['--check-only']),1)
        self.assertEqual(run.main(self.args),0)
        for path,expected in protected.items():self.assertEqual(sha_file(path),expected)

    def test_observer_features_match_existing_reader_for_single_window(self):
        record,arrays=read_query(self.query)
        nav=dict(position_base_local=np.array([100.,0,0]),velocity_base_local=np.zeros(3),velocity_valid=True)
        geometry=WindowGeometry([arrays[k] for k in ('range_axis','doppler_axis','u_axis','v_axis')],arrays['rd_valid'],arrays['ae_valid'])
        support=cpi_support(record,nav,geometry)
        with RadarVolume(record['radar_source']['file'],record['config']) as volume:
            observed,profile,peak=support_features(volume,support,geometry)
            expected,p,pk,_=volume.query(candidate([100.,0,0,0]))
        np.testing.assert_allclose(observed,expected,equal_nan=True,atol=1e-10)
        np.testing.assert_allclose(profile,p,equal_nan=True);np.testing.assert_allclose(peak,pk,equal_nan=True)

    def test_cpi_range_alias_and_unknown_velocity(self):
        record,arrays=read_query(self.query);geometry=WindowGeometry([arrays[k] for k in ('range_axis','doppler_axis','u_axis','v_axis')],arrays['rd_valid'],arrays['ae_valid'])
        period=128*(arrays['range_axis'][1]-arrays['range_axis'][0])
        nav=dict(position_base_local=np.array([period-.1,0,0]),velocity_base_local=np.array([10.,0,0]),velocity_valid=True)
        support=cpi_support(record,nav,geometry)
        self.assertTrue(support['range_aliased']);self.assertTrue(support['cpi_valid'])
        self.assertIn(0,np.unravel_index(support['core_ids'],geometry.shape)[0])
        nav['velocity_valid']=False;nav['velocity_base_local']=np.full(3,np.nan)
        support=cpi_support(record,nav,geometry);self.assertFalse(support['cpi_valid']);self.assertTrue(np.isnan(support['queries'][:,1]).all())
        self.assertEqual(len(support['core_keys']),1)

    def test_projected_depth_and_all_gt_coverage(self):
        record,arrays=read_query(self.query);frames={0:dict(camera=dict(camera_position_ned=[10,0,0],camera_orientation_wxyz=[1,0,0,0])),1:dict(camera=dict(camera_position_ned=[10.1,0,0],camera_orientation_wxyz=[1,0,0,0]))}
        nav=navigation_state(frames,1,.1,record['coordinate_transform'])
        obs,obs_arrays,_=ensure_observer_query(record,arrays,nav,self.observer/'manual')
        gt=np.array([[110.1,1.,0],[np.nan]*3]);counts=dict(gt_count=2,matched=1,unmatched_detections=1,missed_gt=1)
        frame,_=analyze_frame(record,arrays,gt,['GT-only',None],counts,None,D2_CONFIG,(obs,obs_arrays))
        self.assertAlmostEqual(frame['members'][0]['rho_gt_m'],100.)
        self.assertAlmostEqual(frame['members'][0]['transverse_ray_error_m'],1.)
        acc=Accumulator();acc.add(json.loads(json.dumps(__import__('multimodal_fusion.scripts.common',fromlist=['clean']).clean(frame))))
        result=acc.result();self.assertEqual(result['coverage']['interval']['among_all_gt'],.5)
        self.assertEqual(result['coverage']['interval']['among_matched_valid'],1.)

    def test_diagnostics_only_keeps_query_and_plot_stages_idle(self):
        with patch('multimodal_fusion.protocol.run.main',return_value=0),patch('multimodal_fusion.scripts.query_radar.main') as query,patch.object(run,'main',return_value=0) as diagnose,patch('multimodal_fusion.plotting.render.main') as plot:
            self.assertEqual(workflow.main(['--diagnostics-only']),0)
            query.assert_not_called();plot.assert_not_called();diagnose.assert_called_once()


if __name__=='__main__':unittest.main()
