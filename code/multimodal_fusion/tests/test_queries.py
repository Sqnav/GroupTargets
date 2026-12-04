"""Physical geometry, masks, provenance, GT isolation and resumable exports."""
import copy
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.scripts.common import atomic_json, digest, sha_file
from multimodal_fusion.scripts.geometry import C, candidates, verify_same_base
from multimodal_fusion.scripts.radar import FEATURES, RadarVolume
from multimodal_fusion.scripts.query_radar import MODULE, load_config, main, source_receipt
from multimodal_fusion.scripts.v2g import profile, read_episode


CONFIG = load_config(MODULE/'configs/queries.json')
NAMES = [f[0] for f in FEATURES]
META = 'e'*64
COORD = dict(coordinate_frame='base_local', origin_ned=[0.,0.,0.], basis_columns_in_ned=np.eye(3).tolist(), extrinsics_sha256=META)


def radar_fixture(path, window='rectangular', verified=True, frame=0, fill=1.):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.attrs.update(schema='radar_joint_power_v2', frame_idx=frame, window=window, fingerprint='f'*64,
            source_iq_sha256='a'*64, carrier_hz=4.9e9, bandwidth_hz=32e6, pulse_interval_s=.0025,
            physical_velocity_axis_verified=verified, station_position_ned_m=np.zeros(3), array_basis_in_ned=np.eye(3))
        f.create_dataset('joint_power', shape=(128,40,16,16), dtype='f4', chunks=(8,10,16,16), fillvalue=fill).attrs['axes']='range,doppler,u,v'
        for name, axis in [('range_axis', np.arange(128)*C/(2*32e6)), ('doppler_axis', np.arange(-20,20)*10.),
            ('u_axis', np.arange(-8,8)/8), ('v_axis', np.arange(-8,8)/8)]:
            f[name]=axis
        u,v=np.meshgrid(f['u_axis'][:],f['v_axis'][:],indexing='ij')
        f['ae_valid']=u*u+v*v<=1+1e-12;f['rd_valid']=np.ones((128,40),bool)
        f['spacing_y_m']=C/4.9e9/2;f['spacing_z_m']=C/4.9e9/2
        for name, n in [('pulse',40),('centered_subcarrier',128),('array_y',16),('array_z',16)]:
            f.create_dataset('windows/'+name, data=np.ones(n))
    refresh_radar(path,window,frame)


def refresh_radar(path,window='rectangular',frame=0):
    atomic_json(path.with_suffix('.json'),dict(schema='radar_joint_power_v2',window=window,frame_idx=frame,
        fingerprint='f'*64,source_iq_sha256='a'*64,h5_sha256=sha_file(path)))


def candidate(q, available=True):
    return dict(query=np.array(q,float), geometry_valid=True, reasons=[], velocity_prior_available=available)


def visual_fixture(root, frames=2, members=2):
    episode='episode_000001'
    locfolder=root/'localization/prediction_results/current/predictions'/episode
    locfolder.mkdir(parents=True)
    atomic_json(locfolder/'coordinate_frame.json',COORD)
    rows={m:[] for m in ('localization','association','group_state')}
    for frame in range(frames):
        observations=[];associations=[]
        for i in range(members):
            observations.append(dict(detection_uid=f'frame{frame}:d{i}',track_id=i+1,track_uid=f'{episode}/UAV{i+1:03d}',
                ray_origin=[0.,0.,0.],ray_direction=[1.,0.,0.],depth_mean_m=100.+i,depth_std_m=1.,
                position_3d=[100.+i,0.,0.],coordinate_frame='base_local',localization_valid=True,checkpoint_sha='b'*64))
            associations.append(dict(detection_uid=f'frame{frame}:d{i}',track_id=i+1,track_uid=f'{episode}/UAV{i+1:03d}',
                velocity=[.1,0.,0.],velocity_valid=frame>0,association_confidence=.9,
                velocity_interval_s=.1 if frame else None,previous_observation_time_s=(frame-1)*.1 if frame else None))
        common=dict(episode_id=episode,frame_idx=frame,physical_time_s=frame*.1)
        rows['localization'].append(dict(**common,coordinate_frame_ref=str(locfolder/'coordinate_frame.json'),observations=observations))
        rows['association'].append(dict(**common,coordinate_frame='base_local',members=associations[::-1]))
        folder=root/'group_state/prediction_results/current/predictions'/episode
        folder.mkdir(parents=True,exist_ok=True)
        graph=f'frame_{frame:05d}.npz'
        edge=np.ones((members,members),bool);np.fill_diagonal(edge,False)
        np.savez(folder/graph,track_ids=np.arange(1,members+1),edge_valid=edge,member_relation_context=np.arange(members*14).reshape(members,14))
        rows['group_state'].append(dict(**common,coordinate_frame='base_local',member_detection_uids=[o['detection_uid'] for o in observations],
            member_track_ids=list(range(1,members+1)),relations=dict(file=graph,feature_names=[f'edge{j}' for j in range(14)]),
            group=dict(leave_one_out=[dict(excluded_track_id=i+1,peer_count=max(0,members-1),valid=members>1,center=[100.,0.,0.]) for i in range(members)])))
    for module, lines in rows.items():
        directory=root/module/'prediction_results/current';folder=directory/'predictions'/episode;folder.mkdir(parents=True,exist_ok=True)
        (folder/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in lines))
        atomic_json(directory/'manifest.json',dict(phase_complete_sha256='c'*64,phase_output=str(root/'does_not_exist'),GT_in_predictions=False))
        refresh_visual(root,module)


def refresh_visual(root,module):
    directory=root/module/'prediction_results/current';folder=directory/'predictions/episode_000001'
    atomic_json(folder/'.episode_complete.json',dict(files={p.name:sha_file(p) for p in folder.iterdir() if p.is_file() and not p.name.startswith('.')}))
    atomic_json(directory/'complete.json',dict(status='complete',artifacts_sha256={str(p.relative_to(directory)):sha_file(p) for p in directory.rglob('*') if p.is_file() and p.name!='complete.json'}))


class GeometryTests(unittest.TestCase):
    def test_ray_depth_not_radar_range(self):
        c=candidates([100,10,0],[1,0,0],20,2,[1,0,0],True,[-2,0,2],4.9e9)
        self.assertEqual([p['depth_m'] for p in c],[16,20,24])
        self.assertAlmostEqual(c[1]['query'][0],np.hypot(120,10))
        np.testing.assert_allclose(c[1]['position'],[120,10,0])
        self.assertLess(c[1]['query'][1],0)
        self.assertNotEqual(c[0]['query'][1],c[2]['query'][1])

    def test_missing_velocity_is_nan(self):
        c=candidates([0,0,0],[1,0,0],20,1,None,False,[0],4.9e9)[0]
        self.assertTrue(c['geometry_valid']);self.assertTrue(np.isnan(c['query'][1]));self.assertFalse(c['velocity_prior_available'])

    def test_invalid_depth_and_back_hemisphere(self):
        c=candidates([0,0,0],[1,0,0],1,1,[0,0,0],False,[-2],4.9e9)[0]
        self.assertFalse(c['geometry_valid']);self.assertIn('nonpositive_depth',c['reasons'])
        self.assertIn('outside_forward_hemisphere',c['reasons'])
        self.assertFalse(candidates([0,0,0],[1,0,0],None,None,[0,0,0],False,[0],4.9e9)[0]['geometry_valid'])

    def test_unit_ray_and_transform(self):
        with self.assertRaises(ValueError):candidates([0,0,0],[2,0,0],20,1,[0,0,0],True,[0],4.9e9)
        verify_same_base(COORD,dict(station_position_ned_m=np.zeros(3),array_basis_in_ned=np.eye(3)))
        with self.assertRaisesRegex(ValueError,'origins'):verify_same_base(COORD,dict(station_position_ned_m=np.ones(3),array_basis_in_ned=np.eye(3)))


class RadarTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'frame_00000.h5';radar_fixture(self.path)
    def tearDown(self):self.temp.cleanup()

    def test_masked_peak_and_bounded_reads(self):
        with h5py.File(self.path,'r+') as f:
            # The invalid bright cell (.875,.5) is INSIDE the queried core.
            f['joint_power'][20,20,15,11]=100;f['joint_power'][20,20,15,12]=1e8
        with RadarVolume(self.path,CONFIG) as radar:
            q=[radar.axes[0][20],0,.85,.49]
            a,_,peak,meta=radar.query(candidate(q))
            self.assertEqual(a[0],100);self.assertLess(a[5],1);self.assertTrue(meta['valid'])
            self.assertEqual(a[4],20);np.testing.assert_allclose(peak,[q[0],0,.875,.375])
            self.assertLess(radar.read_elements,np.prod(radar.joint.shape)//4)

    def test_invalid_velocity_uses_full_doppler(self):
        with h5py.File(self.path,'r+') as f:f['joint_power'][20,35,8,8]=123
        with RadarVolume(self.path,CONFIG) as radar:
            a,p,peak,meta=radar.query(candidate([radar.axes[0][20],np.nan,0,0],False))
            self.assertEqual(meta['doppler_search_mode'],'full_doppler_axis');self.assertEqual(len(meta['window_indices'][1]),40)
            self.assertEqual(peak[1],150);self.assertTrue(np.isfinite(p).all());self.assertTrue(np.isnan(a[17]))
            self.assertTrue(np.isnan(a[9]));self.assertTrue(np.isnan(a[20]))

    def test_unverified_axis_broadens_even_with_velocity(self):
        with h5py.File(self.path,'r+') as f:f.attrs['physical_velocity_axis_verified']=False
        with RadarVolume(self.path,CONFIG) as radar:
            _,_,_,meta=radar.query(candidate([100,-10,0,0]))
            self.assertFalse(meta['doppler_prior_used']);self.assertEqual(meta['doppler_fallback_reason'],'physical_velocity_axis_unverified')

    def test_full_doppler_shape_is_circular(self):
        with h5py.File(self.path,'r+') as f:
            del f['joint_power'];data=f.create_dataset('joint_power',shape=(128,40,16,16),dtype='f4',chunks=(8,10,16,16),fillvalue=0)
            data.attrs['axes']='range,doppler,u,v';data[20,0,8,8]=10;data[20,39,8,8]=10
        with RadarVolume(self.path,CONFIG) as radar:
            a,_,_,_=radar.query(candidate([radar.axes[0][20],np.nan,0,0],False))
            self.assertLess(a[13],.51);self.assertGreater(a[13],.49)

    def test_out_of_band_prior_and_range(self):
        with RadarVolume(self.path,CONFIG) as radar:
            _,_,_,meta=radar.query(candidate([100,210,0,0]));self.assertFalse(meta['doppler_prior_used'])
            self.assertEqual(meta['doppler_fallback_reason'],'doppler_prior_outside_unambiguous_band')
            a,_,_,meta=radar.query(candidate([600,0,0,0]));self.assertFalse(meta['valid']);self.assertTrue(np.isnan(a).all())
            _,_,_,meta=radar.query(candidate([100,0,.9,.9]));self.assertFalse(meta['valid'])

    def test_fft_seams_wrap_and_interpolate(self):
        with RadarVolume(self.path,CONFIG) as radar:
            _,_,_,meta=radar.query(candidate([100,190,0,0]))
            self.assertEqual(meta['window_indices'][1],[38,39,0])
            self.assertEqual(radar.nearest(.99,2),0)
            power,coverage=radar.interpolate([100,195,.99,0])
            self.assertAlmostEqual(power,1);self.assertAlmostEqual(coverage,1)

    def test_multilinear_interpolation_16_corners(self):
        with h5py.File(self.path,'r+') as f:
            for r in (20,21):
                for d in (20,21):
                    for u in (8,9):
                        for v in (8,9):f['joint_power'][r,d,u,v]=r+2*d+3*u+4*v
        with RadarVolume(self.path,CONFIG) as radar:
            q=[20.25*radar.steps[0],2.5,.03125,.03125]
            power,coverage=radar.interpolate(q)
            self.assertAlmostEqual(power,20.25+2*20.25+3*8.25+4*8.25);self.assertAlmostEqual(coverage,1)

    def test_interpolation_mask_is_not_renormalized(self):
        with RadarVolume(self.path,CONFIG) as radar:
            power,coverage=radar.interpolate([100,0,.85,.5])
            self.assertIsNone(power);self.assertGreater(coverage,0);self.assertLess(coverage,1)

    def test_zero_power_no_peak_or_contrast(self):
        with h5py.File(self.path,'r+') as f:del f['joint_power'];f.create_dataset('joint_power',shape=(128,40,16,16),dtype='f4',chunks=(8,10,16,16),fillvalue=0).attrs['axes']='range,doppler,u,v'
        with RadarVolume(self.path,CONFIG) as radar:
            a,_,peak,meta=radar.query(candidate([100,0,0,0]))
            self.assertTrue(meta['valid']);self.assertFalse(meta['peak_valid']);self.assertEqual(a[2],0)
            self.assertTrue(np.isnan(a[4]));self.assertTrue(np.isnan(peak).all())

    def test_corrupt_source_rejected(self):
        with h5py.File(self.path,'r+') as f:f['joint_power'][20,20,8,8]=9
        with self.assertRaisesRegex(ValueError,'SHA mismatch'):source_receipt(self.path,0,'rectangular')

    def test_spatial_scale_and_invalid_mask_rejected(self):
        with h5py.File(self.path,'r+') as f:f['spacing_y_m'][()]=1.
        with self.assertRaisesRegex(ValueError,'Spatial'):RadarVolume(self.path,CONFIG)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.visual=self.root/'visual';visual_fixture(self.visual)
        self.radar={w:self.root/w for w in ('rectangular','hann')}
        for window,root in self.radar.items():
            for i in range(2):radar_fixture(root/'episode_000001'/f'frame_{i:05d}.h5',window,False,i)
            atomic_json(root/'summary.json',dict(schema='radar_joint_power_v2',status='complete',options=dict(window=window),sources={'episode_000001':dict(metadata_sha256=META)}))
        self.output=self.root/'out'
        self.args=['--visual-root',str(self.visual),'--radar-rectangular',str(self.radar['rectangular']),
            '--radar-hann',str(self.radar['hann']),'--output',str(self.output),'--workers','1']
    def tearDown(self):self.temp.cleanup()

    def test_uid_join_ignores_association_row_order(self):
        frames,_,_=read_episode(self.visual,'episode_000001')
        self.assertEqual([m['track_id'] for m in frames[0]['members']],[1,2])
        self.assertEqual(frames[0]['members'][0]['relation_context'].tolist(),list(range(14)))

    def test_changed_visual_artifact_rejected(self):
        path=self.visual/'localization/prediction_results/current/predictions/episode_000001/frames.jsonl'
        path.write_text(path.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'Changed V2G'):read_episode(self.visual,'episode_000001')

    def test_graph_identity_mismatch_rejected(self):
        path=self.visual/'group_state/prediction_results/current/predictions/episode_000001/frame_00000.npz'
        np.savez(path,track_ids=[2,1],edge_valid=np.ones((2,2),bool),member_relation_context=np.zeros((2,14)))
        refresh_visual(self.visual,'group_state')
        with self.assertRaisesRegex(ValueError,'relationship contract'):read_episode(self.visual,'episode_000001')

    def test_full_export_skip_and_repair_without_gt(self):
        self.assertEqual(main(self.args),0)
        summary=json.loads((self.output/'summary.json').read_text());self.assertEqual(summary['statistics']['written_frames'],4)
        files=sorted(self.output.glob('*/*/frame_*.npz'));self.assertEqual(len(files),4)
        times=[p.stat().st_mtime_ns for p in files]
        self.assertEqual(main(self.args),0)
        self.assertEqual([p.stat().st_mtime_ns for p in files],times)
        self.assertEqual(json.loads((self.output/'summary.json').read_text())['statistics']['reused_frames'],4)
        files[0].write_bytes(b'broken')
        self.assertEqual(main(self.args+['--check-only']),1)
        self.assertEqual(files[0].read_bytes(),b'broken')
        self.assertEqual(main(self.args),0)
        with np.load(files[0],allow_pickle=False) as arrays:
            self.assertEqual(arrays['features'].shape,(2,5,24))
            self.assertEqual(arrays['relation_context'].shape,(2,14))
            self.assertTrue(arrays['candidate_valid'].all())
        record=json.loads(files[0].with_suffix('.json').read_text())
        self.assertFalse(record['semantics']['GT_used']);self.assertEqual(record['uncertainty']['status'],'unknown')
        self.assertIn('lomo_state',record['members'][0])

    def test_missing_outputs_check_only_creates_nothing(self):
        self.assertEqual(main(self.args+['--check-only']),1);self.assertFalse(self.output.exists())

    def test_output_lock_rejects_second_writer(self):
        self.output.mkdir()
        with (self.output/'.queries.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.assertEqual(main(self.args),2)
            self.assertFalse((self.output/'summary.json').exists())

    def test_velocity_requires_real_past_interval(self):
        path=self.visual/'association/prediction_results/current/predictions/episode_000001/frames.jsonl'
        rows=list(map(json.loads,path.read_text().splitlines()));rows[1]['members'][0]['velocity_interval_s']=0
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows));refresh_visual(self.visual,'association')
        with self.assertRaisesRegex(ValueError,'physical history interval'):read_episode(self.visual,'episode_000001')

    def test_strict_sigma_and_overlapping_outputs(self):
        config=copy.deepcopy(CONFIG);config['require_calibrated_sigma']=True
        path=self.root/'strict.json';atomic_json(path,config)
        self.assertEqual(main(self.args+['--config',str(path)]),2)
        self.assertEqual(main(self.args+['--output',str(self.visual/'bad')]),2)
        self.assertFalse((self.visual/'bad').exists())

    def test_invalid_localization_preserved(self):
        path=self.visual/'localization/prediction_results/current/predictions/episode_000001/frames.jsonl'
        rows=list(map(json.loads,path.read_text().splitlines()))
        rows[0]['observations'][0].update(localization_valid=False,ray_origin=None,ray_direction=None,depth_mean_m=None,depth_std_m=None)
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows));refresh_visual(self.visual,'localization')
        self.assertEqual(main(self.args),0)
        with np.load(self.output/'rectangular/episode_000001/frame_00000.npz') as arrays:
            self.assertFalse(arrays['candidate_valid'][0].any());self.assertTrue(arrays['candidate_valid'][1].all())

    def test_empty_frames_write_empty_arrays(self):
        visual=self.root/'empty_visual';visual_fixture(visual,members=0)
        self.assertEqual(main(self.args+['--visual-root',str(visual)]),0)
        with np.load(self.output/'rectangular/episode_000001/frame_00000.npz') as arrays:
            self.assertEqual(arrays['features'].shape,(0,5,24));self.assertEqual(arrays['candidate_valid'].shape,(0,5))

    def test_different_window_iq_rejected(self):
        path=self.radar['hann']/'episode_000001/frame_00000.h5'
        with h5py.File(path,'r+') as f:f.attrs['source_iq_sha256']='d'*64
        receipt=json.loads(path.with_suffix('.json').read_text());receipt.update(source_iq_sha256='d'*64,h5_sha256=sha_file(path))
        atomic_json(path.with_suffix('.json'),receipt)
        self.assertEqual(main(self.args),2)
        self.assertEqual(json.loads((self.output/'summary.json').read_text())['status'],'failed')

    def test_invalid_config_rejected(self):
        config=copy.deepcopy(CONFIG);config['background_half_width_bins']=[2,2,8,2]
        path=self.root/'invalid.json';atomic_json(path,config)
        with self.assertRaises(ValueError):load_config(path)


if __name__=='__main__':unittest.main()
