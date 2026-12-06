"""Shared regions preserve mixed-source ambiguity and GT-free inference."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from multimodal_fusion.scripts.common import atomic_json,digest,sha_file
from multimodal_fusion.artifacts import atomic_npz
from multimodal_fusion.shared_evidence.regions import extract_regions,validate_config
from multimodal_fusion.shared_evidence.graph import build_shared_evidence
from multimodal_fusion.shared_evidence.run import main,process_frame,read_artifact
from test_queries import radar_fixture,refresh_radar,CONFIG,COORD

DEFAULT=json.loads((Path(__file__).resolve().parents[1]/'configs/shared_evidence.json').read_text())


def example(n=2,k=2):
    axes=[np.arange(10,dtype=float),np.arange(-3,3,dtype=float),np.arange(-4,4)/4,np.arange(-4,4)/4]
    u,v=np.meshgrid(axes[2],axes[3],indexing='ij');ae=u*u+v*v<=1;rd=np.ones((10,6),bool)
    power=np.full((10,6,8,8),.01,np.float32);power[3,3,4,4]=100;power[8,3,4,4]=50
    entries=[dict(valid=True,window_indices=[[2,3,4],list(range(6)),[3,4,5],[3,4,5]],doppler_prior_used=False) for j in range(k)]
    members=[dict(track_id=i+1,detection_uid=f'd{i+1}',candidates=copy.deepcopy(entries),depth_std_m=1.,lomo_state=dict(valid=True,center=[3.,0,0],spatial_covariance=np.eye(3).tolist()),
                  relation_context=[0.]*14,relation_context_valid=True) for i in range(n)]
    record=dict(members=members,radar_processing=dict(physical_velocity_axis_verified=False))
    arrays=dict(depth_offsets_sigma=np.arange(k),candidate_valid=np.ones((n,k),bool),
        query_r_fD_u_v=np.broadcast_to([3.,10.,0.,0.],(n,k,4)).copy(),
        candidate_position_3d=np.broadcast_to([3.,0.,0.],(n,k,3)).copy(),
        features=np.ones((n,k,24)),doppler_profile_power=np.ones((n,k,6)),rd_valid=rd,ae_valid=ae,
        **dict(zip(('range_axis','doppler_axis','u_axis','v_axis'),axes)))
    return power,axes,rd,ae,record,arrays


class SharedRegionsTests(unittest.TestCase):
    def test_invalid_physical_bin_is_never_a_token(self):
        power,axes,rd,ae,_,_=example();power[2,3,0,0]=1e10
        regions=extract_regions(power,axes,rd,ae,DEFAULT)
        self.assertEqual(len(regions['evidence_tokens']),2)
        self.assertEqual(float(regions['evidence_tokens'][:,8].max()),100.)
        self.assertTrue(regions['evidence_token_valid'].all())

    def test_periodic_doppler_seam_peak_deduplicates_and_range_does_not_wrap(self):
        power,axes,rd,ae,_,_=example();power[:]=.01
        power[0,0,4,4]=100;power[0,-1,4,4]=99;power[-1,0,4,4]=80
        regions=extract_regions(power,axes,rd,ae,DEFAULT)
        self.assertEqual(len(regions['evidence_tokens']),2)
        first=regions['evidence_support_bin_ids'][0][regions['evidence_support_valid'][0]]
        coords=np.asarray(np.unravel_index(first,power.shape)).T
        self.assertIn(5,coords[:,1]);self.assertNotIn(9,coords[:,0])

    def test_empty_and_uniform_response_do_not_invent_evidence(self):
        power,axes,rd,ae,_,_=example()
        for value in (0.,1.):
            power[:]=value;regions=extract_regions(power,axes,rd,ae,DEFAULT)
            self.assertEqual(regions['evidence_tokens'].shape,(0,29))

    def test_region_cap_exposes_truncation(self):
        power,axes,rd,ae,_,_=example();config={**DEFAULT,'maximum_evidence_regions':1}
        regions=extract_regions(power,axes,rd,ae,config)
        self.assertEqual(len(regions['evidence_tokens']),1)
        self.assertTrue(regions['extraction_statistics']['region_limit_reached'])

    def test_force_one_to_one_option_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'many-to-many'):validate_config({**DEFAULT,'maximum_edges_per_candidate':1})


class SharedGraphTests(unittest.TestCase):
    def build(self,n=2,k=2,obs=None):
        p,a,rd,ae,record,arrays=example(n,k);regions=extract_regions(p,a,rd,ae,DEFAULT)
        result=build_shared_evidence(record,arrays,regions,obs or {},DEFAULT)
        return record,arrays,regions,result

    def test_same_evidence_can_connect_multiple_members_and_candidates(self):
        _,_,_,result=self.build()
        np.testing.assert_array_equal(result['evidence_member_degree'],[2,0])
        np.testing.assert_array_equal(result['evidence_candidate_degree'],[4,0])
        self.assertEqual(int(result['candidate_evidence_edge_valid'].sum()),4)
        np.testing.assert_allclose(result['candidate_evidence_attention'].sum(axis=-1)+result['candidate_auxiliary_attention'].sum(axis=-1)+result['candidate_null_weight'],1.)

    def test_no_silent_unverified_velocity_conditioning(self):
        _,_,_,result=self.build()
        self.assertTrue(np.isnan(result['candidate_evidence_edges'][...,1]).all())
        self.assertTrue(np.isfinite(result['candidate_evidence_edges'][0,0,0,[0,2,3]]).all())

    def test_invalid_tensor_candidate_has_no_edges_or_attention(self):
        record,arrays,regions,_=self.build();arrays['candidate_valid'][0,0]=False
        result=build_shared_evidence(record,arrays,regions,{},DEFAULT)
        self.assertFalse(result['candidate_evidence_edge_valid'][0,0].any())
        self.assertTrue((result['candidate_evidence_attention'][:,0,0]==0).all())
        self.assertTrue((result['candidate_null_weight'][:,0,0]==1).all())

    def test_observer_prior_and_unexplained_background_preserve_power(self):
        record,arrays,regions,_=self.build();before=regions['evidence_tokens'].copy()
        cells=regions['evidence_support_bin_ids'][1][regions['evidence_support_valid'][1]]
        result=build_shared_evidence(record,arrays,regions,dict(core_bin_ids=cells),DEFAULT)
        self.assertEqual(result['observer_evidence_overlap'][1],1)
        self.assertFalse(result['background_evidence'][1])
        self.assertTrue(result['auxiliary_node_valid'][0])
        np.testing.assert_array_equal(result['auxiliary_node_names'],['observer_support','background_unknown'])
        np.testing.assert_array_equal(regions['evidence_tokens'],before)
        without=build_shared_evidence(record,arrays,regions,{},DEFAULT)
        self.assertTrue(without['background_evidence'][1])
        self.assertEqual(without['statistics']['unexplained_evidence_ratio'],.5)

    def test_member_order_is_equivariant(self):
        record,arrays,regions,first=self.build();record['members']=record['members'][::-1]
        changed={k:v[::-1].copy() if k in ('candidate_valid','query_r_fD_u_v','candidate_position_3d','features','doppler_profile_power') else v for k,v in arrays.items()}
        second=build_shared_evidence(record,changed,regions,{},DEFAULT)
        np.testing.assert_allclose(first['member_evidence_context'][:,::-1],second['member_evidence_context'])
        np.testing.assert_array_equal(first['evidence_member_degree'],second['evidence_member_degree'])

    def test_no_members_and_no_evidence_are_valid_null_cases(self):
        record,arrays,regions,result=self.build(n=0)
        self.assertEqual(result['member_evidence_context'].shape,(4,0,29))
        self.assertTrue(result['background_evidence'].all())
        p,a,rd,ae,record,arrays=example();p[:]=0;regions=extract_regions(p,a,rd,ae,DEFAULT)
        result=build_shared_evidence(record,arrays,regions,{},DEFAULT)
        self.assertTrue((result['candidate_null_weight']==1).all())
        self.assertFalse(result['member_evidence_context_valid'].any())
        self.assertFalse(result['ambiguity_valid'].any())
        self.assertEqual(result['candidate_evidence_edges'].shape,(2,2,0,14))

    def test_gt_fields_are_never_accessed(self):
        class Guarded(dict):
            def __getitem__(self,key):
                if 'gt' in key.lower() or 'truth' in key.lower():raise AssertionError('GT read')
                return super().__getitem__(key)
        record,arrays,regions,_=self.build();record=Guarded(record)
        record['GT_position']=object();record['group_truth']=object()
        result=build_shared_evidence(record,arrays,regions,{},DEFAULT)
        self.assertEqual(result['statistics']['evidence_node_count'],2)


class SharedArtifactTests(unittest.TestCase):
    def test_cli_outputs_hash_reuse_and_detects_source_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);qroot=root/'queries';obsroot=root/'observer';out=root/'shared';episode='episode_000001'
            h=root/'radar/frame_00000.h5';radar_fixture(h,verified=False,fill=.01)
            with h5py.File(h,'r+') as f:f['joint_power'][20,20,8,8]=100
            refresh_radar(h)
            p,_,_,_,record,arrays=example()
            with h5py.File(h,'r') as f:
                for key in ('range_axis','doppler_axis','u_axis','v_axis','rd_valid','ae_valid'):arrays[key]=f[key][...]
            for member in record['members']:
                for entry in member['candidates']:entry['window_indices']=[[19,20,21],list(range(40)),[7,8,9],[7,8,9]]
            arrays.update(doppler_profile_power=np.ones((2,2,40)),track_ids=np.array([1,2]),detection_uids=np.array(['d1','d2']))
            arrays['ray_origin']=np.zeros((2,3))
            arrays.update(candidate_depth_m=np.full((2,2),100.),feature_valid=np.isfinite(arrays['features']),
                ray_direction=np.tile([1.,0.,0.],(2,1)),depth_mean_m=np.full(2,100.),depth_std_m=np.ones(2),
                relation_context=np.zeros((2,14)),relation_context_valid=np.ones(2,bool))
            arrays['query_r_fD_u_v'][:]=[float(arrays['range_axis'][20]),100,0,0]
            record.update(schema='visual_ray_radar_queries_v1',coordinate_frame='base_local',episode_id=episode,frame_idx=0,physical_time_s=0.,
                config=CONFIG,coordinate_transform=COORD,uncertainty=dict(status='uncalibrated'),radar_source=dict(file=str(h),sha256=sha_file(h)))
            q=qroot/'rectangular'/episode/'frame_00000.npz';q.parent.mkdir(parents=True);atomic_npz(q,arrays)
            record['npz_sha256']=sha_file(q);record['content_sha256']=digest(record);atomic_json(q.with_suffix('.json'),record)
            obs=obsroot/'rectangular'/episode/q.name;obs.parent.mkdir(parents=True)
            atomic_npz(obs,dict(core_bin_ids=np.array([],np.int32)))
            orow=dict(schema='observer_conditioned_4d_query_v1',coordinate_frame='base_local',episode_id=episode,frame_idx=0,
                navigation=dict(physical_time_s=0.,position_base_local=[0.,0.,0.]),
                binding=dict(radar_source=record['radar_source'],config=CONFIG),support=dict(cpi_valid=False),npz_sha256=sha_file(obs))
            orow['content_sha256']=digest(orow);atomic_json(obs.with_suffix('.json'),orow)
            atomic_json(qroot/'summary.json',dict(status='complete',artifacts=[str(q.relative_to(qroot))]))
            split=root/'splits.json';atomic_json(split,dict(splits=dict(train=[episode],validation=[])))
            args=['--output',str(qroot),'--observer-output',str(obsroot),'--shared-output',str(out),'--shared-splits',str(split),
                '--window','rectangular','--shared-workers','1','--no-shared-plots']
            self.assertEqual(main(args),0);self.assertEqual(main(args+['--check-only']),0)
            self.assertEqual(main(args),0)
            summary=json.loads((out/'summary.json').read_text());self.assertEqual(summary['reused_frames'],1)
            saved,_=read_artifact(out/'rectangular'/episode/q.name)
            self.assertFalse(saved['semantics']['GT_used']);self.assertFalse(saved['semantics']['predictions_modified'])
            with h5py.File(h,'r+') as f:f['joint_power'][20,20,8,8]=200
            self.assertEqual(main(args+['--check-only']),1)
            with self.assertRaisesRegex(ValueError,'HDF5 SHA'):process_frame(q,obs,DEFAULT)


class SharedPlotCacheTests(unittest.TestCase):
    def test_plot_reuse_and_corruption_repair(self):
        from multimodal_fusion.shared_evidence.plotting import plot_frame
        p,a,rd,ae,record,arrays=example()
        regions=extract_regions(p,a,rd,ae,DEFAULT)
        graph=build_shared_evidence(record,arrays,regions,{},DEFAULT)
        data={**regions,**graph,'candidate_track_ids':np.array([1,2])}
        # Plot input consists of flat arrays; numerical worker normally removes statistics.
        for key in ('extraction_statistics','statistics','ablation_statistics'):data.pop(key,None)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'frame.npz';image=root/'images/frame.png'
            atomic_npz(source,data)
            atomic_json(source.with_suffix('.json'),dict(episode_id='episode_000001',frame_idx=0,window='rectangular',input_status=dict(exploratory=True)))
            plot_frame(source,image);modified=image.stat().st_mtime_ns
            plot_frame(source,image);self.assertEqual(modified,image.stat().st_mtime_ns)
            image.write_bytes(b'corrupt');plot_frame(source,image)
            self.assertTrue(image.read_bytes().startswith(b'\x89PNG'))


if __name__=='__main__':unittest.main()
