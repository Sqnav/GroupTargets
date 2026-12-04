import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from uav_vision.scripts import group_visualization as plots,workflow


class GroupVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.data=self.root/'data';self.phase=self.root/'phase';self.results=self.root/'results'
        name='episode_000001';data=self.data/name;folder=self.phase/'episodes'/name
        data.mkdir(parents=True);folder.mkdir(parents=True)
        self.source=folder/'frames.jsonl';origin=np.array([10.,20,30]);basis=np.array([[0.,1,0],[-1,0,0],[0,0,1]])
        truth=[];frames=[]
        for fid in range(2):
            gt=np.array([[1.,0,0],[3,0,0],[2,2,0]])+np.array([.5*fid,0,0]);pred=gt+[0,3,4]
            center=pred.mean(axis=0);cov=(pred-center).T@(pred-center)/3
            values,vectors=np.linalg.eigh(cov)
            truth.append(dict(frame_idx=fid,group=dict(ids=['a','b','c'],positions_ned=(gt@basis.T+origin).tolist())))
            state=dict(valid=True,center=center.tolist(),spatial_covariance=cov.tolist(),
                principal_axis=vectors[:,-1].tolist(),principal_axis_valid=True,
                velocity=[1.,0,0] if fid else [0.,0,0],velocity_valid=bool(fid),
                velocity_interval_s=.5 if fid else None,velocity_interval_mixed=False,
                bounds_min=np.quantile(pred,.05,axis=0).tolist(),bounds_max=np.quantile(pred,.95,axis=0).tolist())
            frames.append(dict(episode_id=name,frame_idx=fid,physical_time_s=.5*fid,coordinate_frame='base_local',group=state,
                observations=[dict(track_id=i+1,track_label=f'UAV{i+1:03d}',position_3d=p.tolist(),localization_valid=True) for i,p in enumerate(pred)]))
        (data/'frames.jsonl').write_text('\n'.join(map(json.dumps,truth)))
        plots._atomic_json(data/'metadata.json',dict(frame_interval_s=.5))
        plots._atomic_json(self.data/'protocol.json',dict(episodes={name:dict(frames=2,files={p:plots._sha(data/p) for p in ('frames.jsonl','metadata.json')})},splits=dict(test=[])))
        self.source.write_text('\n'.join(map(json.dumps,frames)))
        plots._atomic_json(folder/'coordinate_frame.json',dict(origin_ned=origin.tolist(),basis_columns_in_ned=basis.tolist()))
        plots._atomic_json(self.phase/'manifest.json',dict(schema='frozen_all_episodes_v1'))
        plots._atomic_json(self.phase/'complete.json',dict(fixture=True))
        plots._atomic_json(self.results/'.workflow/current/complete.json',dict(fixture=True))
        self.config=dict(data_root=str(self.data),output=str(self.root/'baseline'));self.folder=self.results/'group_state/visualizations'/name

    def test_transformed_gt_errors_velocity_and_constant_episode_scale(self):
        counts=plots._render_groups(self.phase,self.results,self.config,workers=1)
        self.assertEqual(counts['rendered'],2)
        records=[json.loads((self.folder/f'frame_{i:05d}.json').read_text()) for i in range(2)]
        self.assertAlmostEqual(records[0]['metrics']['center_error_m'],5.)
        self.assertIsNone(records[0]['metrics']['velocity_error_m_s'])
        self.assertEqual(records[1]['metrics']['velocity_error_m_s'],0.)
        self.assertEqual(records[1]['metrics']['gt_velocity_m_s'],[1.,0,0])
        self.assertEqual(records[0]['plot_span_m'],records[1]['plot_span_m'])
        self.assertEqual(records[0]['azimuth_deg'],records[1]['azimuth_deg'])
        self.assertFalse(records[0]['GT_used_for_inference'])
        with Image.open(self.folder/'frame_00000.png') as image:self.assertEqual(image.size,(1600,1100))
        self.assertEqual(plots.group_visualization_status(self.phase,self.results,self.config)['status'],'complete')

    def test_resume_repairs_missing_images_and_removes_stale_empty_folders(self):
        plots._render_groups(self.phase,self.results,self.config,workers=1)
        with patch.object(plots,'_draw_3d',side_effect=AssertionError('Do not redraw cached images')):
            counts=plots._render_groups(self.phase,self.results,self.config,workers=1)
        self.assertEqual(counts['reused'],2)
        stale=self.folder.parent/'episode_999999';stale.mkdir();(stale/'frame_00000.png').write_bytes(b'stale')
        (self.folder/'frame_00001.png').unlink()
        self.assertEqual(plots.group_visualization_status(self.phase,self.results,self.config)['status'],'pending')
        counts=plots._render_groups(self.phase,self.results,self.config,workers=1)
        self.assertEqual(counts['rendered'],1);self.assertEqual(counts['reused'],1)
        self.assertFalse(stale.exists())

    def test_changed_gt_is_rejected(self):
        (self.data/'episode_000001/frames.jsonl').write_text('{}')
        with self.assertRaisesRegex(ValueError,'Published GT labels changed'):
            plots._render_groups(self.phase,self.results,self.config,workers=1)

    def test_lightweight_subprocess_and_spawn_workers(self):
        counts=plots.render_groups(self.phase,self.results,self.config,workers=2)
        self.assertEqual(counts['frames'],2)
        self.assertEqual(plots.group_visualization_status(self.phase,self.results,self.config)['status'],'complete')

    def test_workflow_adds_only_missing_group_images(self):
        args=workflow.arguments(['--results-root',str(self.results)])
        with patch.object(workflow,'export_modules'),patch.object(workflow,'visualization_status',return_value=dict(status='complete')), \
             patch.object(workflow,'render_members',side_effect=AssertionError('Do not rerender RGB pictures')), \
             patch.object(workflow,'group_visualization_status',return_value=dict(status='pending')), \
             patch.object(workflow,'render_groups') as render,patch.object(workflow,'print_image_locations'):
            self.assertEqual(workflow.finish_outputs(args,self.config,self.phase),0)
            render.assert_called_once_with(self.phase,self.results,self.config,16)

    def test_workflow_skips_complete_group_images(self):
        args=workflow.arguments(['--results-root',str(self.results)])
        with patch.object(workflow,'export_modules'),patch.object(workflow,'visualization_status',return_value=dict(status='complete')), \
             patch.object(workflow,'group_visualization_status',return_value=dict(status='complete')), \
             patch.object(workflow,'render_groups',side_effect=AssertionError('Do not redraw')), \
             patch.object(workflow,'print_image_locations'):
            self.assertEqual(workflow.finish_outputs(args,self.config,self.phase),0)


if __name__=='__main__':unittest.main()
