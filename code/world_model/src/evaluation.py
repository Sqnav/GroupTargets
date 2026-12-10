"""Offline CV forecasts: identity anchored at origin, GT never enters observations."""
from collections import OrderedDict,defaultdict
import copy
import json
from pathlib import Path
import numpy as np
from world_model.scripts.source_compatibility import source_sha
from multimodal_fusion.scripts.common import digest,sha_file
from multimodal_fusion.scripts.v2g import checked_index,verify_artifact
from multimodal_fusion.diagnostics.vision_geometry import match_boxes

CHI2_3_95=7.814727903251179


def ellipsoid_contains(error,covariance):
    error=np.asarray(error,float);covariance=np.asarray(covariance,float)
    if error.shape!=(3,) or covariance.shape!=(3,3) or not np.isfinite(error).all() or not np.isfinite(covariance).all():return None
    covariance=(covariance+covariance.T)/2
    if np.linalg.eigvalsh(covariance).min()<=0:return None
    return bool(error@np.linalg.solve(covariance,error)<=CHI2_3_95)


def occlude_members(frames,start_index,length,track_uids=None):
    """Deterministic contiguous dropout; original data and GT are untouched.

    Track UIDs are chosen from the observation at dropout origin, never truth.
    The first frame after the interval is restored exactly for reappearance.
    """
    if start_index<0 or length<1 or start_index>=len(frames):raise ValueError('Invalid occlusion interval')
    selected=set(track_uids or [m['track_uid'] for m in frames[start_index]['members'][:1]])
    output=copy.deepcopy(frames)
    for frame in output[start_index:start_index+length]:
        frame['members']=[m for m in frame['members'] if m['track_uid'] not in selected]
    return output,dict(start_index=start_index,length=length,track_uids=sorted(selected),
        reappearance_index=start_index+length if start_index+length<len(frames) else None,
        selection='observed track IDs at occlusion origin; no GT or future observations used')


class OfflineEvaluator:
    def __init__(self,data_root,visual_root,splits_path):
        self.data_root=Path(data_root).resolve();self.visual_root=Path(visual_root).resolve();self.records=[];self._cache=OrderedDict()
        splits_path=Path(splits_path);splits=json.loads(splits_path.read_text());self.protocol=json.loads((self.data_root/'protocol.json').read_text())
        if splits['capture_protocol_sha256']!=sha_file(self.data_root/'protocol.json'):raise ValueError('Evaluation split protocol mismatch')
        if set(splits['splits'])!={'train','validation'}:raise ValueError('Evaluation expects train/validation only')
        self.split_of={e:s for s,names in splits['splits'].items() for e in names}
        if len(self.split_of)!=sum(len(v) for v in splits['splits'].values()):raise ValueError('Evaluation split overlap')
        self.detection=self.visual_root/'detection/prediction_results/current';self.det_index=checked_index(self.detection)
        sources={str(splits_path.resolve()):sha_file(splits_path),str(self.data_root/'protocol.json'):sha_file(self.data_root/'protocol.json'),
            str(self.detection/'complete.json'):sha_file(self.detection/'complete.json')}
        for name in sorted(self.split_of):
            root=self.data_root/name
            for filename in ('frames.jsonl','metadata.json'):
                path=root/filename;actual=sha_file(path)
                if actual!=self.protocol['episodes'][name]['files'][filename]:raise ValueError('Published evaluation GT source changed')
                sources[str(path)]=actual
            echo=root/'echoes/metadata.json';sources[str(echo)]=sha_file(echo)
            relative=f'predictions/{name}/frames.jsonl';verify_artifact(self.detection,relative,self.det_index)
            sources[str(self.detection/relative)]=sha_file(self.detection/relative)
        self._expected=sources
        self.binding=dict(schema='causal_world_model_offline_evaluation_v1',sources_sha256=digest(sources),sources=sources,
            split_manifest_sha256=sha_file(splits_path),implementation_sha256=source_sha(__file__),
            matching='frame-origin detector IoU Hungarian; GT identity held fixed for the full rollout',
            confidence_ellipsoid=dict(dimension=3,nominal=.95,mahalanobis_squared_threshold=CHI2_3_95),GT_used_only_after_forecasting=True)

    def labels_for_episode(self,name):
        """frame_idx -> GT positions/IDs/time plus OFFLINE UID-to-GT assignment."""
        if name not in self.split_of:raise ValueError('Episode outside train/validation')
        if name in self._cache:self._cache.move_to_end(name);return self._cache[name]
        root=self.data_root/name;det_path=self.detection/f'predictions/{name}/frames.jsonl'
        for path in (root/'frames.jsonl',root/'metadata.json',root/'echoes/metadata.json',det_path):
            if sha_file(path)!=self._expected[str(path)]:raise ValueError('Evaluation source changed during G1')
        capture=[json.loads(line) for line in (root/'frames.jsonl').read_text().splitlines()]
        metadata=json.loads((root/'metadata.json').read_text());echo=json.loads((root/'echoes/metadata.json').read_text())
        basis=np.asarray(echo['array_basis_in_ned'],float);origin=np.asarray(echo['station_position_ned_m'],float)
        detections={r['frame_idx']:r for r in map(json.loads,det_path.read_text().splitlines())};result={}
        for frame in capture:
            fid=frame['frame_idx'];group=frame['group'];positions=(np.asarray(group['positions_ned'],float).reshape(-1,3)-origin)@basis
            rows=detections[fid]['detections'];pairs=match_boxes([r['bbox_xyxy'] for r in rows],group['bboxes_xywh'],.5)
            assignment={rows[i]['detection_uid']:group['ids'][j] for i,j in pairs}
            center=positions.mean(0) if len(positions) else np.full(3,np.nan)
            covariance=(positions-center).T@(positions-center)/len(positions) if len(positions) else np.full((3,3),np.nan)
            result[fid]=dict(positions_base_local=positions,ids=list(group['ids']),physical_time_s=float(fid*metadata['frame_interval_s']),
                detection_uid_to_gt_id=assignment,center=center,spatial_covariance=covariance,
                coordinate_frame='base_local',frame_idx=fid,origin_ned=origin,basis_columns_in_ned=basis)
        self._cache[name]=result
        while len(self._cache)>2:self._cache.popitem(last=False)
        return result

    def evaluate_forecast(self,origin_frame,origin_state,forecast_states,horizon_frames):
        name=origin_frame['episode_id'];fid=origin_frame['frame_idx'];labels=self.labels_for_episode(name)
        ids=sorted(labels);index=ids.index(fid);future_ids=ids[index+1:index+1+horizon_frames]
        if len(future_ids)<horizon_frames:return None
        if len(forecast_states)!=horizon_frames:raise ValueError('Forecast must contain every step through the requested horizon')
        origin_time=float(origin_frame['physical_time_s'])
        if not np.isclose(origin_time,labels[fid]['physical_time_s'],rtol=0,atol=1e-7):raise ValueError('Evaluation origin time differs from capture')
        if origin_state.get('episode_id')!=name or not np.isclose(origin_state['physical_time_s'],origin_time,rtol=0,atol=1e-7):
            raise ValueError('Forecast anchor state differs from origin observation')
        coordinate=origin_frame['coordinate_transform']
        if not np.allclose(coordinate['origin_ned'],labels[fid]['origin_ned'],rtol=0,atol=1e-6) or not np.allclose(coordinate['basis_columns_in_ned'],labels[fid]['basis_columns_in_ned'],rtol=0,atol=1e-7):
            raise ValueError('World observation and offline GT base_local coordinates differ')
        # Matching uses only detections at or before forecast origin. Ground
        # truth does not change source identity, observations or forecasts.
        past={uid:gid for old in ids[:index+1] for uid,gid in labels[old]['detection_uid_to_gt_id'].items()}
        anchors={}
        for member in origin_state['members']:
            uid=member.get('detection_uid') or member.get('last_detection_uid')
            if uid in past:anchors[member['world_track_id']]=past[uid]
        # Multiple tracks claiming the same truth remain distinct in diagnostics;
        # coverage denominators use unique GT identities to avoid duplicates
        # appearing to improve coverage. Such conflicts are explicitly counted.
        occurrences=defaultdict(list)
        for track,gid in anchors.items():occurrences[gid].append(track)
        conflicts=sum(len(v)-1 for v in occurrences.values());ambiguous={t for v in occurrences.values() if len(v)>1 for t in v}
        usable={t:gid for t,gid in anchors.items() if t not in ambiguous}
        member_steps=[];center_errors=[];shape_errors=[];shape_relative=[];group_missing=0;gt_steps=0
        for step,(future,state) in enumerate(zip(future_ids,forecast_states),1):
            target=labels[future]
            if state.get('episode_id',name)!=name or not np.isclose(state['physical_time_s'],target['physical_time_s'],rtol=0,atol=1e-7):
                raise ValueError('Forecast target times must use the actual physical schedule')
            by_id=dict(zip(target['ids'],target['positions_base_local']));pred={m['world_track_id']:m for m in state['members']}
            if len(pred)!=len(state['members']):raise ValueError('Duplicate world track in forecast')
            for track,gid in usable.items():
                if gid not in by_id:continue
                gt_steps+=1;m=pred.get(track);error=None;covered=None
                if m is not None:
                    position=np.asarray(m['position_3d'],float)
                    if position.shape==(3,) and np.isfinite(position).all():
                        residual=position-by_id[gid];error=float(np.linalg.norm(residual));covered=ellipsoid_contains(residual,m.get('position_covariance'))
                member_steps.append(dict(world_track_id=track,gt_id=gid,step=step,error_m=error,ellipsoid_95_covered=covered))
            group=state.get('group',{});center=np.asarray(group.get('center'),float);covariance=np.asarray(group.get('spatial_covariance'),float)
            if group.get('valid') and center.shape==(3,) and np.isfinite(center).all():center_errors.append(float(np.linalg.norm(center-target['center'])))
            else:group_missing+=1
            if group.get('valid') and covariance.shape==(3,3) and np.isfinite(covariance).all():
                difference=float(np.linalg.norm(covariance-target['spatial_covariance'],'fro'));shape_errors.append(difference)
                shape_relative.append(difference/max(float(np.linalg.norm(target['spatial_covariance'],'fro')),1e-12))
        per_track=defaultdict(list)
        for row in member_steps:per_track[row['world_track_id']].append(row)
        complete=[v for v in per_track.values() if len(v)==horizon_frames and all(r['error_m'] is not None for r in v)]
        errors=[r['error_m'] for r in member_steps if r['error_m'] is not None]
        terminal=[r['error_m'] for r in member_steps if r['step']==horizon_frames and r['error_m'] is not None]
        coverage_success=sum(r['ellipsoid_95_covered'] is True for r in member_steps)
        row=dict(episode_id=name,split=self.split_of[name],origin_frame_idx=fid,origin_time_s=origin_time,horizon_frames=horizon_frames,
            actual_horizon_s=labels[future_ids[-1]]['physical_time_s']-origin_time,forecast_steps=horizon_frames,
            origin_gt_count=len(labels[fid]['ids']),origin_world_track_count=len(origin_state['members']),
            anchored_unique_gt_count=len(occurrences),unambiguous_anchor_count=len(usable),duplicate_gt_identity_claims=conflicts,
            origin_gt_without_unique_anchor=len(set(labels[fid]['ids'])-set(usable.values())),
            expected_member_steps=gt_steps,predicted_member_steps=len(errors),missing_member_steps=gt_steps-len(errors),
            complete_member_trajectories=len(complete),ADE_complete_trajectory_m=[float(np.mean([r['error_m'] for r in v])) for v in complete],
            FDE_complete_trajectory_m=[v[-1]['error_m'] for v in complete],
            available_member_errors_m=errors,available_terminal_errors_m=terminal,
            group_center_errors_m=center_errors,missing_group_steps=group_missing,
            spatial_shape_frobenius_errors_m2=shape_errors,spatial_shape_relative_errors=shape_relative,
            ellipsoid_95_successes=coverage_success,ellipsoid_95_denominator=gt_steps,
            invalid_covariance_steps=sum(r['error_m'] is not None and r['ellipsoid_95_covered'] is None for r in member_steps),
            identity_anchoring='GT association fixed from observations at/before origin; no future rematching',
            member_steps=member_steps)
        self.records.append(row);return row

    def summary(self):return summarize_records(self.records)

    def validate_unchanged(self):
        for file,expected in self._expected.items():
            if sha_file(file)!=expected:raise ValueError('G1 offline evaluation source changed: '+file)
        return True


def summarize_records(records):
    records=list(records);groups=defaultdict(list)
    for row in records:groups[(row['split'],row['horizon_frames'])].append(row)
    def mean(values):return float(np.mean(values)) if values else None
    output={}
    for (split,horizon),rows in sorted(groups.items()):
        field=lambda name:[value for row in rows for value in row[name]]
        centers=field('group_center_errors_m');coverage_den=sum(r['ellipsoid_95_denominator'] for r in rows)
        expected=sum(r['expected_member_steps'] for r in rows);predicted=sum(r['predicted_member_steps'] for r in rows)
        output.setdefault(split,{})[str(horizon)]=dict(eligible_forecast_origins=len(rows),episode_count=len({r['episode_id'] for r in rows}),
            member_ADE_m=mean(field('ADE_complete_trajectory_m')),member_FDE_m=mean(field('FDE_complete_trajectory_m')),
            complete_member_trajectories=sum(r['complete_member_trajectories'] for r in rows),
            available_step_ADE_m=mean(field('available_member_errors_m')),available_terminal_FDE_m=mean(field('available_terminal_errors_m')),
            expected_member_steps=expected,predicted_member_steps=predicted,missing_member_steps=expected-predicted,
            member_prediction_availability=predicted/expected if expected else None,
            missing_origin_gt_anchors=sum(r['origin_gt_without_unique_anchor'] for r in rows),
            duplicate_gt_identity_claims=sum(r['duplicate_gt_identity_claims'] for r in rows),
            group_center_rmse_m=float(np.sqrt(np.mean(np.square(centers)))) if centers else None,
            group_center_evaluated_steps=len(centers),missing_group_steps=sum(r['missing_group_steps'] for r in rows),
            spatial_shape_frobenius_mae_m2=mean(field('spatial_shape_frobenius_errors_m2')),
            spatial_shape_relative_error=mean(field('spatial_shape_relative_errors')),
            ellipsoid_95_coverage=sum(r['ellipsoid_95_successes'] for r in rows)/coverage_den if coverage_den else None,
            ellipsoid_95_denominator=coverage_den,invalid_covariance_steps=sum(r['invalid_covariance_steps'] for r in rows))
    return dict(by_split_and_horizon=output,uncertainty_coverage='3D Gaussian ellipsoid Mahalanobis squared <= chi2_3(.95); prediction-only missing steps count as failures',
        member_error_scope='ADE/FDE use complete anchored trajectories; also report available-only errors and all missing/anchor denominators to expose survival bias',
        TRAIN_scope='in-sample operational diagnostics, not validation accuracy',
        horizon_scope='Only origins with the full requested future schedule; insufficient history/future counted by runner',GT_used_only_for_offline_evaluation=True)
