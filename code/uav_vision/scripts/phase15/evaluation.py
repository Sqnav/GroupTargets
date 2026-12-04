"""GT is confined to post-inference acceptance metrics and grouping labels."""
from collections import defaultdict
import numpy as np
from ..geometry import match_boxes,rotation_wxyz


def stats(values):
    x=np.asarray(values,float);x=x[np.isfinite(x)]
    if not len(x):return dict(count=0,mae=None,rmse=None,p95=None,p99=None)
    return dict(count=len(x),mae=float(abs(x).mean()),rmse=float(np.sqrt((x*x).mean())),
        p95=float(np.quantile(abs(x),.95)),p99=float(np.quantile(abs(x),.99)))


def bin_name(value,edges):
    for lower,upper in zip(edges[:-1],edges[1:]):
        if lower<=value<upper:return f'[{lower},{upper})'
    return 'unknown'


class Acceptance:
    def __init__(self):
        self.members=[];self.frames=[];self.group_errors=[];self.relation=[];self.previous={};self.history={}

    def add(self,name,frame,metadata,origin,basis,observations,state,graph):
        # Called only after observations/group/graph have been finalized.
        truth=frame['group'];positions=(np.asarray(truth['positions_ned'])-origin)@basis
        ids=truth['ids'];boxes=[r['bbox_xyxy'] for r in observations]
        pairs=match_boxes(boxes,truth['bboxes_xywh'],.5)
        by_gt={j:i for i,j in pairs};current_gt={tid:p for tid,p in zip(ids,positions)}
        time=frame['frame_idx']*metadata['frame_interval_s'];prev=self.previous.get(name)
        history=self.history.setdefault(name,{})
        gt_velocity={}
        if prev:
            dt=time-prev['time']
            if dt<=0:raise ValueError('Non-increasing evaluation time')
            gt_velocity={tid:(p-prev['positions'][tid])/dt for tid,p in current_gt.items() if tid in prev['positions']}
        gt_center=positions.mean(axis=0);centered=positions-gt_center;gt_shape=centered.T@centered/len(positions)
        # Compare velocity against GT over the same physical interval. Mixed
        # intervals remain exported, but no single-time-window group score is claimed.
        interval=state.get('velocity_interval_s')
        gt_velocity={};gt_group_velocity=None
        if interval is not None and interval>0:
            start=time-interval
            past=next((positions for t,positions in history.items() if abs(t-start)<1e-8),None)
            if past is not None and set(past)==set(current_gt):
                gt_velocity={tid:(p-past[tid])/interval for tid,p in current_gt.items()}
                gt_group_velocity=np.mean(list(gt_velocity.values()),axis=0)
        per_frame=[];rel_errors=[];velocity_errors=[]
        for j,tid in enumerate(ids):
            i=by_gt.get(j);obs=observations[i] if i is not None else None
            valid=obs is not None and obs['localization_valid']
            position_error=float(np.linalg.norm(np.asarray(obs['position_3d'])-positions[j])) if valid else None
            relative=np.asarray(truth['positions_ned'][j])-np.asarray(frame['camera']['camera_position_ned'])
            distance=float(np.linalg.norm(relative))
            quat=truth.get('orientations_wxyz',[None]*len(ids))[j]
            angle=None
            if quat is not None:
                forward=rotation_wxyz(quat)[:,0];angle=float(np.rad2deg(np.arccos(np.clip(forward@(-relative)/max(distance,1e-9),-1,1))))
            row=dict(episode=name,frame_idx=frame['frame_idx'],target_id=tid,box_matched=obs is not None,matched=valid,error_3d=position_error,
                asset=truth.get('asset_ids',['unknown']*len(ids))[j],distance_bin=bin_name(distance,[0,20,40,60,100,float('inf')]),
                aspect_bin=bin_name(angle,[0,45,90,135,181]) if angle is not None else 'unknown',
                box_scale_bin=bin_name(min(obs['bbox_xyxy'][2]-obs['bbox_xyxy'][0],obs['bbox_xyxy'][3]-obs['bbox_xyxy'][1]),[0,8,16,32,64,float('inf')]) if obs is not None else 'undetected',depth_error=None,z_raw=None,z_calibrated=None)
            if valid:
                p=np.asarray(obs['position_3d']);o=np.asarray(obs['ray_origin']);d=np.asarray(obs['ray_direction'])
                rho=float((positions[j]-o)@d);error=obs['depth_mean_m']-rho
                row.update(depth_error=error,z_raw=abs(error)/obs['depth_std_raw_m'],z_calibrated=abs(error)/obs['depth_std_m'],
                    box_scale_bin=bin_name(min(obs['bbox_xyxy'][2]-obs['bbox_xyxy'][0],obs['bbox_xyxy'][3]-obs['bbox_xyxy'][1]),[0,8,16,32,64,float('inf')]))
                if state['valid']:rel_errors.append(float(np.linalg.norm(np.asarray(state['relative_positions'][i])-centered[j])))
                if state.get('velocity_valid') and state['relative_velocity_valid'][i] and tid in gt_velocity:
                    velocity_errors.append(float(np.linalg.norm(state['relative_velocities'][i]-(gt_velocity[tid]-gt_group_velocity))))
            self.members.append(row);per_frame.append(row)
        self.frames.append(dict(episode=name,gt=len(ids),detected=len(observations),matched=len(pairs),
            all_gt_success={str(t):all(r['matched'] and r['error_3d']<=t for r in per_frame) for t in (1,3,5)}))
        if state['valid']:
            entry=dict(episode=name,center_error=float(np.linalg.norm(state['center']-gt_center)),
                shape_covariance_frobenius_error_m2=float(np.linalg.norm(state['spatial_covariance']-gt_shape)),
                relative_position_errors=rel_errors,relative_velocity_errors=velocity_errors,
                group_velocity_error=float(np.linalg.norm(state['velocity']-gt_group_velocity)) if state['velocity_valid'] and gt_group_velocity is not None else None)
            self.group_errors.append(entry)
        self.relation.append(dict(episode=name,edges=int(graph['edge_valid'].sum()),
            velocity_edges=int(graph['relative_velocity_valid'].sum()),
            entropy=float(-(graph['attention']*np.log(np.maximum(graph['attention'],1e-12))).sum()),nodes=len(observations)))
        self.previous[name]=dict(time=time,positions=current_gt)
        history[time]=current_gt

    def summarize(self,names=None):
        selected=set(names) if names is not None else None
        members=[r for r in self.members if selected is None or r['episode'] in selected]
        frames=[r for r in self.frames if selected is None or r['episode'] in selected]
        groups=[r for r in self.group_errors if selected is None or r['episode'] in selected]
        matched=[r for r in members if r['matched']]
        def summary(rows):
            m=[r for r in rows if r['matched']]
            return dict(gt=len(rows),matched=len(m),box_matched=sum(r['box_matched'] for r in rows),
                invalid_localization_count=sum(r['box_matched'] and not r['matched'] for r in rows),position_3d_m=stats([r['error_3d'] for r in m]),
                depth_m=stats([r['depth_error'] for r in m]),
                all_gt_success_rate={str(t):sum(r['matched'] and r['error_3d']<=t for r in rows)/max(len(rows),1) for t in (1,3,5)})
        result=summary(members)
        result.update(frames=len(frames),false_positive_detections=sum(f['detected']-f['matched'] for f in frames),
            unmatched_gt=sum(f['gt']-f['matched'] for f in frames),
            all_members_frame_success_rate={str(t):sum(f['all_gt_success'][str(t)] for f in frames)/max(len(frames),1) for t in (1,3,5)},
            uncertainty={kind:{str(level):float(np.mean([r[key]<=z for r in matched])) if matched else None
                for level,z in [(68,1),(95,1.96)]} for kind,key in [('raw','z_raw'),('calibrated','z_calibrated')]})
        result['subgroups']={}
        for key in ('asset','distance_bin','box_scale_bin','aspect_bin'):
            buckets=defaultdict(list)
            for row in members:buckets[row[key]].append(row)
            result['subgroups'][key]={name:summary(rows) for name,rows in sorted(buckets.items())}
        result['group']=dict(center_error_m=stats([r['center_error'] for r in groups]),
            shape_covariance_frobenius_error_m2=stats([r['shape_covariance_frobenius_error_m2'] for r in groups]),
            relative_position_error_m=stats([v for r in groups for v in r['relative_position_errors']]),
            relative_velocity_error_m_s=stats([v for r in groups for v in r['relative_velocity_errors']]),
            group_velocity_error_m_s=stats([r['group_velocity_error'] for r in groups if r['group_velocity_error'] is not None]),
            reference='full GT population center/covariance; predicted group uses observed members only',
            velocity_reference='same physical interval as contributing observations; mixed-interval frames excluded from velocity metrics')
        rel=[r for r in self.relation if selected is None or r['episode'] in selected]
        result['relations']=dict(directed_edges=sum(r['edges'] for r in rel),velocity_valid_edges=sum(r['velocity_edges'] for r in rel),
            average_attention_entropy=sum(r['entropy'] for r in rel)/max(sum(r['nodes'] for r in rel),1))
        return result
