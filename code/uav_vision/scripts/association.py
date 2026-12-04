"""Causal image-space identities before independent single-frame localization."""
from pathlib import Path
import numpy as np
from .tracking import IdentityTracker, INITIAL_RADIUS_FACTOR
from .temporal_filter import configuration
from ..src.rvloc.group_joint.group.contracts import physical_time

METHOD='image_center_size_velocity_hungarian_v2'


def configuration_contract():
    config=configuration()
    return dict(method=METHOD,coordinate_frame='original RGB pixels',min_radius_px=config['min_radius_px'],
        radius_box_diagonals=config['radius_box_diagonals'],max_size_ratio=config['max_size_ratio'],
        initial_radius_factor=INITIAL_RADIUS_FACTOR,initial_radius_condition='one observation; no measured velocity',
        matching_cost_radius='original radius, without initial expansion',
        max_missed_frames=2,background_motion_compensation=False,depth_used=False,GT_used=False,
        direction='past_only',output_delay_frames=0)


def associate_episode(data,frames,episode,metadata):
    """Assign every detection an ID, using only boxes, scores and past images' boxes."""
    records=data['records'];grouped={frame['frame_idx']:[] for frame in frames}
    for i,row in enumerate(records):grouped[row['frame_index']].append(i)
    tracker=IdentityTracker(configuration());result=[None]*len(records);previous_time=None
    for frame in frames:
        fid=frame['frame_idx'];time=physical_time(fid,metadata)
        if previous_time is not None and time<=previous_time:raise ValueError('Non-increasing observation time')
        previous_time=time;indices=grouped[fid]
        rows=[dict(bbox_xyxy=records[i]['bbox_xyxy'],detection_score=records[i]['score']) for i in indices]
        source=Path(episode)/'rgb'/f'frame_{fid:05d}.png'
        linked=tracker.update(rows,fid,str(source),np.eye(3),True)
        if len(linked)!=len(indices):raise ValueError('Association dropped a detection')
        for i,row in zip(indices,linked):
            previous=row['association']['previous_frame_index']
            result[i]=dict(track_id=row['track_id'],track_uid=row['track_uid'],track_label=row['track_label'],
                association_confidence=row['association']['confidence'],association_method=METHOD,
                association_status='new' if previous is None else 'matched',
                previous_observation_time_s=physical_time(previous,metadata) if previous is not None else None,
                association_cost=row['association']['cost'],association_cost_gap=row['association']['cost_gap'])
    if any(row is None for row in result):raise ValueError('Missing associated observation')
    return result


class SpatialHistory:
    """Compute 3-D velocities after IDs are fixed; localization never changes identity."""
    def __init__(self):self.observations={}

    def update(self,identities,positions,valid,time):
        velocity=np.zeros((len(identities),3));velocity_valid=np.zeros(len(identities),bool)
        for j,row in enumerate(identities):
            tid=row['track_id'];previous=self.observations.get(tid);start=row['previous_observation_time_s']
            if (start is not None and previous is not None and previous['valid'] and valid[j]
                    and abs(previous['time']-start)<1e-8 and time>start and row['association_confidence']>=.1):
                velocity[j]=(positions[j]-previous['position'])/(time-start)
                velocity_valid[j]=np.isfinite(velocity[j]).all()
            self.observations[tid]=dict(position=positions[j].copy(),valid=bool(valid[j]),time=time)
        return velocity,velocity_valid
