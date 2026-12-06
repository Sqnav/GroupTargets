"""Causal member IMM tracks and robust LOMO group-to-member motion priors."""
import copy
import numpy as np
from scipy.optimize import linear_sum_assignment
from .motion import IMMFilter
from .state import covariance_matrix,group_and_lomo,serializable


DEFAULTS=dict(max_missing_s=5.,association_mahalanobis2=16.27,association_max_distance_m=15.,
    identity_gate_multiplier=1.5,minimum_confidence=.05,reliability_decay_s=3.,group_huber_scale_m=5.,
    shared_camera_error_floor_m=.5,minimum_group_members=1,peer_motion_prior_weight=.25,
    peer_prior_covariance_m2_per_s2=1.,max_peer_acceleration_m_s2=3.,enable_peer_motion_prior=True,motion={})


def validated_config(config=None):
    value={**DEFAULTS,**({} if config is None else config)}
    # Allow workflow configuration sections to carry reporting options, but
    # validate every parameter that affects the estimator.
    for key in ('max_missing_s','association_mahalanobis2','association_max_distance_m','identity_gate_multiplier',
                'reliability_decay_s','group_huber_scale_m','max_peer_acceleration_m_s2'):
        if not np.isfinite(value[key]) or value[key]<=0:raise ValueError('Expected positive '+key)
    for key in ('shared_camera_error_floor_m','peer_prior_covariance_m2_per_s2'):
        if not np.isfinite(value[key]) or value[key]<0:raise ValueError('Expected nonnegative '+key)
    for key in ('minimum_confidence','peer_motion_prior_weight'):
        if not np.isfinite(value[key]) or not 0<=value[key]<=1:raise ValueError('Expected probability-range '+key)
    if type(value['minimum_group_members']) is not int or value['minimum_group_members']<1:raise ValueError('Invalid minimum_group_members')
    if not isinstance(value['enable_peer_motion_prior'],bool) or not isinstance(value['motion'],dict):raise ValueError('Invalid tracker motion configuration')
    return copy.deepcopy(value)


class HierarchicalTracker:
    """step consumes one current frame; forecast copies state before advancing."""
    def __init__(self,config=None):
        self.config=validated_config(config);self.reset()

    def reset(self,episode_id=None):
        self.episode_id=episode_id;self.frame_idx=None;self.time=None;self.tracks={};self.next_id=1;self.aliases={}

    def _observations(self,frame):
        observations=[];events=[];uids=set()
        for member in frame['members']:
            uid=member.get('track_uid');detection=member.get('detection_uid')
            if not isinstance(uid,str) or not uid:raise ValueError('A nonempty source track_uid is required')
            if uid in uids:raise ValueError('Duplicate source track UID in frame')
            uids.add(uid)
            if not member.get('localization_valid',False):
                events.append(dict(kind='invalid_observation',source_track_uid=uid,detection_uid=detection));continue
            confidence=float(member.get('confidence',0.))
            position=np.asarray(member.get('position_3d'),float)
            if not np.isfinite(confidence) or not 0<=confidence<=1 or confidence<self.config['minimum_confidence']:
                events.append(dict(kind='low_confidence_observation',source_track_uid=uid,detection_uid=detection));continue
            if position.shape!=(3,) or not np.isfinite(position).all():
                events.append(dict(kind='invalid_position',source_track_uid=uid,detection_uid=detection));continue
            covariance=covariance_matrix(member['position_covariance'])
            observations.append(dict(uid=uid,track_id=member.get('track_id'),detection_uid=detection,
                position=position,covariance=covariance,confidence=confidence,
                relation_context=copy.deepcopy(member.get('relation_context'))))
        # Initialization and matching ties do not depend on caller row order.
        return sorted(observations,key=lambda x:x['uid']),events

    def _cost(self,track,observation,identity=False):
        delta=observation['position']-track['filter'].x[:3]
        maximum=self.config['association_max_distance_m']*(self.config['identity_gate_multiplier'] if identity else 1.)
        if np.linalg.norm(delta)>maximum:return None
        covariance=covariance_matrix(track['filter'].P[:3,:3]+observation['covariance'])
        distance=float(delta@np.linalg.solve(covariance,delta))
        gate=self.config['association_mahalanobis2']*(self.config['identity_gate_multiplier'] if identity else 1.)
        return distance if distance<=gate else None

    def _retire(self,time,events):
        expired=[identifier for identifier,track in self.tracks.items() if time-track['last_observed_time']>self.config['max_missing_s']+1e-9]
        for identifier in expired:
            track=self.tracks.pop(identifier)
            events.append(dict(kind='expired',world_track_id=identifier,source_track_uid=track['source_track_uid']))
        self.aliases={key:value for key,value in self.aliases.items() if value in self.tracks}

    def _predict(self,time):
        dt=0. if self.time is None else time-self.time
        if dt<0:raise ValueError('Cannot predict backward in physical time')
        if dt:
            for track in self.tracks.values():
                track['filter'].predict(dt);track['observed']=False;track['detection_uid']=None
        return dt

    def _snapshot(self,time):
        result=[]
        for identifier,track in sorted(self.tracks.items()):
            model=track['filter'];x=np.asarray(model.x,float);cov=np.asarray(model.P,float)
            age=max(time-track['last_observed_time'],0.)
            reliability=float(track['confidence']*np.exp(-age/self.config['reliability_decay_s']))
            velocity_valid=bool(model.velocity_valid)
            result.append(dict(world_track_id=identifier,source_track_uid=track['source_track_uid'],source_track_id=track['source_track_id'],
                track_uid=track['source_track_uid'],track_id=track['source_track_id'],
                detection_uid=track['detection_uid'] if track['observed'] else None,last_detection_uid=track['last_detection_uid'],
                position_3d=x[:3].copy(),velocity=x[3:6].copy(),acceleration=x[6:9].copy(),
                position_covariance=cov[:3,:3].copy(),velocity_covariance=cov[3:6,3:6].copy(),acceleration_covariance=cov[6:9,6:9].copy(),
                velocity_valid=velocity_valid,acceleration_valid=bool(velocity_valid and track['observation_count']>=3),
                reliability=reliability,observed=track['observed'],missed_time_s=age,mode_probabilities=np.asarray(model.mode_probabilities).copy(),
                valid=bool(np.isfinite(x).all()),last_observed_time_s=track['last_observed_time'],
                observation_count=track['observation_count'],peer_motion_prior_applied=track.get('peer_motion_prior_applied',False)))
        return result

    def _peer_prior(self,time,dt):
        for track in self.tracks.values():track['peer_motion_prior_applied']=False
        if not self.config['enable_peer_motion_prior'] or not dt or not self.config['peer_motion_prior_weight']:return
        # Immutable snapshot prevents loop order from feeding one imputed member
        # into the next. Only currently observed peers can supply a new prior;
        # in open-loop forecasts no new peer pseudo-information is invented.
        snapshot=self._snapshot(time)
        for member in snapshot:
            if member['observed']:continue
            observed_peers=[peer for peer in snapshot if peer['world_track_id']!=member['world_track_id'] and peer['observed']]
            from .state import aggregate_group
            peer=aggregate_group(observed_peers,self.config)
            if not peer['valid'] or not peer['acceleration_valid']:continue
            weight=self.config['peer_motion_prior_weight']*peer['reliability']
            acceleration=np.asarray(peer['acceleration'])-member['acceleration']
            norm=float(np.linalg.norm(acceleration))
            if norm>self.config['max_peer_acceleration_m_s2']:
                acceleration*=self.config['max_peer_acceleration_m_s2']/norm
            delta_p=.5*weight*acceleration*dt**2;delta_v=weight*acceleration*dt
            uncertainty=covariance_matrix(peer['acceleration_covariance'])+np.eye(3)*self.config['peer_prior_covariance_m2_per_s2']
            gain=np.vstack([np.eye(3)*(.5*dt**2),np.eye(3)*dt,np.zeros((3,3))])
            extra=weight**2*gain@uncertainty@gain.T
            track=self.tracks[member['world_track_id']]
            track['filter'].shift_prediction(delta_p,delta_v,extra)
            track['peer_motion_prior_applied']=True

    def _state(self,time,events=(),forecast=False):
        members=self._snapshot(time);group,lomo=group_and_lomo(members,self.config)
        for member in members:
            peer=lomo[member['world_track_id']]
            member['lomo_state']=peer
            member['relative_position']=member['position_3d']-group['center'] if group['valid'] else None
            member['relative_velocity']=member['velocity']-group['velocity'] if group['velocity_valid'] and member['velocity_valid'] else None
            member['relative_velocity_valid']=bool(group['velocity_valid'] and member['velocity_valid'])
        return serializable(dict(episode_id=self.episode_id,frame_idx=self.frame_idx,physical_time_s=time,
            coordinate_frame='base_local',group=group,members=members,association_events=list(events),forecast=forecast,
            semantics=dict(causal=True,GT_used=False,mode_order=['CV','CA','CT'],group_to_member='LOMO observed-peer acceleration prior for missing members; covariance inflation, no pseudo-observation update',
                shared_camera_error_floor_m=self.config['shared_camera_error_floor_m'],
                reliability='engineering confidence with physical-time decay; not calibrated probability',
                initial_velocity='invalid until multiple time-separated observations',
                forecast='open-loop copied filter state; no future observations, new identities, or peer pseudo-measurements')))

    def step(self,frame):
        if frame.get('coordinate_frame')!='base_local':raise ValueError('World state requires base_local coordinates')
        episode=frame['episode_id'];fid=frame['frame_idx'];time=float(frame['physical_time_s'])
        if not isinstance(episode,str) or not episode:raise ValueError('Invalid episode ID')
        if isinstance(fid,bool) or not isinstance(fid,(int,np.integer)) or fid<0:raise ValueError('Invalid frame index')
        if not np.isfinite(time) or time<0:raise ValueError('Invalid physical time')
        if self.episode_id!=episode:self.reset(episode)
        if self.time is not None and (time<=self.time or fid<=self.frame_idx):raise ValueError('Frames and physical time must strictly increase within an episode')
        observations,events=self._observations(frame)
        self._retire(time,events);dt=self._predict(time)
        unmatched_tracks=set(self.tracks);unmatched_observations=set(range(len(observations)));assignments=[]
        for index,observation in enumerate(observations):
            identifier=self.aliases.get(observation['uid'])
            if identifier in unmatched_tracks:
                distance=self._cost(self.tracks[identifier],observation,identity=True)
                if distance is not None:
                    assignments.append((identifier,index,'source_id',distance));unmatched_tracks.remove(identifier);unmatched_observations.remove(index)
                else:events.append(dict(kind='source_id_gate_rejected',world_track_id=identifier,source_track_uid=observation['uid']))
        old=sorted(unmatched_tracks);new=sorted(unmatched_observations)
        if old and new:
            cost=np.full((len(old),len(new)),1e12)
            for i,identifier in enumerate(old):
                for j,index in enumerate(new):
                    distance=self._cost(self.tracks[identifier],observations[index])
                    if distance is not None:cost[i,j]=distance
            rows,columns=linear_sum_assignment(cost)
            for i,j in zip(rows,columns):
                if cost[i,j]>=1e12:continue
                identifier,index=old[i],new[j]
                assignments.append((identifier,index,'motion_hungarian',float(cost[i,j])))
                unmatched_tracks.remove(identifier);unmatched_observations.remove(index)
        for identifier,index,method,distance in assignments:
            observation=observations[index];track=self.tracks[identifier]
            previous_uid=track['source_track_uid'];missing=time-track['last_observed_time']
            track['filter'].update(observation['position'],observation['covariance'],dt_since_observation=missing)
            reappeared=bool(track.get('was_missing',False))
            track.update(source_track_uid=observation['uid'],source_track_id=observation['track_id'],
                detection_uid=observation['detection_uid'],last_detection_uid=observation['detection_uid'],
                last_observed_time=time,confidence=observation['confidence'],observed=True,was_missing=False,
                observation_count=track['observation_count']+1,relation_context=observation['relation_context'])
            self.aliases[observation['uid']]=identifier
            events.append(dict(kind='reappeared' if reappeared else 'associated',world_track_id=identifier,
                source_track_uid=observation['uid'],previous_source_track_uid=previous_uid,method=method,
                source_id_changed=previous_uid!=observation['uid'],innovation_mahalanobis2=distance))
        for index in sorted(unmatched_observations,key=lambda j:observations[j]['uid']):
            observation=observations[index];identifier=self.next_id;self.next_id+=1
            self.tracks[identifier]=dict(filter=IMMFilter(observation['position'],observation['covariance'],self.config['motion']),
                source_track_uid=observation['uid'],source_track_id=observation['track_id'],detection_uid=observation['detection_uid'],
                last_detection_uid=observation['detection_uid'],last_observed_time=time,confidence=observation['confidence'],
                observed=True,was_missing=False,observation_count=1,relation_context=observation['relation_context'])
            self.aliases[observation['uid']]=identifier
            events.append(dict(kind='created',world_track_id=identifier,source_track_uid=observation['uid']))
        for identifier in unmatched_tracks:
            track=self.tracks[identifier];track['was_missing']=True;track['observed']=False;track['detection_uid']=None
            events.append(dict(kind='missing',world_track_id=identifier,source_track_uid=track['source_track_uid'],missed_time_s=time-track['last_observed_time']))
        self._peer_prior(time,dt);self.time=time;self.frame_idx=int(fid)
        return self._state(time,events)

    def forecast(self,future_times):
        if self.time is None:raise ValueError('Forecast requires at least one observed frame')
        times=[float(t) for t in future_times]
        if any(not np.isfinite(t) or t<=self.time for t in times) or any(b<=a for a,b in zip(times,times[1:])):
            raise ValueError('Forecast times must strictly increase after current physical time')
        clone=copy.deepcopy(self);outputs=[];origin_time=self.time
        for time in times:
            clone._predict(time);clone.time=time
            # Forecast horizon does not retire origin tracks: expose age and
            # exceeded retention separately, while live step() enforces TTL.
            for track in clone.tracks.values():track['peer_motion_prior_applied']=False
            state=clone._state(time,forecast=True)
            state.update(forecast_origin_time_s=origin_time,forecast_horizon_s=time-origin_time,forecast_mode='open_loop_preserve_origin_tracks')
            for member in state['members']:
                member['beyond_live_retention']=member['missed_time_s']>self.config['max_missing_s']
            outputs.append(state)
        return outputs
