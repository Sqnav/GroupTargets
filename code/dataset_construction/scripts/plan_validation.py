"""Validate frame-indexed trajectories without importing AirSim or opening RPC."""
import math
import copy
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

OBSERVER_DETECTABILITY_VERSION = 'observer_fft_physical_match_v1'
MOTION_POLICY_VERSION = 'dataset_motion_v2'
CLEAR_APPROACH_VERSION = 'clear_approach_v3'
UNOCCLUDED_APPROACH_VERSION = 'clear_approach_v4'
CLEAR_APPROACH_VERSIONS = (CLEAR_APPROACH_VERSION, UNOCCLUDED_APPROACH_VERSION)
EXPERT_FOLLOW_VERSION = 'expert_follow_v1'
FIXED_TRACK_MODE = 'synchronized_fixed_speed_track_v1'


def is_fixed_speed_track(metadata):
    return (is_expert_follow(metadata) and
        motion_parameters(metadata)['expert_follow_policy'].get('trajectory_mode')==FIXED_TRACK_MODE)


def is_expert_follow(metadata):
    policies=[metadata.get('motion_policy'),metadata.get('scenario_spec',{}).get('motion_policy'),
              metadata.get('planner_metadata',{}).get('motion_policy')]
    return any(isinstance(p,dict) and p.get('version')==EXPERT_FOLLOW_VERSION for p in policies)


def default_expert_follow_policy():
    """Explicit engineering defaults, not a flight-dynamics or expert-optimality claim."""
    return dict(enabled=True,version=EXPERT_FOLLOW_VERSION,observer_max_speed_m_s=3.,target_speed_m_s=2.5,
        max_acceleration_m_s2=.75,max_yaw_rate_deg_s=10.,position_gain_s_inv=.45,
        track_frames_bounds=[20,30],minimum_total_frames=30,maximum_frames=60,
        follow_band_fraction=[.25,.5],hysteresis_fraction=.1,stable_entry_frames=3,
        relative_speed_tolerance_m_s=.35,center_tolerance_fraction=.12,camera_forward_offset_m=.46,
        action_space='body_delta_xyz_yaw_deg',initial_height_offset_bounds_m=[-1.,1.],
        initial_yaw_error_bounds_deg=[-5.,5.])


def expert_follow_policy(value):
    raw=value.get('expert_follow_policy',value.get('expert_follow',value))
    defaults=default_expert_follow_policy()
    if not isinstance(raw,dict) or set(raw)-set(defaults)-{'trajectory_mode'}:raise ValueError('Unknown expert-follow policy fields')
    result=dict(defaults,**copy.deepcopy(raw))
    fixed=result.get('trajectory_mode')==FIXED_TRACK_MODE
    if 'trajectory_mode' in result and not fixed:raise ValueError('Unknown trajectory mode')
    if result['enabled'] is not True or result['version']!=EXPERT_FOLLOW_VERSION:
        raise ValueError('Enabled explicit expert-follow policy required')
    if result['action_space']!='body_delta_xyz_yaw_deg' or result['camera_forward_offset_m']!=.46:
        raise ValueError('Expert follower requires recorded 4D actions and the fixed 0.46m camera mount')
    for key in ('observer_max_speed_m_s','target_speed_m_s','max_acceleration_m_s2','max_yaw_rate_deg_s',
            'position_gain_s_inv','relative_speed_tolerance_m_s','center_tolerance_fraction','hysteresis_fraction'):
        if type(result[key]) not in (int,float) or not np.isfinite(result[key]) or result[key]<=0:
            raise ValueError('Invalid expert-follow '+key)
    if ((not fixed and result['observer_max_speed_m_s']<=result['target_speed_m_s'])
            or (fixed and result['observer_max_speed_m_s']!=result['target_speed_m_s'])
            or result['max_yaw_rate_deg_s']>30.):
        raise ValueError('Follower needs closing-speed reserve and yaw increments <=30deg')
    for key in ('minimum_total_frames','maximum_frames','stable_entry_frames'):
        if type(result[key]) is not int or result[key]<1:raise ValueError('Invalid expert-follow '+key)
    bounds=result['track_frames_bounds'];band=result['follow_band_fraction']
    if (not isinstance(bounds,list) or len(bounds)!=2 or any(type(v) is not int for v in bounds)
            or not 2<=bounds[0]<=bounds[1]<=result['maximum_frames']
            or (not fixed and bounds[1]==result['maximum_frames'])
            or (fixed and bounds!=[result['minimum_total_frames'],result['maximum_frames']])
            or not bounds[0]<=result['minimum_total_frames']<=result['maximum_frames']):
        raise ValueError('Invalid expert-follow duration bounds')
    if (not isinstance(band,list) or len(band)!=2 or not np.isfinite(band).all()
            or not 0<band[0]<band[1]<1 or not 0<result['hysteresis_fraction']<min(band[0],1-band[1])):
        raise ValueError('Follow band and hysteresis must stay inside the visible distance interval')
    for key,limit in (('initial_height_offset_bounds_m',5.),('initial_yaw_error_bounds_deg',15.)):
        bounds=result[key]
        if (not isinstance(bounds,list) or len(bounds)!=2 or not np.isfinite(bounds).all()
                or not -limit<=bounds[0]<=bounds[1]<=limit):
            raise ValueError('Invalid expert initial-state perturbation '+key)
    return result


def _validate_expert_motion(result):
    settings=expert_follow_policy(result['expert_follow_policy'])
    fixed=settings.get('trajectory_mode')==FIXED_TRACK_MODE
    if (result.get('frame_interval_s')!=1. or result.get('target_step_m')!=settings['target_speed_m_s']
            or result.get('navigation_step_m')!=settings['observer_max_speed_m_s']
            or result.get('tracking_step_m')!=settings['observer_max_speed_m_s']
            or result.get('observer_step_policy')!=('fixed_speed_norm' if fixed else 'variable_bounded_by_maximum')
            or result.get('training_phases')!=(['track'] if fixed else ['approach','track'])
            or result.get('following_camera_distance_m') is not None
            or result.get('following_body_distance_m') is not None
            or result.get('minimum_frames')!=settings['minimum_total_frames']
            or result.get('maximum_frames')!=settings['maximum_frames']):
        raise ValueError('Expert motion requires variable bounded observer displacement and fixed 1s target steps')
    return result


def is_clear_approach(metadata):
    policies=[metadata.get('motion_policy'),metadata.get('scenario_spec',{}).get('motion_policy'),
              metadata.get('planner_metadata',{}).get('motion_policy')]
    return any(isinstance(p,dict) and p.get('version') in CLEAR_APPROACH_VERSIONS for p in policies)


def is_unoccluded_approach(metadata):
    policies=[metadata.get('motion_policy'),metadata.get('scenario_spec',{}).get('motion_policy'),
              metadata.get('planner_metadata',{}).get('motion_policy')]
    return any(isinstance(p,dict) and p.get('version') in (UNOCCLUDED_APPROACH_VERSION,EXPERT_FOLLOW_VERSION) for p in policies)


def capture_requires_depth(metadata):
    """Only explicit v8 RGB/segmentation captures may omit depth artifacts."""
    if is_unoccluded_approach(metadata) or metadata.get('schema_version') in ('city10_group_clear_approach_v8_frame_png','city10_group_expert_follow_v9_frame_png'):
        expected_schema='city10_group_expert_follow_v9_frame_png' if is_expert_follow(metadata) else 'city10_group_clear_approach_v8_frame_png'
        if (metadata.get('schema_version')!=expected_schema
                or metadata.get('capture_modalities')!=['rgb','segmentation']
                or metadata.get('depth_saved') is not False or metadata.get('depth_required') is not False):
            raise ValueError('v8 requires explicit RGB/segmentation-only capture without depth')
        if any(key.startswith('depth_') and key not in ('depth_saved','depth_required') for key in metadata):
            raise ValueError('RGB-only capture cannot declare a depth encoding')
        return False
    if metadata.get('depth_saved') is False or metadata.get('depth_required') is False:
        raise ValueError('Legacy capture contracts still require their recorded depth')
    return True


def quaternion_distance_deg(first,second):
    """Sign-invariant full-attitude distance; no Euler-angle approximation."""
    a=np.asarray(first,float);b=np.asarray(second,float)
    if (a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all()
            or abs(np.linalg.norm(a)-1)>2e-3 or abs(np.linalg.norm(b)-1)>2e-3):
        raise ValueError('Finite normalized wxyz attitudes required')
    cosine=abs(float(np.dot(a/np.linalg.norm(a),b/np.linalg.norm(b))))
    return float(2*np.degrees(np.arccos(np.clip(cosine,0.,1.))))


def _validate_clear_motion(result):
    for key in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s'):
        if type(result.get(key)) not in (int,float) or not np.isfinite(result[key]) or result[key]<=0:
            raise ValueError('Invalid clear-approach motion '+key)
    if (result['navigation_step_m']<=result['target_step_m'] or
            result['navigation_step_m']!=result['tracking_step_m'] or result['frame_interval_s']!=1.):
        raise ValueError('Clear approach requires one constant observer step faster than targets and 1s frames')
    if result.get('following_camera_distance_m') is not None or result.get('following_body_distance_m') is not None:
        raise ValueError('Clear approach cannot impose a constant following distance')
    return result


@lru_cache(maxsize=1)
def _dataset_configuration():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text())


def motion_parameters(metadata=None,*,dataset_config=None):
    """Current sampling defaults, or immutable per-episode/legacy parameters.

    Passing metadata never consults current defaults. Historical unmarked data
    retains its explicit values and the original 100..200m, 10/5/5 specification.
    """
    if metadata is None:
        config=_dataset_configuration() if dataset_config is None else dataset_config
        if config.get('motion_policy',{}).get('version')==EXPERT_FOLLOW_VERSION:
            return _validate_expert_motion(copy.deepcopy(config['motion_policy']))
        if config.get('motion_policy',{}).get('version') in CLEAR_APPROACH_VERSIONS:
            return _validate_clear_motion(copy.deepcopy(config['motion_policy']))
        initial=config['initial_distance_distribution_m'];length=config['tracking_path_length_distribution_m']
        follow=config['following_camera_distance_distribution_m']
        result=dict(version=MOTION_POLICY_VERSION,navigation_step_m=float(config['navigation_step_m']),
            tracking_step_m=float(config['tracking_step_m']),target_step_m=float(config['target_step_m']),
            frame_interval_s=float(config.get('frame_interval_s',1.)),
            initial_distance_bounds_m=[float(initial['low']),float(initial['high'])],
            initial_distance_reference='observer_body_to_group_center',
            tracking_path_length_values_m=[float(v) for v in length['values']],
            tracking_path_length_sampling_step_m=float(length['step']),
            following_camera_distance_bounds_m=[float(follow['low']),float(follow['high'])],
            following_camera_distance_m=None,following_body_distance_m=None,
            following_distance_policy=config.get('following_camera_distance_policy','visibility_constrained_per_episode_fixed_camera_to_group_center'))
    else:
        candidates=[metadata.get('motion_policy'),metadata.get('scenario_spec',{}).get('motion_policy'),
            metadata.get('planner_metadata',{}).get('motion_policy')]
        present=[v for v in candidates if v is not None]
        if present and any(v!=present[0] for v in present):raise ValueError('Frozen motion policies differ')
        if present:result=copy.deepcopy(present[0])
        else:
            camera=float(metadata.get('following_camera_distance_m',20.))
            result=dict(version='legacy_distance_driven_v1',navigation_step_m=float(metadata.get('navigation_step_m',10.)),
                tracking_step_m=float(metadata.get('tracking_step_m',5.)),target_step_m=float(metadata.get('target_step_m',5.)),
                frame_interval_s=float(metadata.get('frame_interval_s',1.)),initial_distance_bounds_m=[100.,200.],
                initial_distance_reference='observer_body_to_group_center',tracking_path_length_values_m=[float(v) for v in range(100,201,5)],
                tracking_path_length_sampling_step_m=5.,following_camera_distance_bounds_m=[camera,camera],
                following_camera_distance_m=camera,following_body_distance_m=camera+.46,
                following_distance_policy='legacy_fixed_camera_to_group_center')
        for key in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s','following_camera_distance_m','following_body_distance_m'):
            if (key in metadata and metadata[key] is not None and
                    (result.get(key) is None or not math.isclose(float(metadata[key]),float(result[key]),abs_tol=1e-9))):
                raise ValueError('Motion metadata differs from its frozen policy: '+key)
    if result.get('version')==EXPERT_FOLLOW_VERSION:return _validate_expert_motion(result)
    if result.get('version') in CLEAR_APPROACH_VERSIONS:return _validate_clear_motion(result)
    if result.get('version') not in (MOTION_POLICY_VERSION,'legacy_distance_driven_v1'):raise ValueError('Unknown motion policy')
    for key in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s'):
        if not np.isfinite(result[key]) or result[key]<=0:raise ValueError('Invalid frozen movement '+key)
    if (result['navigation_step_m']<=result['target_step_m'] or
            not math.isclose(result['tracking_step_m'],result['target_step_m'],abs_tol=1e-10)):
        raise ValueError('Exact pursuit needs navigation faster than targets and equal tracking/target steps')
    if metadata is not None:
        camera=result['following_camera_distance_m'];body=result['following_body_distance_m']
        if (camera is None or body is None or not np.isfinite([camera,body]).all()
                or not result['following_camera_distance_bounds_m'][0]<=camera<=result['following_camera_distance_bounds_m'][1]
                or abs(body-camera-.46)>1e-9):raise ValueError('Invalid frozen following distance')
        effective=result.get('following_camera_effective_bounds_m',result['following_camera_distance_bounds_m'])
        if not effective[0]<=camera<=effective[1]:raise ValueError('Frozen following distance lies outside its visibility-conditioned sampling interval')
    return result


def frozen_movement_policy(metadata):
    return motion_parameters(metadata)


def observer_detectability_policy(config):
    """Freeze geometry/time beside FFT settings; separation scores never gate."""
    raw=config.get('observer_detectability')
    if raw is None:return None
    if not isinstance(raw,dict) or type(raw.get('enabled',False)) is not bool:
        raise ValueError('Invalid observer_detectability policy')
    if not raw.get('enabled',False):return None
    result=dict(raw)
    if type(result.get('required',True)) is not bool:
        raise ValueError('observer_detectability.required must be boolean')
    if result.get('required',True) is False and result.get('mode')!='diagnostic_all_frames':
        raise ValueError('Optional observer detection requires explicit diagnostic_all_frames mode')
    result.setdefault('version',OBSERVER_DETECTABILITY_VERSION)
    if result['version']!=OBSERVER_DETECTABILITY_VERSION:raise ValueError('Unknown observer detectability policy')
    for key in ('require_single_fixed_station','require_forward_observer','require_unambiguous_observer_range'):
        result.setdefault(key,True)
        if result[key] is not True:raise ValueError('Observer detectability requires '+key)
    result.setdefault('planning_margin_m',.05)
    if (type(result['planning_margin_m']) not in (int,float) or
            not np.isfinite(result['planning_margin_m']) or not 0<=result['planning_margin_m']<=1):
        raise ValueError('Invalid observer detectability planning margin')
    geometry=dict(result.get('geometry',{}))
    geometry.setdefault('version','observer_body_cpi_geometry_v1')
    geometry.setdefault('position_reference','observer_body_origin')
    geometry.setdefault('risk_frame_count',3)
    if 'require_group_whole_cpi' in geometry and type(geometry['require_group_whole_cpi']) is not bool:
        raise ValueError('require_group_whole_cpi must be boolean')
    if geometry['version']!='observer_body_cpi_geometry_v1' or geometry['position_reference']!='observer_body_origin':
        raise ValueError('Invalid observer detectability geometry contract')
    if type(geometry['risk_frame_count']) is not int or not 1<=geometry['risk_frame_count']<=16:
        raise ValueError('Invalid risk-frame count')
    frozen=dict(geometry.get('rf_instrument',{}))
    for key in ('carrier_hz','bandwidth_hz','pulse_interval_s','frame_interval_s','iq_shape'):
        if key in config:
            if key in frozen and frozen[key]!=config[key]:raise ValueError('Frozen observer geometry RF differs: '+key)
            frozen[key]=config[key]
    for key in ('carrier_hz','bandwidth_hz','pulse_interval_s','frame_interval_s'):
        value=frozen.get(key)
        if type(value) not in (int,float) or not np.isfinite(value) or value<=0:
            raise ValueError('Missing/invalid frozen observer geometry RF '+key)
    shape=frozen.get('iq_shape')
    if not isinstance(shape,list) or len(shape)!=4 or any(type(n) is not int or n<4 for n in shape):
        raise ValueError('Invalid frozen observer geometry IQ shape')
    if (shape[0]-1)*frozen['pulse_interval_s']>frozen['frame_interval_s']:
        raise ValueError('Observer CPI exceeds frame interval')
    geometry['rf_instrument']=frozen
    geometry['scope']='all_frames_and_all_CPI_pulses'
    geometry['risk_interpretation']='joint normalized R/circular-Doppler/array-yz direction-cosine proximity; ranking only'
    result['geometry']=geometry
    return result


def frozen_observer_detectability_policy(metadata):
    top=metadata.get('observer_detectability_policy')
    nested=metadata.get('planner_metadata',{}).get('observer_detectability_policy')
    if top is not None and nested is not None and top!=nested:raise ValueError('Capture/plan detectability policies differ')
    return observer_detectability_policy(dict(observer_detectability=top if top is not None else nested))


def _world_velocity(positions,dt):
    if len(positions)<2:return np.zeros_like(positions)
    velocity=np.diff(positions,axis=0)/dt
    return np.concatenate([velocity,velocity[-1:]],axis=0)


def observer_detectability_metrics(group,observer,station,settings,*,planning=False,check_ground=True,check_cpi=True):
    group=np.asarray(group,float);observer=np.asarray(observer,float)
    if group.ndim==2:group=group[None]
    if observer.ndim==1:observer=observer[None]
    if (group.ndim!=3 or group.shape[2]!=3 or observer.shape!=(len(group),3) or not group.shape[1]
            or not np.isfinite(group).all() or not np.isfinite(observer).all()):
        raise ValueError('Detectability geometry needs matching finite body/member positions')
    if station.get('handover') is not None:raise ValueError('Detectability requires one fixed station')
    site=np.asarray(station.get('position_ned_m'),float);heading=float(station.get('heading_deg',0.))
    if site.shape!=(3,) or not np.isfinite(site).all() or not np.isfinite(heading):raise ValueError('Invalid fixed station')
    if check_ground and (station.get('height_reference')!='local_ground' or station.get('height_agl_m')!=10.
            or not np.isfinite(station.get('ground_z_ned_m',np.nan))
            or abs(site[2]-(station['ground_z_ned_m']-10.))>1e-6):
        raise ValueError('Detectability requires a certified fixed ground-AGL10 station')
    rf=settings['geometry']['rf_instrument'];q,k,ny,nz=rf['iq_shape'];dt=rf['frame_interval_s']
    if check_cpi and len(observer)<2:raise ValueError('Whole-CPI checks require the complete multi-frame trajectory')
    ov=_world_velocity(observer,dt);gv=_world_velocity(group,dt)
    times=np.arange(q)*rf['pulse_interval_s'] if check_cpi else np.zeros(1)
    pulse=observer[:,None]+ov[:,None]*times[None,:,None]-site
    ranges=np.linalg.norm(pulse,axis=2);angle=math.radians(heading)
    forward=pulse@np.array([math.cos(angle),math.sin(angle),0.])
    maximum=299792458.*k/(2*rf['bandwidth_hz']);margin=settings['planning_margin_m'] if planning else 0.
    range_bad=np.any((ranges<=margin)|(ranges>=maximum-margin),axis=1)
    forward_bad=np.any(forward<=margin,axis=1);bad=range_bad|forward_bad
    group_cpi=None
    if settings['geometry'].get('require_group_whole_cpi',False):
        gpulse=group[:,:,None,:]+gv[:,:,None,:]*times[None,None,:,None]-site
        granges=np.linalg.norm(gpulse,axis=-1)
        gforward=gpulse@np.array([math.cos(angle),math.sin(angle),0.])
        group_bad=np.any((granges<=margin)|(granges>=maximum-margin)|(gforward<=margin),axis=(1,2))
        bad|=group_bad
        group_cpi=dict(group_whole_cpi_checked=bool(check_cpi),group_cpi_failed_frames=np.flatnonzero(group_bad).tolist(),
            min_group_cpi_range_m=float(granges.min()),max_group_cpi_range_m=float(granges.max()))
    gdelta=group-site;odelta=observer-site
    gr=np.linalg.norm(gdelta,axis=2);orr=np.linalg.norm(odelta,axis=1)
    if np.any(gr<=0) or np.any(orr<=0):raise ValueError('Zero-range position in detectability geometry')
    gu=gdelta/gr[:,:,None];ou=odelta/orr[:,None]
    wavelength=299792458./rf['carrier_hz'];gfd=-2*np.sum(gv*gu,axis=2)/wavelength
    ofd=-2*np.sum(ov*ou,axis=1)/wavelength;prf=1/rf['pulse_interval_s']
    dfd=np.abs((gfd-ofd[:,None]+prf/2)%prf-prf/2)
    basis=np.array([[math.cos(angle),-math.sin(angle),0.],[math.sin(angle),math.cos(angle),0.],[0.,0.,-1.]])
    gd=gu@basis;od=ou@basis;du=(gd[:,:,1:]-od[:,None,1:]+1.)%2.-1.
    dr=299792458./(2*rf['bandwidth_hz']);df=prf/q
    separation=np.sqrt(((gr-orr[:,None])/dr)**2+(dfd/df)**2+
        (du[:,:,0]/(2/ny))**2+(du[:,:,1]/(2/nz))**2)
    minimum=separation.min(axis=1);risk=1/(1+minimum**2)
    return dict(**(group_cpi or {}),passed=not bool(bad.any()),frames=len(group),whole_cpi_checked=bool(check_cpi),
        failed_frames=np.flatnonzero(bad).tolist(),observer_range_failed_frames=np.flatnonzero(range_bad).tolist(),
        observer_forward_failed_frames=np.flatnonzero(forward_bad).tolist(),
        min_observer_range_m=float(ranges.min()),max_observer_range_m=float(ranges.max()),min_observer_forward_m=float(forward.min()),
        unambiguous_range_m=float(maximum),minimum_member_range_gap_m=float(np.abs(gr-orr[:,None]).min()),
        per_frame_joint_separation=minimum.tolist(),per_frame_risk=risk.tolist(),
        risk_frame_order=np.argsort(-risk,kind='stable').tolist(),
        ranking_only=True,position_reference='observer_body_origin',
        interpretation='No single range, Doppler or angular separation threshold is an acceptance gate')


def observer_risk_frames(metrics,settings,tracking_start=None):
    result=list(metrics['risk_frame_order'][:settings['geometry']['risk_frame_count']])
    for frame in (0,metrics['frames']-1,tracking_start):
        if frame is not None and 0<=frame<metrics['frames'] and frame not in result:result.append(int(frame))
    return result


def validate_observer_detectability_geometry(group,observer,metadata,*,planning=False,check_cpi=True):
    settings=frozen_observer_detectability_policy(metadata)
    if settings is None:return None
    station=metadata.get('radar_station',metadata.get('planner_metadata',{}).get('radar_station'))
    if not isinstance(station,dict):raise ValueError('Detectability policy has no frozen station')
    result=observer_detectability_metrics(group,observer,station,settings,planning=planning,check_cpi=check_cpi)
    if not result['passed']:raise ValueError('Observer detectability physical geometry failed: '+str(result))
    return result


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def validate_observer_constraints(positions, yaw_rad, metadata, position_tolerance=1e-6, yaw_tolerance_deg=1e-6):
    positions = np.asarray(positions, dtype=float)
    yaw_rad = np.asarray(yaw_rad, dtype=float)
    limit = float(metadata.get("max_observer_yaw_step_deg", 30.))
    if not np.isfinite(limit) or not 0 < limit <= 30.:
        raise ValueError("Observer yaw limit must be in (0,30] degrees/frame")
    changes = np.abs(np.degrees(np.angle(np.exp(1j*np.diff(yaw_rad)))))
    if not np.isfinite(yaw_rad).all() or np.any(changes > limit+yaw_tolerance_deg):
        raise ValueError("Observer yaw change exceeds the per-frame limit")
    if "observer_initial_height_agl_m" in metadata:
        height = float(metadata["observer_initial_height_agl_m"])
        ground_z = float(metadata["observer_initial_ground_z_ned_m"])
        if is_clear_approach(metadata) or is_expert_follow(metadata):
            bounds=metadata.get('observer_initial_height_agl_bounds_m',
                motion_parameters(metadata).get('initial_height_agl_bounds_m',[15.,35.]))
            if len(bounds)!=2 or not np.isfinite(bounds).all() or not 0<bounds[0]<=height<=bounds[1]:
                raise ValueError('Observer initial height is outside the frozen clear-approach bounds')
        elif abs(height-10.) > 1e-8:
            raise ValueError("Legacy observer initial height must be 10m above local ground")
        if not np.isfinite([height,ground_z]).all():raise ValueError('Finite observer altitude and ground required')
        if abs(ground_z-positions[0, 2]-height) > position_tolerance:
            raise ValueError("Observer initial position disagrees with its recorded ground-relative altitude")


def validate_plan(plan):
    meta=plan["metadata"];frames=plan["frames"]
    if is_expert_follow(meta):return validate_expert_follow_plan(plan)
    from uav_assets import correction_from_metadata,motion_reference_positions
    correction=correction_from_metadata(meta)
    movement=motion_parameters(meta)
    spectral_policy=meta.get('range_separation_policy')
    if spectral_policy is not None:
        if not isinstance(spectral_policy,dict):
            raise ValueError('Invalid frozen range-separation policy')
        if 'validation_frame_limit' in spectral_policy:
            from generate_echoes_fast import range_validation_frame_count
            range_validation_frame_count(dict(range_separation=spectral_policy),len(frames))
    if not meta.get("direct_pose_required"):
        raise ValueError("This collector requires discrete pose plans")
    if "member_asset_ids" in meta:
        from uav_assets import resolve_asset_ids
        resolve_asset_ids(meta,scale=meta.get("target_scale_multiplier",3.))
    from formation_counts import validate_fixed_count
    validate_fixed_count(meta,meta.get("group_structure"),len(meta.get("member_ids",[])))
    from map_boundary import validate_trajectory
    motion_group=np.asarray([motion_reference_positions(meta,f,source='plans') for f in frames],dtype=float)
    boundary_plan=plan
    if correction is not None:
        boundary_plan=dict(plan,frames=[dict(frame,group_positions_ned=origins.tolist())
            for frame,origins in zip(frames,motion_group)])
    validate_trajectory(boundary_plan)
    start=int(meta["tracking_start_frame"])
    clear=is_clear_approach(meta)
    if clear:
        if start!=len(frames) or len(frames)<2:
            raise ValueError('Clear approach has no tracking tail; tracking_start_frame must equal frame count')
    elif start<1 or len(frames)<start+2:
        raise ValueError("Need navigation followed by at least two tracking observations")
    group=np.asarray([f["group_positions_ned"] for f in frames],dtype=float)
    observer=np.asarray([f["observer_reference_ned"] for f in frames],dtype=float)
    n=len(meta.get("member_ids",[]))
    if not 5<=n<=10 or group.shape!=(len(frames),n,3) or motion_group.shape!=group.shape or observer.shape!=(len(frames),3):
        raise ValueError("Expected 5-10 stable group members and one observer position per frame")
    if not np.isfinite(group).all() or not np.isfinite(observer).all():
        raise ValueError("Plan contains invalid coordinates")
    from formation_spacing import validate_nearest_neighbours
    validate_nearest_neighbours(meta,motion_group,tolerance=1e-6)
    validate_observer_constraints(observer, [f["observer_yaw_rad"] for f in frames], meta)
    steps=np.linalg.norm(np.diff(observer,axis=0),axis=1)
    expected=np.where(np.arange(len(frames)-1)<start,movement['navigation_step_m'],movement['tracking_step_m'])
    if not np.allclose(steps,expected,atol=1e-6,rtol=0):
        raise ValueError("Observer plan steps differ from the frozen movement policy")
    if not np.allclose(np.linalg.norm(np.diff(motion_group,axis=0),axis=2),movement['target_step_m'],atol=1e-6,rtol=0):
        raise ValueError("Target steps differ from the frozen movement policy")
    for i,f in enumerate(frames):
        if f.get("frame_idx")!=i:
            raise ValueError("Plan observations must have consecutive frame_idx; regenerate legacy time-based plans")
        if f["phase"]!=("approach" if i<start else "track"):
            raise ValueError("Plan phase does not match frame-based tracking boundary")
        if not np.isfinite([f["observer_yaw_rad"],f.get("target_yaw_rad",f["observer_yaw_rad"])]).all():
            raise ValueError(f"Nonfinite orientation at frame {i}")
        if "group_motion_direction_ned" in f:
            direction=np.asarray(f["group_motion_direction_ned"],dtype=float)
            if direction.shape!=(3,) or not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-12:
                raise ValueError(f"Invalid group motion direction at frame {i}")
    if clear:
        validate_clear_approach_geometry(group,observer,meta,frames,position_tolerance=1e-6)
    if "scenario_spec" in meta and not clear:
        centers=motion_group.mean(axis=1)
        initial=float(meta["initial_distance_m"])
        follow_distance=float(meta["following_camera_distance_m"])
        tracking_steps=int(meta["tracking_transition_count"])
        tracking_length=float(meta["tracking_path_length_m"])
        if not movement['initial_distance_bounds_m'][0]<=initial<=movement['initial_distance_bounds_m'][1]:
            raise ValueError("Initial observer body range differs from its frozen sampling interval")
        if tracking_length not in movement['tracking_path_length_values_m'] or abs(tracking_length-movement['tracking_step_m']*tracking_steps)>1e-8:
            raise ValueError("Tracking travel differs from its frozen path-length choices and steps")
        if len(frames)!=start+tracking_steps+1:
            raise ValueError("Frame count must be navigation actions + tracking actions + initial observation")
        if meta.get("planned_frame_count",len(frames))!=len(frames):
            raise ValueError("Planned frame count differs from distance-derived length")
        if abs(np.linalg.norm(observer[0]-centers[0])-initial)>1e-5:
            raise ValueError("Initial observer range does not match sampled distance")
        bearing=centers[0]-observer[0]
        if abs(wrap(frames[0]["observer_yaw_rad"]-math.atan2(bearing[1],bearing[0])))>1e-6:
            raise ValueError("Initial observer yaw must point at group centre")
        observer_travel=float(np.linalg.norm(np.diff(observer[start:],axis=0),axis=1).sum())
        target_travel=np.linalg.norm(np.diff(motion_group[start:],axis=0),axis=2).sum(axis=0)
        if abs(observer_travel-tracking_length)>1e-6 or not np.allclose(target_travel,tracking_length,rtol=0,atol=1e-6):
            raise ValueError("Tracking cumulative travel does not match the requested path length")
        for i in range(start,len(frames)):
            yaw=frames[i]["observer_yaw_rad"]
            camera=observer[i]+np.array([.46*math.cos(yaw),.46*math.sin(yaw),0.])
            if abs(np.linalg.norm(camera-centers[i])-follow_distance)>1e-5:
                raise ValueError("Following camera spacing differs from geometry-selected spacing")
            direction=np.asarray(frames[i].get("group_motion_direction_ned",
                centers[min(i+1,len(frames)-1)]-centers[max(i-1,0)]),dtype=float)
            direction/=np.linalg.norm(direction)
            cosine=float(np.dot(camera-centers[i],direction)/follow_distance)
            if cosine> -math.cos(math.radians(meta.get("tracking_max_behind_angle_deg",60.)))+1e-8:
                raise ValueError("Following camera must remain behind group motion")
    station=meta.get('radar_station',{})
    if 'handover' in station:
        from station_ground import validate_handover,station_for_frame
        handover=validate_handover(station,len(frames))
        frozen=meta.get('station_handover_policy')
        if (not isinstance(frozen,dict) or not frozen.get('enabled') or
            any(frozen.get(key)!=handover[key] for key in
                ('version','max_stations','min_segment_frames','overlap_frames'))):
            raise ValueError('Plan handover policy differs from its frozen schedule')
        for index,frame in enumerate(frames):
            if frame.get('station_id')!=station_for_frame(station,index,len(frames))['station_id']:
                raise ValueError('Plan frame station does not match the contiguous handover schedule')
    elif any('station_id' in frame for frame in frames):
        raise ValueError('Frame station identifiers require a frozen handover schedule')
    validate_observer_detectability_geometry(group,observer,meta,planning=True)
    validate_station_sampling_geometry(meta,frames)
    return start


def validate_station_sampling_geometry(metadata,frames):
    """Recheck the frozen coverage domain on planned or actually measured poses."""
    station=metadata.get('radar_station',metadata.get('planner_metadata',{}).get('radar_station',{}))
    settings=station.get('station_sampling_policy')
    if settings is None:return None
    if is_unoccluded_approach(metadata) and settings!=metadata.get('scenario_spec',{}).get('station_sampling_policy'):
        raise ValueError('Station coverage policy differs from frozen scene')
    for source in (metadata,metadata.get('planner_metadata',{})):
        if 'station_sampling_policy' in source and source['station_sampling_policy']!=settings:
            raise ValueError('Station coverage policies disagree between metadata scopes')
    if station.get('station_sampling',{}).get('policy')!=settings:
        raise ValueError('Station coverage receipt uses a different policy')
    from joint_station_search import station_sampling_metrics
    from group_visibility import camera_position_from_body
    group=[];observer=[];camera=[]
    for frame in frames:
        if 'group' in frame:
            group.append(frame['group']['positions_ned']);observer.append(frame['observer']['position_ned'])
            camera.append(frame['camera']['camera_position_ned'])
        else:
            group.append(frame['group_positions_ned']);observer.append(frame['observer_reference_ned'])
            camera.append(camera_position_from_body(frame['observer_reference_ned'],frame['observer_orientation_wxyz'],
                metadata.get('camera_offset_body_m',[.46,0.,0.])))
    assignment=metadata.get('sampling_assignment',metadata.get('scenario_spec',{}).get('sampling_assignment'))
    if assignment!=metadata.get('scenario_spec',{}).get('sampling_assignment'):
        raise ValueError('Station strata differ from frozen scenario assignment')
    frozen=station.get('station_sampling',{}).get('assignment',{})
    if assignment is None:
        assignment={k:frozen[k] for k in ('range_bin','view_bin','off_axis_bin')}
    elif any(assignment.get(k)!=frozen.get(k) for k in ('range_bin','view_bin','off_axis_bin')):
        raise ValueError('Station was selected for a different scene stratum')
    result=station_sampling_metrics(dict(positions=group,observer_positions=observer,camera_positions=camera,
        sampling_assignment=assignment),station,settings)
    if not result['passed']:
        raise ValueError('Frozen station geometry domain failed: '+','.join(result['failure_reasons']))
    return result


def validate_clear_approach_geometry(group,observer,metadata,frames,position_tolerance=.02):
    """Common independent checks for planned and measured clear approaches."""
    movement=motion_parameters(metadata)
    if movement['version']==EXPERT_FOLLOW_VERSION:
        return validate_expert_follow_geometry(group,observer,metadata,frames,position_tolerance)
    if movement['version'] not in CLEAR_APPROACH_VERSIONS:raise ValueError('Clear-approach policy required')
    unoccluded=movement['version']==UNOCCLUDED_APPROACH_VERSION
    group=np.asarray(group,float);observer=np.asarray(observer,float)
    if (len(frames)<2 or group.ndim!=3 or group.shape[0]!=len(frames) or group.shape[2]!=3
            or observer.shape!=(len(frames),3) or not np.isfinite(group).all() or not np.isfinite(observer).all()):
        raise ValueError('Finite complete current-frame geometry is required')
    if not movement.get('minimum_frames',3)<=len(frames)<=movement.get('maximum_frames',32):
        raise ValueError('Clear-approach frame count is outside its frozen route budget')
    if metadata.get('planned_frame_count')!=len(frames):
        raise ValueError('Clear-approach frame count differs from the complete planned route')
    spec=metadata.get('scenario_spec',{})
    if (metadata.get('group_size')!=group.shape[1] or spec.get('member_count')!=group.shape[1]
            or metadata.get('group_structure')!=spec.get('formation_type')):
        raise ValueError('Clear-approach membership differs from the frozen scenario')
    for key in ('formation_spacing_m','formation_spacing_bounds_m','formation_spacing_policy',
                'formation_geometry_version','formation_member_count_choices'):
        if metadata.get(key)!=spec.get(key):
            raise ValueError('Clear-approach formation differs from the frozen scenario: '+key)
    if metadata.get('tracking_start_frame')!=len(frames) or any(f.get('phase')!='approach' for f in frames):
        raise ValueError('Clear-approach frames must all be approach with no following tail')
    if metadata.get('training_phases')!=['approach'] or movement.get('training_phases')!=['approach']:
        raise ValueError('Clear-approach data must explicitly expose all approach frames to downstream consumers')
    for key in ('tracking_transition_count','tracking_path_length_m'):
        if metadata.get(key)!=0:raise ValueError('Clear approach requires '+key+'=0')
    if not unoccluded and float(metadata.get('min_target_bbox_size_px',metadata.get('minimum_target_bbox_size_px',0)))<10:
        raise ValueError('Clear approach requires an all-frame minimum target bbox short side >=10px')
    for key in ('min_target_bbox_size_px','min_target_visible_pixels'):
        value=float(metadata[key])
        if not np.isfinite(value) or value<=0 or value!=movement.get(key):
            raise ValueError('Clear-approach clarity limit disagrees with frozen motion policy: '+key)
    if metadata.get('clear_visibility_required_all_frames') is not True:
        raise ValueError('Clear approach must enforce clarity on every frame')
    centers=group.mean(axis=1)
    initial=float(metadata['initial_distance_m'])
    if abs(float(np.linalg.norm(observer[0]-centers[0]))-initial)>max(position_tolerance*2,1e-5):
        raise ValueError('Clear-approach initial distance disagrees with actual geometry')
    for positions,key in ((observer,'navigation_step_m'),(group,'target_step_m')):
        lengths=np.linalg.norm(np.diff(positions,axis=0),axis=-1)
        if not np.allclose(lengths,movement[key],atol=position_tolerance,rtol=0):
            raise ValueError('Clear-approach positions violate fixed '+key)
    if 'navigation_path_length_m' in metadata:
        expected=(len(frames)-1)*movement['navigation_step_m']
        if abs(float(metadata['navigation_path_length_m'])-expected)>1e-6:
            raise ValueError('Clear-approach path length must equal transitions times fixed step')
    camera=[]
    for frame,position in zip(frames,observer):
        if 'camera' in frame:
            camera.append(frame['camera']['camera_position_ned'])
        elif unoccluded:
            from group_visibility import camera_position_from_body
            camera.append(camera_position_from_body(position,frame['observer_orientation_wxyz'],
                metadata.get('camera_offset_body_m',[.46,0.,0.])))
        else:
            yaw=float(frame['observer_yaw_rad'])
            camera.append(position+np.array([.46*math.cos(yaw),.46*math.sin(yaw),0.]))
    distances=np.linalg.norm(np.asarray(camera)-centers,axis=1)
    near=float(metadata['camera_termination_distance_m'])
    if near!=movement.get('camera_termination_distance_m'):
        raise ValueError('Clear-approach near limit differs from the frozen motion policy')
    if not np.isfinite(near) or near<=0 or np.any(distances<near-position_tolerance*2):
        raise ValueError('Clear-approach frame crosses the frozen near-distance bound')
    if distances[0]-distances[-1]<=position_tolerance:
        raise ValueError('Clear-approach geometry must change distance instead of constant following')
    if unoccluded:
        validate_unoccluded_frames(metadata,frames,position_tolerance=position_tolerance)
    return dict(frames=len(frames),camera_distance_min_m=float(distances.min()),
                camera_distance_max_m=float(distances.max()),fixed_observer_step_m=movement['navigation_step_m'],
                clear_visibility_required_all_frames=True)


def validate_unoccluded_frames(metadata,frames,position_tolerance=1e-6):
    """Independently verify projected complete meshes at every saved pose."""
    from group_visibility import (validate_visibility_contract,evaluate_group_visibility,
        camera_position_from_body,quaternion_matrix,yaw_pitch_quaternion,look_at_orientation)
    reference=metadata['target_reference'];policy=metadata['visibility_policy']
    validate_visibility_contract(reference,metadata['visibility_geometry_contract'])
    if (policy.get('minimum_projection_gap_px',0)<=0 or
            metadata.get('scene_family_id')!=metadata.get('scenario_spec',{}).get('scene_family_id')
            or not isinstance(metadata.get('scene_family_id'),str) or not metadata['scene_family_id']):
        raise ValueError('Unoccluded geometry requires a positive projection gap and frozen scene family')
    if (metadata.get('dataset_split_policy')!='scene_family_70_15_15_v1' or
            metadata.get('training_sampling_policy')!='uniform_episode_v1'):
        raise ValueError('Unoccluded data requires scene-family splits and uniform-episode training')
    if metadata.get('scenario_spec',{}).get('visibility_policy')!=policy:
        raise ValueError('Visibility policy differs from frozen scenario')
    spec=metadata['scenario_spec']
    calibration=metadata.get('clarity_calibration',{})
    prediction=policy.get('rendered_size_prediction')
    if calibration.get('version')=='asset_rendered_size_lower_envelope_v1':
        expected=dict(version=calibration['version'],asset_id=reference['asset_id'],
            coefficients=calibration['assets'][reference['asset_id']],
            evidence_sha256=calibration['evidence_section_canonical_sha256'],
            min_target_visible_pixels=int(metadata['min_target_visible_pixels']),
            actual_render_validation_required=True)
        if prediction!=expected:
            raise ValueError('Rendered-size planning coefficients differ from frozen calibration')
    elif prediction is not None:
        raise ValueError('Rendered-size prediction lacks its calibration provenance')
    image_contract=dict(capture_modalities=['rgb','segmentation'],saved_image_modalities=['rgb'],
        depth_saved=False,depth_required=False,target_position_reference='non_blade_mesh_aabb_v1')
    for key,expected in image_contract.items():
        for source in (metadata,spec):
            value=source.get(key,expected)
            if (value is not expected if isinstance(expected,bool) else value!=expected):
                raise ValueError('Unoccluded scene image/center contract differs: '+key)
    for key in ('formation_axis_scales','visibility_geometry_contract','clarity_calibration',
                'dataset_split_policy','training_sampling_policy'):
        if metadata.get(key)!=spec.get(key):
            raise ValueError('Unoccluded plan differs from frozen scene: '+key)
    bounds=np.asarray(spec.get('formation_axis_scale_bounds',[.85,1.15]),float)
    scales=np.asarray(spec['formation_axis_scales'],float)
    if (bounds.shape!=(2,) or not np.isfinite(bounds).all() or not .85<=bounds[0]<=bounds[1]<=1.15
            or metadata.get('formation_axis_scale_bounds',[.85,1.15])!=bounds.tolist()
            or np.any(scales<bounds[0]) or np.any(scales>bounds[1])):
        raise ValueError('Formation deformation lies outside frozen sampling bounds')
    if (policy.get('version')!='full_render_mesh_projected_hulls_v1'
            or any(policy.get(key) is not True for key in ('all_saved_frames_required',
                'group_occlusion_free_required','includes_original_blades'))):
        raise ValueError('Complete-mesh visibility must cover all members and saved frames')
    from group_planner import formation
    offsets,_=formation(spec,spec['formation_azimuth_rad'])
    expected_offsets=np.asarray(offsets)*np.array([1.,-1.,-1.])
    width=int(metadata.get('image_width',metadata.get('resolution',[1280,720])[0]))
    height=int(metadata.get('image_height',metadata.get('resolution',[1280,720])[1]))
    hfov=float(metadata.get('reported_camera_fov_deg',metadata.get('hfov_deg',90.)))
    previous=None;results=[]
    for index,frame in enumerate(frames):
        captured='group' in frame
        group=np.asarray(frame['group']['positions_ned'] if captured else frame['group_positions_ned'],float)
        if (group.shape!=expected_offsets.shape or
                np.linalg.norm(group-group.mean(axis=0)-expected_offsets,axis=1).max()>max(2*position_tolerance,1e-5)):
            raise ValueError('Member positions differ from the frozen formation and axis deformation')
        position=np.asarray(frame['observer']['position_ned'] if captured else frame['observer_reference_ned'],float)
        q=np.asarray(frame['observer']['orientation_wxyz'] if captured else frame['observer_orientation_wxyz'],float)
        rotation=quaternion_matrix(q/np.linalg.norm(q))
        quaternion_distance_deg(q,q)
        if is_expert_follow(metadata):
            from observer_view import validate_fixed_attitude,fixed_pitch
            validate_fixed_attitude(spec,q/np.linalg.norm(q))
            if not captured and abs(float(frame.get('observer_pitch_rad',0.))-fixed_pitch(spec))>1e-8:
                raise ValueError('4D expert planned pitch must match its episode-constant pitch')
        else:
            _,expected_pitch,expected_q=look_at_orientation(position,group.mean(axis=0))
            if quaternion_distance_deg(q,expected_q)>.05:
                raise ValueError('Observer attitude must aim the rigid mounted camera at the group center')
            if not captured and abs(float(frame['observer_pitch_rad'])-expected_pitch)>1e-6:
                raise ValueError('Planned pitch differs from full look-at attitude')
        yaw=float(frame['observer']['yaw_deg'])*np.pi/180 if captured else float(frame['observer_yaw_rad'])
        if abs(np.degrees(wrap(yaw-math.atan2(rotation[1,0],rotation[0,0]))))>.05:
            raise ValueError('Observer yaw disagrees with full attitude at frame '+str(index))
        if previous is not None and quaternion_distance_deg(previous,q)>float(metadata.get('max_observer_attitude_step_deg',30.))+.05:
            raise ValueError('Observer full-attitude change exceeds frozen frame limit')
        previous=q
        expected_camera=camera_position_from_body(position,q/np.linalg.norm(q),metadata.get('camera_offset_body_m',[.46,0.,0.]))
        if captured:
            cam=frame['camera'];origin=np.asarray(cam['camera_position_ned'],float);cq=np.asarray(cam['camera_orientation_wxyz'],float)
            if np.linalg.norm(origin-expected_camera)>.03 or quaternion_distance_deg(cq,q)>.1:
                raise ValueError('Rendered camera differs from frozen mount/full observer attitude')
            orientations=frame['group']['orientations_wxyz']
        else:
            origin=expected_camera;cq=q
            orientations=np.tile(yaw_pitch_quaternion(float(frame['target_yaw_rad'])),(len(group),1))
        from observer_view import validate_view
        validate_view(spec,origin,cq/np.linalg.norm(cq),group,tolerance_m=position_tolerance)
        value=evaluate_group_visibility(origin,cq/np.linalg.norm(cq),group,orientations,reference,
            width=width,height=height,hfov_deg=hfov,policy=policy)
        if not value['accepted']:
            raise ValueError('Full-mesh visibility failed at frame %d: %s'%(index,value['failure']))
        results.append(value)
    return results



def _expert_value(metadata,key):
    direct=metadata.get(key)
    inherited=metadata.get('planner_metadata',{}).get(key)
    if direct is not None and inherited is not None and direct!=inherited:
        raise ValueError('Expert capture and plan metadata disagree: '+key)
    value=direct if direct is not None else inherited
    if value is None:raise ValueError('Missing expert-follow '+key)
    return value


def validate_expert_follow_geometry(group,observer,metadata,frames,position_tolerance=.02):
    """Independent physical/task checks on planned or actual expert trajectories."""
    movement=motion_parameters(metadata)
    if movement.get('version')!=EXPERT_FOLLOW_VERSION:raise ValueError('Expert-follow motion required')
    settings=expert_follow_policy(movement['expert_follow_policy'])
    fixed=settings.get('trajectory_mode')==FIXED_TRACK_MODE
    if _expert_value(metadata,'expert_follow_policy')!=settings:
        raise ValueError('Expert policy differs from the frozen motion policy')
    spec=metadata.get('scenario_spec',metadata.get('planner_metadata',{}).get('scenario_spec',{}))
    if spec.get('expert_follow_policy')!=settings or spec.get('motion_policy')!=movement:
        raise ValueError('Expert policy differs from frozen scenario')
    goal=_expert_value(metadata,'expert_goal')
    band=np.asarray(goal.get('camera_distance_band_m'),float);outer=np.asarray(goal.get('outer_camera_distance_band_m'),float)
    reference=float(goal.get('reference_camera_distance_m',float('nan')))
    axis=np.asarray(goal.get('relative_axis_planner'),float)
    if (band.shape!=(2,) or outer.shape!=(2,) or axis.shape!=(3,) or not np.isfinite([*band,*outer,*axis,reference]).all()
            or not 0<outer[0]<band[0]<reference<band[1]<outer[1] or abs(np.linalg.norm(axis)-1)>1e-8
            or goal.get('condition_required') is not True or goal.get('action_space')!=settings['action_space']):
        raise ValueError('Finite explicit expert distance-band goal required')
    near=float(metadata.get('camera_termination_distance_m',movement['camera_termination_distance_m']))
    far=float(metadata.get('maximum_clear_camera_distance_m',movement['maximum_clear_camera_distance_m']))
    expected_band=near+(far-near)*np.asarray(settings['follow_band_fraction'])
    expected_outer=expected_band+np.array([-1,1])*(far-near)*settings['hysteresis_fraction']
    from observer_view import relative_axis,fixed_pitch,validate_fixed_attitude,view_policy
    upward=view_policy(spec)
    if upward and (_expert_value(metadata,'observer_view_policy')!=upward
            or _expert_value(metadata,'observer_fixed_pitch_deg')!=spec['observer_fixed_pitch_deg']):
        raise ValueError('Look-up metadata differs from the frozen scenario')
    expected_axis=relative_axis(spec)
    if abs(float(goal.get('observer_fixed_pitch_rad',0.))-fixed_pitch(spec))>1e-8:
        raise ValueError('Expert goal camera pitch differs from the frozen scenario')
    if not np.allclose(axis,expected_axis,atol=1e-8) or abs(reference-float(band.mean()))>1e-8:
        raise ValueError('Expert goal reference axis/setpoint differs from the frozen scenario')
    if not np.allclose(band,expected_band,atol=1e-8) or not np.allclose(outer,expected_outer,atol=1e-8):
        raise ValueError('Expert goal differs from the frozen visible interval and fractions')
    group=np.asarray(group,float);observer=np.asarray(observer,float)
    if (group.ndim!=3 or group.shape[0]!=len(frames) or group.shape[2]!=3 or observer.shape!=(len(frames),3)
            or not np.isfinite(group).all() or not np.isfinite(observer).all()):
        raise ValueError('Complete finite expert geometry required')
    if not movement['minimum_frames']<=len(frames)<=movement['maximum_frames']:
        raise ValueError('Expert duration outside frozen bounds')
    start=int(metadata['tracking_start_frame'])
    if (start!=0 if fixed else not 1<=start<len(frames)-1):raise ValueError('Invalid tracking start for trajectory mode')
    if metadata.get('training_phases')!=(['track'] if fixed else ['approach','track']):
        raise ValueError('Expert consumers must expose both approach and track')
    center=group.mean(1);velocity=np.diff(observer,axis=0)
    offset=float(spec.get('expert_initial_height_offset_m',0.))
    yaw_error=float(spec.get('expert_initial_yaw_error_deg',0.))
    if ((not upward and not settings['initial_height_offset_bounds_m'][0]<=offset<=settings['initial_height_offset_bounds_m'][1])
            or not settings['initial_yaw_error_bounds_deg'][0]<=yaw_error<=settings['initial_yaw_error_bounds_deg'][1]
            or abs((observer[0,2]-center[0,2])+offset)>2*position_tolerance):
        raise ValueError('Expert initial height/yaw offset differs from frozen bounds/state')
    if upward:
        expected_offset=float(spec['initial_distance_m'])*expected_axis[2]
        if abs(offset-expected_offset)>1e-8 or yaw_error!=0:
            raise ValueError('Look-up initial state differs from the frozen oblique viewing axis')
    speed=np.linalg.norm(velocity,axis=1)
    tolerance=float(position_tolerance)
    if np.any(speed>settings['observer_max_speed_m_s']+2*tolerance):raise ValueError('Expert observer exceeds speed bound')
    if fixed:
        if not np.allclose(speed,settings['observer_max_speed_m_s'],atol=2*tolerance,rtol=0):
            raise ValueError('Observer speed norm must equal the fixed speed on every step')
        relative=observer-center
        if not np.allclose(relative,relative[0],atol=2*tolerance,rtol=0):
            raise ValueError('Synchronized observer must preserve its group-relative position')
        for key in ('navigation_steps','navigation_step_count','navigation_frame_count','navigation_path_length_m'):
            if _expert_value(metadata,key)!=0:raise ValueError('Track-only data must have zero approach: '+key)
    if np.any(np.linalg.norm(np.diff(velocity,axis=0),axis=1)>settings['max_acceleration_m_s2']+4*tolerance):
        raise ValueError('Expert observer exceeds acceleration bound')
    if not np.allclose(np.linalg.norm(np.diff(group,axis=0),axis=-1),movement['target_step_m'],atol=tolerance,rtol=0):
        raise ValueError('Expert target speed differs from frozen step')
    if not np.allclose(group[:,:,2],group[0,:,2],atol=tolerance,rtol=0):
        raise ValueError('Expert route requires fixed member heights and horizontal group-center motion')
    from formation_spacing import validate_nearest_neighbours
    validate_nearest_neighbours(spec,group,tolerance=max(tolerance,1e-6))
    from group_visibility import camera_position_from_body,quaternion_matrix
    camera=[];yaw=[]
    for i,(f,position) in enumerate(zip(frames,observer)):
        captured='observer' in f
        q=np.asarray(f['observer']['orientation_wxyz'] if captured else f['observer_orientation_wxyz'],float)
        q=q/np.linalg.norm(q);rotation=quaternion_matrix(q)
        validate_fixed_attitude(spec,q)
        value=float(np.arctan2(rotation[1,0],rotation[0,0]));yaw.append(value)
        actual_camera=(f['camera']['camera_position_ned'] if captured else camera_position_from_body(position,q,metadata.get('camera_offset_body_m',[.46,0.,0.])))
        camera.append(actual_camera)
        if f.get('phase')!=('approach' if i<start else 'track'):
            raise ValueError('Expert phase boundary differs from tracking_start_frame')
        state=f.get('expert_control_state')
        if state not in ({'approach'} if i<start else {'follow','recover'}):
            raise ValueError('Explicit expert hysteresis/control state missing')
        if not captured:
            expected_step=float(speed[i]) if i<len(speed) else None
            declared=f.get('next_observer_step_m')
            if ((expected_step is None and declared is not None) or (expected_step is not None
                    and (type(declared) not in (int,float) or not math.isclose(declared,expected_step,abs_tol=1e-8)))):
                raise ValueError('Expert next-step label differs from planned displacement')
    yaw=np.asarray(yaw)
    initial_bearing=center[0]-observer[0]
    expected_initial_yaw=math.atan2(initial_bearing[1],initial_bearing[0])-math.radians(yaw_error)
    if abs(math.degrees(wrap(yaw[0]-expected_initial_yaw)))>.05:
        raise ValueError('Expert initial yaw differs from its frozen perturbation')
    if np.any(np.abs(np.degrees(np.angle(np.exp(1j*np.diff(yaw)))))>settings['max_yaw_rate_deg_s']+.05):
        raise ValueError('Expert yaw command exceeds rate bound')
    validate_observer_constraints(observer,yaw,metadata,position_tolerance=max(2*tolerance,1e-5),yaw_tolerance_deg=.05)
    distances=np.linalg.norm(np.asarray(camera)-center,axis=1)
    if np.any(distances<near-2*tolerance) or np.any(distances>far+2*tolerance):
        raise ValueError('Expert trajectory leaves the frozen visible distance interval')
    required=int(_expert_value(metadata,'required_qualified_track_frames'))
    if not settings['track_frames_bounds'][0]<=required<=settings['track_frames_bounds'][1] or spec.get('required_qualified_track_frames')!=required:
        raise ValueError('Expert follow-duration target differs from frozen scene')
    if fixed and len(frames)!=required:raise ValueError('Track-only sequence was shortened or extended')
    previous_group=np.asarray(_expert_value(metadata,'controller_initial_group_velocity_planner_m_s'))*np.array([1.,-1.,-1.])
    streak=0;qualified=0
    width=int(metadata.get('image_width',metadata.get('resolution',[1280,720])[0]));height=int(metadata.get('image_height',metadata.get('resolution',[1280,720])[1]))
    hfov=float(metadata.get('reported_camera_fov_deg',metadata.get('hfov_deg',90.)))
    focal=width/(2*np.tan(np.deg2rad(hfov)/2))
    for i,f in enumerate(frames):
        group_v=previous_group if i==0 else center[i]-center[i-1]
        observed_v=group_v if i==0 else velocity[i-1]
        rel=float(np.linalg.norm(observed_v-group_v))
        q=np.asarray(f['observer']['orientation_wxyz'] if 'observer' in f else f['observer_orientation_wxyz'],float);q/=np.linalg.norm(q)
        local=(center[i]-camera[i])@quaternion_matrix(q)
        image_error=max(abs(focal*local[1]/local[0])/width,abs(focal*local[2]/local[0])/height)
        good=(band[0]-2*tolerance<=distances[i]<=band[1]+2*tolerance and
              rel<=settings['relative_speed_tolerance_m_s']+4*tolerance and image_error<=settings['center_tolerance_fraction']+.002)
        if f.get('expert_qualified') and not good:raise ValueError('Recorded expert success contradicts measured task geometry')
        streak=streak+1 if i>=start and good else 0
        qualified+=int(i>=start and good)
    if streak<required or _expert_value(metadata,'expert_success') is not True:
        raise ValueError('Truncated or insufficient sustained expert-follow duration is not a successful demonstration')
    termination=metadata.get('termination',metadata.get('planner_metadata',{}).get('termination',{}))
    if termination.get('reason')!='expert_follow_complete' or termination.get('expert_success') is not True:
        raise ValueError('Expert completion receipt missing')
    validate_unoccluded_frames(metadata,frames,position_tolerance=position_tolerance)
    return dict(expert_success=True,frames=len(frames),tracking_start_frame=start,
        qualified_track_frames=qualified,consecutive_final_qualified_track_frames=streak,
        max_observer_speed_m_s=float(speed.max()),max_observer_acceleration_m_s2=float(np.linalg.norm(np.diff(velocity,axis=0),axis=1).max()),
        camera_distance_min_m=float(distances.min()),camera_distance_max_m=float(distances.max()),action_space=settings['action_space'])


def validate_expert_follow_plan(plan):
    """Validate new bounded-speed experts without reinterpreting old clear approaches."""
    meta=plan['metadata'];frames=plan['frames']
    fixed=is_fixed_speed_track(meta)
    if not meta.get('direct_pose_required') or meta.get('allow_hold') is not (not fixed):
        raise ValueError('Expert plans require the explicit bounded-speed pose-control contract')
    if not frames or [f.get('frame_idx') for f in frames]!=list(range(len(frames))):
        raise ValueError('Consecutive expert frame indices required')
    from formation_counts import validate_fixed_count
    validate_fixed_count(meta,meta['group_structure'],len(meta['member_ids']))
    from uav_assets import resolve_asset_ids
    resolve_asset_ids(meta,scale=meta['target_scale_multiplier'])
    from map_boundary import validate_trajectory
    validate_trajectory(plan)
    group=np.asarray([f['group_positions_ned'] for f in frames],float)
    observer=np.asarray([f['observer_reference_ned'] for f in frames],float)
    validate_expert_follow_geometry(group,observer,meta,frames,position_tolerance=1e-6)
    station=meta.get('radar_station',{})
    if station.get('handover') is not None or any('station_id' in f for f in frames):
        raise ValueError('Expert plans require one fixed station, without handover')
    validate_observer_detectability_geometry(group,observer,meta,planning=True)
    validate_station_sampling_geometry(meta,frames)
    return int(meta['tracking_start_frame'])


def validation_input_identity():
    """Bind a short-lived preflight result to all loaded validation dependencies."""
    import hashlib
    root=Path(__file__).resolve().parents[1]
    files=list((root/'scripts').rglob('*.py'))+list((root/'configs').glob('*.json'))
    identity={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    catalog=json.loads((root/'configs/visibility_mesh_sources.json').read_text())
    for asset in catalog['assets']:
        p=Path(asset['source_vertex_map']);st=p.stat()
        identity[str(p)]=[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]
    return identity


def validated_plan_receipt(plan_path):
    """Validate once; the parent keeps this receipt private until child launch."""
    import hashlib,os
    path=Path(plan_path).resolve();identity=validation_input_identity()
    raw=path.read_bytes();plan=json.loads(raw);start=validate_plan(plan)
    if identity!=validation_input_identity() or path.read_bytes()!=raw:
        raise ValueError('Plan or validation dependencies changed during preflight')
    return plan,dict(version=1,parent_pid=os.getpid(),plan_path=str(path),
        plan_sha256=hashlib.sha256(raw).hexdigest(),start_frame=int(start),inputs=identity)


def sealed_plan_receipt(receipt):
    """Anonymous, immutable descriptor; no reusable on-disk bypass marker."""
    import fcntl,os
    fd=os.memfd_create('validated-plan',os.MFD_ALLOW_SEALING|os.MFD_CLOEXEC)
    try:
        with os.fdopen(os.dup(fd),'wb') as stream:
            stream.write(json.dumps(receipt,sort_keys=True).encode())
        seals=fcntl.F_SEAL_SEAL|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_GROW|fcntl.F_SEAL_WRITE
        fcntl.fcntl(fd,fcntl.F_ADD_SEALS,seals);os.lseek(fd,0,os.SEEK_SET)
        return fd
    except BaseException:
        os.close(fd);raise


def consume_plan_receipt(fd,plan_path,raw):
    """Only a sealed result inherited from this child's actual parent may skip."""
    import fcntl,hashlib,os
    try:
        seals=fcntl.F_SEAL_SEAL|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_GROW|fcntl.F_SEAL_WRITE
        if fcntl.fcntl(fd,fcntl.F_GET_SEALS)&seals!=seals:
            raise ValueError('Plan validation descriptor is not sealed')
        size=os.fstat(fd).st_size
        if not 0<size<2000000:raise ValueError('Invalid plan validation receipt size')
        receipt=json.loads(os.pread(fd,size,0))
        if (receipt.get('version')!=1 or receipt.get('parent_pid')!=os.getppid()
                or receipt.get('plan_path')!=str(Path(plan_path).resolve())
                or receipt.get('plan_sha256')!=hashlib.sha256(raw).hexdigest()
                or receipt.get('inputs')!=validation_input_identity()
                or type(receipt.get('start_frame')) is not int or receipt['start_frame']<0):
            raise ValueError('Preflight receipt differs from parent, plan or validation dependencies')
        return receipt['start_frame']
    finally:
        os.close(fd)
