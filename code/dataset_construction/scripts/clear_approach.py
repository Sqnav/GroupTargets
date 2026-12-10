"""Constant-speed, finite clear-view approaches for single-frame localization.

No simulator control is performed here. A route ends at its geometric near
limit instead of appending a constant-range tracking segment. Actual captured
pixel size/visibility must still pass the collector's independent checks.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

VERSION='clear_approach_v4'
LEGACY_VERSION='clear_approach_v3'
EXPERT_VERSION='expert_follow_v1'
FIXED_TRACK_MODE='synchronized_fixed_speed_track_v1'
SIGN=np.array([1.,-1.,-1.])


def sample_clear_spec(rng,*,seed,dataset_config):
    if dataset_config.get('motion_policy_version') in (VERSION,EXPERT_VERSION):
        return _sample_visible_spec(rng,seed=seed,dataset_config=dataset_config)
    from formation_counts import STRUCTURES,formation_member_choices
    from formation_spacing import SAMPLED_POLICY,SAMPLED_GEOMETRY_VERSION
    from uav_assets import plan_asset_spec
    from group_planner import formation
    if seed is None:seed=int.from_bytes(hashlib.sha256(json.dumps(rng.bit_generator.state,sort_keys=True).encode()).digest()[:8],'little')
    choices=formation_member_choices(dataset_config)
    kind=str(rng.choice(tuple(choices)));count=int(rng.choice(choices[kind]))
    bounds=dataset_config['formation_spacing_distribution_m'];low,high=float(bounds['low']),float(bounds['high'])
    if not 0<low<high:raise ValueError('Positive continuous formation spacing interval required')
    clarity=dataset_config['clear_approach']
    spec=dict(member_count=count,formation_type=kind,group_size_policy=dataset_config.get('group_size_policy','sampled_per_formation_v2'),
        formation_member_count_choices=choices,motion_mode=str(rng.choice(('straight','turn','mixed'))),
        observer_initial_azimuth_rad=float(rng.uniform(-np.pi,np.pi)),observer_initial_azimuth_coordinate_system='planner XYZ',
        formation_spacing_m=float(rng.uniform(low,high)),formation_spacing_bounds_m=[low,high],
        formation_spacing_policy=SAMPLED_POLICY,formation_geometry_version=SAMPLED_GEOMETRY_VERSION,
        relative_motion_heading_rad=float(rng.uniform(-np.pi/3,np.pi/3)),
        initial_height_difference_m=float(rng.uniform(-2.,2.)),
        observer_initial_height_agl_m=float(rng.uniform(*clarity['initial_height_agl_bounds_m'])))
    spec.update(plan_asset_spec(seed,count))
    offsets,_=formation(spec,0.);radius=float(spec['target_bounding_radius_m'])
    if spec['formation_spacing_m']<=2*radius+.25:raise ValueError('Spacing is below full asset envelopes plus 0.25m clearance')
    width,height=dataset_config['resolution'];hfov=float(dataset_config['fov_deg'])
    focal=width/(2*math.tan(math.radians(hfov)/2));margin=float(dataset_config['fov_margin_px'])
    usable=np.array([(width/2-margin)/focal,(height/2-margin)/focal])
    required=float(np.max(offsets[:,0]+radius+np.maximum((np.abs(offsets[:,1])+radius)/usable[0],
        (np.abs(offsets[:,2])+radius+abs(spec['initial_height_difference_m']))/usable[1])))
    near=max(float(clarity['minimum_camera_distance_m']),required+float(clarity['near_fov_reserve_m']))
    table=json.loads((Path(__file__).resolve().parents[1]/'configs/uav_reference_centers.json').read_text())
    entry=table['assets'][spec['group_asset_id']]
    extent=(np.asarray(entry['retained_bounds_max_ue_m_at_scale_1'])-entry['retained_bounds_min_ue_m_at_scale_1'])*spec['target_scale_multiplier']
    short_physical=min(float(extent[2]),float(min(extent[:2])))
    threshold=float(clarity['min_target_bbox_size_px'])
    # AABB projection is a planning proxy, not a promise about rendered pixels.
    far=min(float(clarity['maximum_camera_distance_m']),focal*short_physical/threshold-float(np.max(np.abs(offsets[:,0])))-radius)
    gap=float(clarity['minimum_range_span_m'])
    feasible=far>=near+gap
    start=float(rng.uniform(near+gap,far)) if feasible else max(near+gap,far)
    movement=dict(version=LEGACY_VERSION,navigation_step_m=float(dataset_config['navigation_step_m']),
        tracking_step_m=float(dataset_config['navigation_step_m']),target_step_m=float(dataset_config['target_step_m']),
        frame_interval_s=float(dataset_config.get('frame_interval_s',1.)),
        initial_height_agl_bounds_m=list(clarity['initial_height_agl_bounds_m']),
        min_target_bbox_size_px=threshold,min_target_visible_pixels=int(clarity['min_target_visible_pixels']),
        clear_visibility_required_all_frames=True,training_phases=['approach'],
        initial_distance_bounds_m=[near+.46,max(near+.46,far+.46)],initial_distance_reference='observer_body_to_group_center',
        following_camera_distance_m=None,following_body_distance_m=None,following_distance_policy='finite_variable_range_no_hold',
        camera_termination_distance_m=near,maximum_clear_camera_distance_m=far,
        tracking_path_length_values_m=[0.],tracking_path_length_sampling_step_m=1.,
        following_camera_distance_bounds_m=[near,max(near,far)],
        minimum_frames=int(clarity['minimum_frames']),maximum_frames=int(clarity['maximum_frames']))
    spec.update(motion_policy=movement,initial_camera_distance_m=start,initial_distance_m=start+.46,
        camera_termination_distance_m=near,maximum_clear_camera_distance_m=far,clear_range_window_feasible=feasible,
        clarity_geometry=dict(kind='retained_asset_AABB_projected_short_side_proxy',asset_extent_m=extent.tolist(),
            threshold_px=threshold,focal_px=focal,minimum_frontal_fov_distance_m=required,
            actual_rendered_bbox_validation_required=True),
        tracking_path_length_m=0.,tracking_transition_count=0,
        **{k:movement[k] for k in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s')})
    return spec


def _sample_visible_spec(rng,*,seed,dataset_config):
    from formation_counts import STRUCTURES,formation_member_choices
    from formation_spacing import SAMPLED_POLICY,SAMPLED_GEOMETRY_VERSION
    from uav_assets import plan_asset_spec
    from group_visibility import visibility_contract
    if seed is None:seed=int.from_bytes(hashlib.sha256(json.dumps(rng.bit_generator.state,sort_keys=True).encode()).digest()[:8],'little')
    capture_contract=dict(capture_modalities=['rgb','segmentation'],saved_image_modalities=['rgb'],
        depth_saved=False,depth_required=False,target_position_reference='non_blade_mesh_aabb_v1')
    for key,expected in capture_contract.items():
        actual=dataset_config.get(key)
        if actual!=expected or (isinstance(expected,bool) and actual is not expected):
            raise ValueError('New v4 capture requires the frozen RGB/segmentation and corrected-center contract: '+key)
    choices=formation_member_choices(dataset_config);assignment=copy.deepcopy(dataset_config.get('sampling_assignment'))
    kind=str(rng.choice(tuple(choices)));count=int(rng.choice(choices[kind]));asset=None
    if assignment is not None:
        from planning_resampling import coverage_policy
        coverage=coverage_policy(dataset_config)
        if coverage is None or assignment.get('version')!=coverage['version']:
            raise ValueError('Scene-cell assignment differs from the configured coverage policy')
        kind=assignment['formation_type'];count=assignment['member_count'];asset=assignment['asset_id']
        if kind not in choices or count not in choices[kind]:raise ValueError('Assigned formation/count is invalid')
    clarity=dataset_config['clear_approach'];bounds=dataset_config['formation_spacing_distribution_m']
    expert=dataset_config.get('motion_policy_version')==EXPERT_VERSION
    if expert:
        from plan_validation import expert_follow_policy
        expert_settings=expert_follow_policy(dataset_config['expert_follow'])
    axis_distribution=dataset_config['formation_axis_scale_distribution']
    axis_low,axis_high=axis_distribution.get('low'),axis_distribution.get('high')
    if (axis_distribution.get('distribution')!='independent_uniform' or
            any(type(v) not in (int,float) or not np.isfinite(v) for v in (axis_low,axis_high)) or
            not .85<=axis_low<=axis_high<=1.15):
        raise ValueError('Formation axis scale distribution requires independent_uniform and 0.85 <= low <= high <= 1.15')
    # These fields also serve collector/CLI metadata consumers. Reject drift
    # between their mirrors instead of silently ignoring an edited setting.
    interval=dataset_config['frame_interval_s']
    if (interval!=1. or dataset_config['tracking_step_m']!=dataset_config['navigation_step_m'] or
            clarity['observer_speed_m_s']*interval!=dataset_config['navigation_step_m'] or
            clarity['target_speed_m_s']*interval!=dataset_config['target_step_m']):
        raise ValueError('Clear-view speeds, steps and one-second frame interval disagree')
    for field,policy_key in (('min_target_bbox_size_px','min_bbox_short_side_px'),
            ('min_target_bbox_long_side_px','min_bbox_long_side_px'),('min_target_bbox_area_px','min_bbox_area_px')):
        if any(value!=clarity['visibility_policy'][policy_key] for value in
                (clarity[field],dataset_config[field],dataset_config['motion_policy'][field])):
            raise ValueError('Clear-view threshold differs between configuration consumers: '+field)
    if any(value!=clarity['min_target_visible_pixels'] for value in
            (dataset_config['min_target_visible_pixels'],dataset_config['motion_policy']['min_target_visible_pixels'])):
        raise ValueError('Visible-pixel threshold differs between configuration consumers')
    if type(clarity['view_azimuth_candidates']) is not int or clarity['view_azimuth_candidates']<1:
        raise ValueError('A positive integer view_azimuth_candidates is required')
    family=(assignment['scene_family_id'] if assignment is not None else
            'scene_'+hashlib.sha256(('visible_geometry_seed:'+str(seed)).encode()).hexdigest()[:24])
    spec=dict(member_count=count,formation_type=kind,group_size_policy=dataset_config.get('group_size_policy','sampled_per_formation_v2'),
        formation_member_count_choices=choices,motion_mode=str(rng.choice(('straight','turn','mixed'))),
        observer_initial_azimuth_rad=float(rng.uniform(-np.pi,np.pi)),observer_initial_azimuth_coordinate_system='planner XYZ',
        formation_spacing_m=float(rng.uniform(bounds['low'],bounds['high'])),formation_spacing_bounds_m=[bounds['low'],bounds['high']],
        formation_spacing_policy=SAMPLED_POLICY,formation_geometry_version=dataset_config['formation_geometry_version'],
        formation_axis_scales=rng.uniform(axis_low,axis_high,3).tolist(),
        formation_axis_scale_bounds=[float(axis_low),float(axis_high)],relative_motion_heading_rad=float(rng.uniform(-np.pi/3,np.pi/3)),
        observer_initial_height_agl_m=float(rng.uniform(*clarity['initial_height_agl_bounds_m'])),
        relative_route_seed=int(rng.integers(0,2**63-1)),scene_family_id=family,
        training_sampling_policy='uniform_episode_v1',dataset_split_policy='scene_family_70_15_15_v1',
        sampling_mode='balanced_scene_cell' if assignment is not None else 'unassigned_standalone',
        sampling_assignment=assignment,station_sampling_policy=copy.deepcopy(dataset_config['station_sampling_policy']))
    from observer_view import view_policy
    upward=view_policy(dataset_config)
    if upward is not None:
        if not expert:raise ValueError('New fixed-pitch look-up views require expert-follow planning')
        spec['observer_view_policy']=upward
        spec['observer_fixed_pitch_deg']=float(rng.uniform(*upward['pitch_bounds_deg']))
    spec.update(plan_asset_spec(seed,count,asset_id=asset))
    spec.update(copy.deepcopy(capture_contract))
    if spec['formation_spacing_m']<=2*spec['target_bounding_radius_m']+.25:
        raise ValueError('Formation spacing must preserve complete collision-envelope clearance')
    spec['visibility_geometry_contract']=visibility_contract(spec['target_reference'])
    spec['visibility_policy']=copy.deepcopy(clarity['visibility_policy'])
    spec['clarity_calibration']=copy.deepcopy(clarity['clarity_calibration'])
    calibration=spec['clarity_calibration']
    if calibration.get('version')=='asset_rendered_size_lower_envelope_v1':
        spec['visibility_policy']['rendered_size_prediction']=dict(
            version=calibration['version'],asset_id=spec['group_asset_id'],
            coefficients=copy.deepcopy(calibration['assets'][spec['group_asset_id']]),
            evidence_sha256=calibration['evidence_section_canonical_sha256'],
            min_target_visible_pixels=int(clarity['min_target_visible_pixels']),
            actual_render_validation_required=True)
    if 'render_quality_policy' in dataset_config:spec['render_quality_policy']=copy.deepcopy(dataset_config['render_quality_policy'])
    spec['initial_far_fraction']=float(rng.uniform(*clarity['initial_far_fraction_bounds']))
    # Every candidate is frozen before map/ground/station attempts. Searching
    # these views cannot silently redraw the assigned asset, count or shape.
    azimuth_offset=float(rng.uniform(0,2*np.pi));candidates=[]
    for j in range(int(clarity['view_azimuth_candidates'])):
        angle=float((azimuth_offset+2*np.pi*j/clarity['view_azimuth_candidates'])%(2*np.pi))
        elevation_bounds=((-spec['observer_fixed_pitch_deg'],-spec['observer_fixed_pitch_deg']),) if upward else (((0.,0.),) if expert else ((-15.,-5.),(-5.,5.),(5.,15.)))
        for low,high in elevation_bounds:
            candidates.append(dict(formation_azimuth_offset_rad=angle,observer_elevation_deg=float(rng.uniform(low,high))))
    rng.shuffle(candidates);spec['view_candidates']=candidates
    movement=dict(version=VERSION,navigation_step_m=float(dataset_config['navigation_step_m']),
        tracking_step_m=float(dataset_config['navigation_step_m']),target_step_m=float(dataset_config['target_step_m']),
        frame_interval_s=1.,initial_height_agl_bounds_m=list(clarity['initial_height_agl_bounds_m']),
        min_target_bbox_size_px=float(spec['visibility_policy']['min_bbox_short_side_px']),
        min_target_bbox_long_side_px=float(spec['visibility_policy']['min_bbox_long_side_px']),
        min_target_bbox_area_px=float(spec['visibility_policy']['min_bbox_area_px']),
        min_target_visible_pixels=int(clarity['min_target_visible_pixels']),
        clear_visibility_required_all_frames=True,group_occlusion_free_required=True,training_phases=['approach'],
        initial_distance_bounds_m=[float(clarity['minimum_camera_distance_m'])+.46,float(clarity['maximum_camera_distance_m'])+.46],
        initial_distance_reference='observer_body_to_group_center',following_camera_distance_m=None,following_body_distance_m=None,
        following_distance_policy='finite_variable_range_no_hold',tracking_path_length_values_m=[0.],tracking_path_length_sampling_step_m=1.,
        following_camera_distance_bounds_m=[float(clarity['minimum_camera_distance_m']),float(clarity['maximum_camera_distance_m'])],
        minimum_frames=int(clarity['minimum_frames']),maximum_frames=int(clarity['maximum_frames']),
        camera_termination_distance_m=float(clarity['minimum_camera_distance_m']),maximum_clear_camera_distance_m=float(clarity['maximum_camera_distance_m']))
    if expert:
        movement.update(version=EXPERT_VERSION,observer_step_policy='variable_bounded_by_maximum',
            expert_follow_policy=copy.deepcopy(expert_settings),minimum_frames=expert_settings['minimum_total_frames'],
            maximum_frames=expert_settings['maximum_frames'],training_phases=['approach','track'])
        spec['expert_follow_policy']=copy.deepcopy(expert_settings)
        spec['expert_initial_height_offset_m']=float(rng.uniform(*expert_settings['initial_height_offset_bounds_m']))
        spec['expert_initial_yaw_error_deg']=float(rng.uniform(*expert_settings['initial_yaw_error_bounds_deg']))
        spec['expert_initial_error_coordinate_system']='planner XYZ z-up height offset and planner horizontal yaw error'
        spec['required_qualified_track_frames']=int(rng.integers(expert_settings['track_frames_bounds'][0],expert_settings['track_frames_bounds'][1]+1))
        if expert_settings.get('trajectory_mode')==FIXED_TRACK_MODE:
            movement.update(observer_step_policy='fixed_speed_norm',training_phases=['track'],
                following_distance_policy='constant_range_track_only')
            spec['initial_far_fraction']=float(np.mean(expert_settings['follow_band_fraction']))
    spec['motion_policy']=movement
    spec.update(tracking_path_length_m=0.,tracking_transition_count=0,
        **{k:movement[k] for k in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s')})
    view,search=_select_visible_view(spec,dataset_config)
    spec['view_search_diagnostics']=search;spec['clear_range_window_feasible']=view is not None
    if view is not None:
        spec.update(view)
        if upward:
            spec['expert_initial_height_offset_m']=view['initial_height_difference_m']
        movement.update(camera_termination_distance_m=view['camera_termination_distance_m'],
            maximum_clear_camera_distance_m=view['maximum_clear_camera_distance_m'],
            initial_distance_bounds_m=[view['camera_termination_distance_m']+.46,view['maximum_clear_camera_distance_m']+.46])
    else:
        spec.update(initial_camera_distance_m=None,initial_distance_m=None,
            camera_termination_distance_m=movement['camera_termination_distance_m'],
            maximum_clear_camera_distance_m=movement['maximum_clear_camera_distance_m'])
    return spec


def default_expert_follow_policy():
    from plan_validation import default_expert_follow_policy as defaults
    return defaults()


def expert_follow_command(center,observer,group_velocity,previous_velocity,yaw,goal,settings):
    """A causal pose expert: current state + previous velocity, no future poses.

    The public task goal is frozen in metadata. Roll is zero and pitch remains
    constant within an episode, preserving the recorded 4D action interface.
    """
    center=np.asarray(center,float);observer=np.asarray(observer,float)
    group_velocity=np.asarray(group_velocity,float)
    axis=np.asarray(goal['relative_axis_planner'],float)
    pitch=float(goal.get('observer_fixed_pitch_rad',0.))
    forward=np.array([np.cos(yaw)*np.cos(pitch),np.sin(yaw)*np.cos(pitch),np.sin(pitch)])
    camera=observer+settings['camera_forward_offset_m']*forward
    distance=float(np.linalg.norm(center-camera))
    target=center+axis*(goal['reference_camera_distance_m']+settings['camera_forward_offset_m'])
    error=target-observer
    low,high=goal['camera_distance_band_m']
    if low<=distance<=high:
        # No radial chasing of a single exact setpoint inside the task band.
        error-=axis*float(np.dot(error,axis))
    velocity=group_velocity+settings['position_gain_s_inv']*error
    maximum=settings['observer_max_speed_m_s']
    velocity*=min(1.,maximum/max(np.linalg.norm(velocity),1e-12))
    if previous_velocity is not None:
        delta=velocity-np.asarray(previous_velocity,float)
        velocity=np.asarray(previous_velocity,float)+delta*min(1.,settings['max_acceleration_m_s2']/max(np.linalg.norm(delta),1e-12))
    predicted_center=center+group_velocity
    following_position=observer+velocity
    bearing=predicted_center-following_position
    wanted=float(np.arctan2(bearing[1],bearing[0]))
    difference=float(np.angle(np.exp(1j*(wanted-yaw))))
    limit=np.deg2rad(settings['max_yaw_rate_deg_s'])
    following_yaw=float(np.angle(np.exp(1j*(yaw+np.clip(difference,-limit,limit)))))
    return velocity,following_yaw


def _construct_expert_relative(spec,view,centers,route):
    from group_planner import formation
    from group_visibility import camera_position_from_body,yaw_pitch_quaternion,evaluate_group_visibility,quaternion_matrix
    from observer_view import fixed_pitch,relative_axis,validate_view
    from plan_validation import expert_follow_policy
    settings=expert_follow_policy(spec['expert_follow_policy'])
    fixed=settings.get('trajectory_mode')==FIXED_TRACK_MODE
    offsets,plane=formation(spec,view['formation_azimuth_rad'])
    unit=relative_axis(spec);pitch=fixed_pitch(spec)
    height=float(spec.get('expert_initial_height_offset_m',0.))
    yaw_error=np.deg2rad(float(spec.get('expert_initial_yaw_error_deg',0.)))
    start=float(view['initial_camera_distance_m']);mount=settings['camera_forward_offset_m']
    if spec.get('observer_view_policy'):
        # The new look-up contract starts on the frozen oblique viewing axis.
        # No independent height/yaw perturbation may undo this physical pose.
        if yaw_error!=0:raise ValueError('Look-up initial yaw perturbation must be zero')
        observer=[(start+mount)*unit]
    else:
        squared=start*start-height*height-(mount*np.sin(yaw_error))**2
        if squared<=0:return None,'expert_initial_offset_exceeds_camera_distance'
        horizontal=mount*np.cos(yaw_error)+np.sqrt(squared)
        observer=[horizontal*unit+np.array([0.,0.,height])]
    yaws=[float(np.arctan2(-unit[1],-unit[0])+yaw_error)]
    previous_velocity=None;valid=[];quality=[];entered=fixed;entry_count=0;stable_count=0
    target_q=yaw_pitch_quaternion(view['target_yaw_rad'])
    orientations=np.tile(target_q,(spec['member_count'],1))
    near=float(view['camera_termination_distance_m']);far=float(view['maximum_clear_camera_distance_m']);span=far-near
    if span<=0:return None,'expert_follow_empty_view_interval'
    fractions=settings['follow_band_fraction'];low,high=near+span*np.asarray(fractions)
    goal=dict(version='visible_group_follow_goal_v1',task='approach_then_keep_entire_group_clear_and_follow',
        camera_distance_band_m=[float(low),float(high)],outer_camera_distance_band_m=[float(low-span*settings['hysteresis_fraction']),float(high+span*settings['hysteresis_fraction'])],
        reference_camera_distance_m=float((low+high)/2),relative_axis_planner=unit.tolist(),
        center_tolerance_fraction=settings['center_tolerance_fraction'],condition_required=True,
        action_space=settings['action_space'])
    if fixed:goal['task']='synchronized_fixed_speed_follow_from_first_frame'
    if spec.get('observer_view_policy'):goal['observer_fixed_pitch_rad']=pitch
    # Current initial physical velocity is declared by the route specification;
    # every subsequent estimate uses only the already observed backward chord.
    angle=route['initial_motion_heading_planner_rad']
    initial_group_velocity=spec['motion_policy']['target_step_m']*np.array([np.cos(angle),np.sin(angle),0.])
    for index,center in enumerate(centers):
        position=observer[-1];yaw=yaws[-1];q=yaw_pitch_quaternion(-yaw,pitch)
        camera=camera_position_from_body(position*SIGN,q)
        try:look_up=validate_view(spec,camera,q,(center+offsets)*SIGN)
        except ValueError:return None,'expert_follow_look_up_contract'
        distance=float(np.linalg.norm(center*SIGN-camera))
        if not near-1e-8<=distance<=far+1e-8:return None,'expert_follow_outside_visible_distance_interval'
        check=evaluate_group_visibility(camera,q,(center+offsets)*SIGN,orientations,spec['target_reference'],
            width=spec['image_width'],height=spec['image_height'],hfov_deg=spec['hfov_deg'],policy=spec['visibility_policy'])
        if not check['accepted']:return None,'expert_follow_'+check['failure']
        group_velocity=initial_group_velocity if index==0 else center-centers[index-1]
        relative_speed=float(np.linalg.norm((previous_velocity if previous_velocity is not None else group_velocity)-group_velocity))
        local=(center*SIGN-camera)@quaternion_matrix(q)
        focal=spec['image_width']/(2*np.tan(np.deg2rad(spec['hfov_deg'])/2))
        center_error=max(abs(focal*local[1]/local[0])/spec['image_width'],abs(focal*local[2]/local[0])/spec['image_height'])
        qualified=(low<=distance<=high and relative_speed<=settings['relative_speed_tolerance_m_s'] and center_error<=settings['center_tolerance_fraction'])
        entry_count=entry_count+1 if qualified else 0
        if not entered and entry_count>=settings['stable_entry_frames']:entered=True
        outer_low,outer_high=goal['outer_camera_distance_band_m']
        recovering=entered and (not outer_low<=distance<=outer_high or center_error>settings['center_tolerance_fraction'])
        state='recover' if recovering else 'follow' if entered else 'approach'
        stable_count=stable_count+1 if entered and qualified else 0
        check.update(camera_distance_m=distance,yaw_rad=-yaw,pitch_rad=pitch,orientation_wxyz=q.tolist(),camera_position_ned=camera.tolist(),
            phase='track' if entered else 'approach',expert_control_state=state,expert_qualified=bool(qualified),
            expert_diagnostics=dict(camera_distance_m=distance,relative_speed_m_s=relative_speed,center_error_fraction=float(center_error),
                consecutive_qualified_track_frames=stable_count),expert_goal=goal)
        if look_up is not None:check['observer_view']=look_up
        valid.append(center);quality.append(check)
        if (stable_count>=spec['required_qualified_track_frames'] and len(valid)>=settings['minimum_total_frames']):
            return (np.asarray(valid),np.asarray(observer),offsets,plane,route,quality,'expert_follow_complete'),None
        if index+1==len(centers):break
        if fixed:
            # Both actors sample the same prescribed center trajectory. A fixed
            # offset preserves exact speed norms even through curved segments;
            # this is scripted synchronized motion, not a causal chase policy.
            velocity=centers[index+1]-center
            following_yaw=yaw
        else:
            velocity,following_yaw=expert_follow_command(center,position,group_velocity,previous_velocity,yaw,goal,settings)
        previous_velocity=velocity;observer.append(position+velocity);yaws.append(following_yaw)
    return None,'expert_follow_budget_exhausted_before_success'


def _relative_centers(spec,turn_radius_range=(1000.,1500.)):
    from group_planner import relative_route
    centers,info=relative_route(np.random.default_rng(spec['relative_route_seed']),spec['motion_policy']['maximum_frames']-1,
        spec['motion_mode'],turn_radius_range,step_m=spec['motion_policy']['target_step_m'])
    heading=spec['observer_initial_azimuth_rad']+np.pi+spec['relative_motion_heading_rad']
    delta=heading-info['initial_motion_heading_planner_rad'];c,s=np.cos(delta),np.sin(delta)
    centers=centers@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    info['initial_motion_heading_planner_rad']=float(heading)
    return centers,info


def _view_interval(spec,view,config):
    """Exact full-vertex FOV near bound and necessary bbox-size far bound."""
    from group_planner import formation
    from group_visibility import full_mesh_hull_vertices,look_at_orientation,quaternion_matrix,yaw_pitch_quaternion,planning_size_limits
    from scipy.spatial import ConvexHull
    az=spec['observer_initial_azimuth_rad'];elevation=np.deg2rad(view['observer_elevation_deg'])
    unit=np.array([np.cos(az)*np.cos(elevation),np.sin(az)*np.cos(elevation),np.sin(elevation)])
    orientation=az+view['formation_azimuth_offset_rad'];offsets,plane=formation(spec,orientation)
    _,_,camera_q=look_at_orientation(unit*SIGN,np.zeros(3))
    target_yaw=-(az+np.pi+spec['relative_motion_heading_rad'])
    target_q=yaw_pitch_quaternion(target_yaw)
    vertices=full_mesh_hull_vertices(spec['target_reference'])@quaternion_matrix(target_q).T
    points=(vertices[None]+(offsets*SIGN)[:,None])@quaternion_matrix(camera_q)
    width,height=config['resolution'];focal=width/(2*np.tan(np.deg2rad(config['fov_deg'])/2))
    policy=spec['visibility_policy'];margin=policy['image_margin_px']
    ux=(width/2-margin)/focal;uy=(height/2-margin)/focal
    near=max(float(config['clear_approach']['minimum_camera_distance_m']),
        float(np.max(-points[:,:,0]+np.maximum(np.abs(points[:,:,1])/ux,np.abs(points[:,:,2])/uy)))+
        float(config['clear_approach']['near_fov_reserve_m']))
    cap=float(config['clear_approach']['maximum_camera_distance_m'])
    limits=planning_size_limits(policy,spec['target_reference'])
    def size_ok(distance):
        depth=distance+points[:,:,0]
        if np.any(depth<=0):return False
        uv=focal*points[:,:,1:]/depth[:,:,None];size=np.ptp(uv,axis=1)
        if not (np.all(size.min(1)>=limits['short']) and
                np.all(size.max(1)>=limits['long']) and np.all(size.prod(1)>=limits['area'])):
            return False
        # A bounding box can contain mostly empty background. Use the measured
        # asset-specific occupancy correction for its full projected hull.
        if 'rendered_size_prediction' in policy:
            return all(ConvexHull(member).volume>=limits['hull'] for member in uv)
        return True
    if near>=cap or not size_ok(near):return None
    if size_ok(cap):far=cap
    else:
        low,high=near,cap
        for _ in range(16):
            middle=(low+high)/2
            if size_ok(middle):low=middle
            else:high=middle
        far=low
    start=near+spec['initial_far_fraction']*(far-near)
    body_distance=start+.46;height_difference=(start+.46)*np.sin(elevation)
    if spec['motion_policy']['version']==EXPERT_VERSION and not spec.get('observer_view_policy'):
        height_difference=float(spec.get('expert_initial_height_offset_m',0.))
        error=np.deg2rad(float(spec.get('expert_initial_yaw_error_deg',0.)))
        square=start*start-height_difference*height_difference-(.46*np.sin(error))**2
        if square<=0:return None
        horizontal=.46*np.cos(error)+np.sqrt(square)
        body_distance=np.sqrt(horizontal*horizontal+height_difference*height_difference)
    return dict(**view,formation_azimuth_rad=float(orientation),target_yaw_rad=float(target_yaw),
        initial_camera_distance_m=float(start),initial_distance_m=float(body_distance),
        initial_height_difference_m=float(height_difference),
        camera_termination_distance_m=float(near),maximum_clear_camera_distance_m=float(far),formation_plane=plane)


def _construct_visible_relative(spec,view,centers,route,*,keep_quality=True):
    from group_planner import formation
    from group_visibility import look_at_orientation,camera_position_from_body,yaw_pitch_quaternion,evaluate_group_visibility
    move=spec['motion_policy'];az=spec['observer_initial_azimuth_rad'];elevation=np.deg2rad(view['observer_elevation_deg'])
    offsets,plane=formation(spec,view['formation_azimuth_rad'])
    unit=np.array([np.cos(az)*np.cos(elevation),np.sin(az)*np.cos(elevation),np.sin(elevation)])
    observer=[view['initial_distance_m']*unit];valid=[];quality=[];termination='maximum_frame_budget'
    q_target=yaw_pitch_quaternion(view['target_yaw_rad']);quaternions=np.tile(q_target,(spec['member_count'],1))
    for i,center in enumerate(centers):
        if i:
            delta=center-observer[-1];distance=float(np.linalg.norm(delta))
            if distance<=move['navigation_step_m']:termination='next_step_would_reach_group';break
            observer.append(observer[-1]+move['navigation_step_m']*delta/distance)
        yaw,pitch,q=look_at_orientation(observer[-1]*SIGN,center*SIGN)
        camera=camera_position_from_body(observer[-1]*SIGN,q)
        distance=float(np.linalg.norm(center*SIGN-camera))
        if distance<view['camera_termination_distance_m']:
            if i:observer.pop()
            termination='near_distance_limit';break
        check=evaluate_group_visibility(camera,q,(center+offsets)*SIGN,quaternions,spec['target_reference'],
            width=spec['image_width'],height=spec['image_height'],hfov_deg=spec['hfov_deg'],policy=spec['visibility_policy'])
        if not check['accepted']:
            if i:observer.pop()
            termination=check['failure'];break
        if quality and distance>=quality[-1]['camera_distance_m']-1e-6:
            if i:observer.pop()
            termination='nonclosing_geometry';break
        check.update(camera_distance_m=distance,yaw_rad=yaw,pitch_rad=pitch,orientation_wxyz=q.tolist(),camera_position_ned=camera.tolist())
        valid.append(center);quality.append(check)
    if len(valid)<move['minimum_frames']:return None,termination
    return (np.asarray(valid),np.asarray(observer[:len(valid)]),offsets,plane,route,quality,termination),None


def _select_visible_view(spec,config):
    spec.update(image_width=int(config['resolution'][0]),image_height=int(config['resolution'][1]),hfov_deg=float(config['fov_deg']))
    centers,route=_relative_centers(spec);best=None;best_count=0;rejected={};examined=0
    for index,candidate in enumerate(spec['view_candidates']):
        examined+=1;view=_view_interval(spec,candidate,config)
        if view is None:rejected['no_clear_distance_interval']=rejected.get('no_clear_distance_interval',0)+1;continue
        result,failure=(_construct_expert_relative(spec,view,centers,route) if spec['motion_policy']['version']==EXPERT_VERSION
            else _construct_visible_relative(spec,view,centers,route))
        if result is None:rejected[failure]=rejected.get(failure,0)+1;continue
        count=len(result[0])
        if count>best_count:
            best=dict(view,selected_view_candidate_index=index,expected_clear_frame_count=count);best_count=count
        # The candidate order was randomized before search; stop at the desired
        # route length to avoid over-selecting one special maximum-length view.
        if count>=config['clear_approach']['preferred_minimum_frames']:break
    return best,dict(candidate_count=len(spec['view_candidates']),candidates_checked=examined,
        rejection_counts=rejected,selected_frame_count=best_count,
        selection='first frozen view with preferred length, otherwise longest valid prefix',
        projection_model='complete mesh convex hull, including blades; positive separating-axis gap')


def _projection(observer,group,policy,physical_extent,target_yaw):
    from group_planner import _formation_projection_quality
    parameters=(policy.fx,policy.fy,policy.width,policy.height,policy.margin_px,policy.target_radius_m,tuple(policy.camera_offset_body))
    quality=_formation_projection_quality(np.asarray(observer)[None]*SIGN,np.asarray(group)[None]*SIGN,0,parameters)
    bearing=group.mean(0)-observer;yaw=np.arctan2(bearing[1],bearing[0])
    forward=np.array([np.cos(yaw),np.sin(yaw),0.]);camera=observer+.46*forward
    depth=(group-camera)@forward
    short=min(float(physical_extent[2]),float(min(physical_extent[:2])))
    size=policy.fx*short/(depth+policy.target_radius_m)
    quality.update(minimum_projected_bbox_short_side_px=float(size.min()),camera_distance_m=float(np.linalg.norm(group.mean(0)-camera)))
    return quality


def construct_relative_approach(rng,spec,policy,turn_radius_range=(1000.,1500.)):
    """Pure relative geometry with exact chords from the frozen motion policy."""
    if spec['motion_policy']['version']==EXPERT_VERSION:
        centers,route=_relative_centers(spec,turn_radius_range)
        result,failure=_construct_expert_relative(spec,spec,centers,route)
        if result is None:raise RuntimeError('frozen_expert_route_invalid:'+str(failure))
        return result
    if spec['motion_policy']['version']==VERSION:
        centers,route=_relative_centers(spec,turn_radius_range)
        result,failure=_construct_visible_relative(spec,spec,centers,route)
        if result is None:raise RuntimeError('frozen_visible_route_invalid:'+str(failure))
        return result
    from group_planner import formation,relative_route
    move=spec['motion_policy'];steps=move['maximum_frames']-1
    centers,info=relative_route(rng,steps,spec['motion_mode'],turn_radius_range,step_m=move['target_step_m'])
    heading=spec['observer_initial_azimuth_rad']+np.pi+spec['relative_motion_heading_rad']
    delta=heading-info['initial_motion_heading_planner_rad'];c,s=np.cos(delta),np.sin(delta)
    centers=centers@np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    info['initial_motion_heading_planner_rad']=float(heading)
    az=spec['observer_initial_azimuth_rad'];offsets,plane=formation(spec,az)
    vertical=float(spec['initial_height_difference_m']);distance=float(spec['initial_distance_m'])
    horizontal=math.sqrt(max(0.,distance**2-vertical**2))
    observer=[np.array([horizontal*np.cos(az),horizontal*np.sin(az),vertical])]
    valid_centers=[];quality=[];termination=None
    physical=np.asarray(spec['clarity_geometry']['asset_extent_m'])
    for i,center in enumerate(centers):
        if i:
            vector=center-observer[-1]
            length=float(np.linalg.norm(vector))
            if length<=move['navigation_step_m']:termination='next_step_would_reach_group';break
            observer.append(observer[-1]+move['navigation_step_m']*vector/length)
        current=observer[-1]
        check=_projection(current,center+offsets,policy,physical,0.)
        if (not check['accepted'] or check['minimum_projected_bbox_short_side_px']<move['min_target_bbox_size_px'] or
                check['camera_distance_m']<move['camera_termination_distance_m']):
            if i:observer.pop()
            termination='next_frame_would_cross_clear_view_or_near_limit';break
        if quality and check['camera_distance_m']>=quality[-1]['camera_distance_m']-1e-6:
            if i:observer.pop()
            termination='nonclosing_geometry';break
        valid_centers.append(center);quality.append(check)
    else:termination='maximum_frame_budget'
    if len(valid_centers)<move['minimum_frames']:raise RuntimeError('insufficient_clear_approach_frames')
    centers=np.asarray(valid_centers);observer=np.asarray(observer[:len(centers)])
    camera_range=np.asarray([q['camera_distance_m'] for q in quality])
    if camera_range[0]-camera_range[-1]<float(spec.get('minimum_actual_range_span_m',3.)):
        raise RuntimeError('insufficient_range_variation')
    return centers,observer,offsets,plane,info,quality,termination


def generate_clear_approach(field,seed,*,attempts,width,height,hfov_deg,turn_radius_range,
        exclude_total_frame_counts,progress_callback,ground,accept_plan_callback,candidate_offset,
        route_guidance,timing,checkpoint_state,checkpoint_callback,frozen_scenario,dataset_config):
    from group_planner import JointPlanAcceptor,JointPlanningExhausted,_checkpoint_contract
    from pose_policy import PosePolicy
    from map_boundary import policy as boundary_policy,validate_points_ned
    from formation_spacing import validate_nearest_neighbours
    from planning_guidance import checkpoint_digest,ATTEMPT_CHECKPOINT_VERSION
    from uav_assets import reference_from_metadata
    if attempts<1:raise ValueError('Positive attempt budget required')
    rng=np.random.default_rng(seed)
    if frozen_scenario is not None:
        if frozen_scenario.get('motion_policy',{}).get('version') not in (VERSION,LEGACY_VERSION,EXPERT_VERSION):raise ValueError('Clear approach requires matching frozen motion policy')
        spec=copy.deepcopy(frozen_scenario);reference_from_metadata(spec)
    else:spec=sample_clear_spec(rng,seed=seed,dataset_config=dataset_config)
    version=spec['motion_policy']['version'];expert=version==EXPERT_VERSION;unoccluded=version in (VERSION,EXPERT_VERSION)
    if unoccluded:
        from group_visibility import validate_visibility_contract,camera_position_from_body
        validate_visibility_contract(spec['target_reference'],spec['visibility_geometry_contract'])
        for key,expected in dict(capture_modalities=['rgb','segmentation'],saved_image_modalities=['rgb'],
                depth_saved=False,depth_required=False,target_position_reference='non_blade_mesh_aabb_v1').items():
            if key in spec and (spec[key]!=expected or (isinstance(expected,bool) and spec[key] is not expected)):
                raise ValueError('Frozen v4 capture/reference contract differs: '+key)
        if (width,height,hfov_deg)!=(spec['image_width'],spec['image_height'],spec['hfov_deg']):
            raise ValueError('Frozen view search used different camera intrinsics')
        assignment=spec.get('sampling_assignment')
        if assignment is not None:
            if (spec['formation_type'],spec['group_asset_id'],spec['member_count'],spec['scene_family_id'])!=(assignment['formation_type'],assignment['asset_id'],assignment['member_count'],assignment['scene_family_id']):
                raise ValueError('Frozen scene differs from balanced assignment')
            if spec['member_asset_ids']!=[assignment['asset_id']]*spec['member_count']:
                raise ValueError('Frozen member assets differ from balanced assignment')
    movement=spec['motion_policy'];radius=float(spec['target_bounding_radius_m'])
    if ground is None:
        from ground_surface import default_ground
        ground=default_ground()
    boundary=boundary_policy(field,radius);minimum=np.asarray(boundary['minimum_xyz_m']);maximum=np.asarray(boundary['maximum_xyz_m'])
    policy=PosePolicy(field=field,step_m=movement['navigation_step_m'],width=width,height=height,hfov_deg=hfov_deg,
        target_radius_m=radius,min_track_distance_m=0.,max_track_distance_m=math.inf)
    contract=_checkpoint_contract(field,ground,seed,boundary,dict(policy=version,width=width,height=height,hfov_deg=hfov_deg,
        turn_radius_range=list(turn_radius_range),exclude_total_frame_counts=list(exclude_total_frame_counts),frozen_scenario=frozen_scenario),accept_plan_callback)
    start=0;geometric_candidates=0;rejections={}
    if checkpoint_state is not None:
        if checkpoint_state['contract_sha256']!=contract or checkpoint_state['scenario_spec']!=spec:
            raise ValueError('Clear-approach checkpoint configuration/source/frozen specification mismatch')
        start=checkpoint_state['next_attempt'];geometric_candidates=checkpoint_state['candidate_offset']
        rejections=dict(checkpoint_state['rejection_counts']);rng.bit_generator.state=copy.deepcopy(checkpoint_state['rng_state'])
        if attempts<=start:raise ValueError('Attempt budget must exceed saved checkpoint')
    if isinstance(accept_plan_callback,JointPlanAcceptor):
        accept_plan_callback.prepare_planning(boundary,spec)
        accept_plan_callback.report['scenario_spec']=copy.deepcopy(spec)
    def checkpoint(index):
        if checkpoint_callback is None and not isinstance(accept_plan_callback,JointPlanAcceptor):return
        state=dict(format_version=ATTEMPT_CHECKPOINT_VERSION,contract_sha256=contract,seed=int(seed),next_attempt=index,
            candidate_offset=geometric_candidates,scenario_spec=copy.deepcopy(spec),rng_state=copy.deepcopy(rng.bit_generator.state),
            rejection_counts=dict(rejections),route_guidance_state=None if route_guidance is None else route_guidance.export_state(),station_routes_state=None)
        state['state_sha256']=checkpoint_digest(state)
        if isinstance(accept_plan_callback,JointPlanAcceptor):accept_plan_callback.save_checkpoint(state)
        if checkpoint_callback:checkpoint_callback(copy.deepcopy(state))
    last=time.monotonic()
    checkpoint(start)
    if not spec['clear_range_window_feasible']:
        if isinstance(accept_plan_callback,JointPlanAcceptor):
            accept_plan_callback.report['geometry_failure']=dict(reason='frozen_clear_view_interval_unavailable',
                actual_geometry_attempts=start,view_search_diagnostics=copy.deepcopy(spec.get('view_search_diagnostics')))
        raise RuntimeError('No safe route for frozen scenario %s: clear viewing interval unavailable; near %.3fm, far %.3fm' %
            (version,spec['camera_termination_distance_m'],spec['maximum_clear_camera_distance_m']))
    relative_template=(construct_relative_approach(rng,spec,policy,turn_radius_range) if unoccluded else None)
    for attempt in range(start,attempts):
        if attempt>start and time.monotonic()-last>=2.:
            checkpoint(attempt);last=time.monotonic()
        try:
            relative=(copy.deepcopy(relative_template) if relative_template is not None else construct_relative_approach(rng,spec,policy,turn_radius_range))
            centers,observer,offsets,plane,route,projected,termination=relative
            n=len(centers);actions=n-1
            if n in exclude_total_frame_counts:raise RuntimeError('excluded_frame_count')
            inset=np.array([boundary['horizontal_margin_m'],boundary['horizontal_margin_m'],boundary['vertical_margin_m']])+boundary['envelope_radius_m']
            xy=rng.uniform(minimum[:2]+inset[:2],maximum[:2]-inset[:2])
            try:ground_z=float(ground.height(xy))
            except ValueError as error:raise RuntimeError('initial_ground') from error
            translation=np.r_[xy-observer[0,:2],ground_z+spec['observer_initial_height_agl_m']-observer[0,2]]
            centers+=translation;observer+=translation;group=centers[:,None]+offsets[None]
            entities=np.concatenate([group,observer[:,None]],axis=1)
            try:bounds=validate_points_ned(entities*SIGN,boundary)
            except ValueError as error:raise RuntimeError('map_boundary') from error
            endpoint=float(field.distances(entities).min())
            if endpoint<5.:raise RuntimeError('endpoint_clearance')
            alpha=np.linspace(0.,1.,21)
            swept=entities[:-1,:,None]*(1-alpha[None,None,:,None])+entities[1:,:,None]*alpha[None,None,:,None]
            chord=float(field.distances(swept).min())
            if chord<5.:raise RuntimeError('swept_clearance')
            xy_unique,inverse=np.unique(np.round(swept[...,:2].reshape(-1,2)),axis=0,return_inverse=True)
            floor=np.full(len(xy_unique),np.inf);np.minimum.at(floor,inverse,swept[...,2].reshape(-1))
            levels=np.arange(float(entities[...,2].min())+1.,maximum[2]-2.,1.)
            for first in range(0,len(xy_unique),2048):
                if not len(levels):break
                block=xy_unique[first:first+2048];columns=np.empty((len(block),len(levels),3))
                columns[...,:2]=block[:,None];columns[...,2]=levels[None]
                distance=field.distances(columns);distance[levels[None]<=floor[first:first+len(block),None]]=np.inf
                if distance.min()<1.5:raise RuntimeError('overhead_surface')
            if unoccluded:
                # Full-attitude mesh projection was checked on the identical
                # translated route. Only obstacle LOS depends on map placement.
                checks=copy.deepcopy(projected)
                for o,g,check in zip(observer,group,checks):
                    camera=camera_position_from_body(o*SIGN,check['orientation_wxyz'])*SIGN
                    count=max(2,int(math.ceil(float(np.linalg.norm(g-camera,axis=1).max())/.5))+1)
                    fraction=np.linspace(0.,1.,count)
                    rays=camera[None,None]*(1-fraction[None,:,None])+g[:,None]*fraction[None,:,None]
                    check['minimum_los_clearance_m']=float(field.distances(rays).min())
                    if check['minimum_los_clearance_m']<3.:raise RuntimeError('full_route_los')
                quats=np.asarray([q['orientation_wxyz'] for q in projected])
                attitude_step=float(np.degrees(2*np.arccos(np.clip(np.abs(np.sum(quats[1:]*quats[:-1],axis=1)),0.,1.))).max())
                if attitude_step>30.+1e-8:raise RuntimeError('observer_attitude_step')
            else:
                checks=[policy.evaluate_pose(o*SIGN,g*SIGN,tracking=False) for o,g in zip(observer,group)]
                if not all(q['accepted'] for q in checks):raise RuntimeError('full_route_fov_or_los')
            yaw=np.array([q['yaw_rad'] for q in checks]);yaw_step=float(np.abs(np.degrees(np.angle(np.exp(1j*np.diff(yaw))))).max())
            if yaw_step>30.+1e-8:raise RuntimeError('observer_yaw_step')
        except RuntimeError as error:
            reason=str(error);rejections[reason]=rejections.get(reason,0)+1
            if progress_callback:progress_callback(attempt+1,dict(rejections))
            continue
        direction=np.diff(centers*SIGN,axis=0)/movement['target_step_m'];direction=np.vstack([direction,direction[-1]])
        frames=[dict(frame_idx=i,group_positions_ned=(group[i]*SIGN).tolist(),group_center_ned=(centers[i]*SIGN).tolist(),
            observer_reference_ned=(observer[i]*SIGN).tolist(),observer_yaw_rad=float(yaw[i]),target_yaw_rad=float(spec['target_yaw_rad'] if unoccluded else yaw[0]),
            group_motion_direction_ned=direction[i].tolist(),phase='approach',
            next_observer_step_m=movement['navigation_step_m'] if i<actions else None,
            next_target_step_m=movement['target_step_m'] if i<actions else None) for i in range(n)]
        if expert:
            for i,(frame,check) in enumerate(zip(frames,projected)):
                frame.update(phase=check['phase'],expert_control_state=check['expert_control_state'],expert_qualified=check['expert_qualified'],
                    expert_diagnostics=copy.deepcopy(check['expert_diagnostics']),next_observer_step_m=float(np.linalg.norm(observer[i+1]-observer[i])) if i<actions else None)
        if unoccluded:
            for frame,check in zip(frames,projected):
                frame.update(observer_pitch_rad=check['pitch_rad'],observer_orientation_wxyz=check['orientation_wxyz'])
        observer_steps=np.linalg.norm(np.diff(observer,axis=0),axis=1);target_steps=np.linalg.norm(np.diff(group,axis=0),axis=2)
        ranges=np.linalg.norm(centers-observer,axis=1);camera_ranges=[q['camera_distance_m'] for q in projected]
        meta=dict(seed=int(seed),frame_count=n,planned_frame_count=n,scenario_spec=copy.deepcopy(spec),group_size=spec['member_count'],
            group_structure=spec['formation_type'],motion_mode=spec['motion_mode'],member_ids=['member_%02d'%i for i in range(spec['member_count'])],
            coordinate_system='AirSim world NED metres; planner XYZ -> [x,-y,-z]',observer_motion_mode='direct_pose_discrete',
            target_motion_mode='scripted_kinematic_actors',direct_pose_required=True,allow_hold=False,
            motion_policy=copy.deepcopy(movement),frame_interval_s=1.,navigation_step_m=movement['navigation_step_m'],
            tracking_step_m=movement['navigation_step_m'],target_step_m=movement['target_step_m'],
            navigation_steps=actions,navigation_step_count=actions,navigation_frame_count=n,navigation_path_length_m=float(observer_steps.sum()),
            tracking_start_frame=n,tracking_frame_count=0,track_frame_count=0,tracking_step_count=0,tracking_transition_count=0,tracking_path_length_m=0.,
            total_transitions=actions,initial_frame_idx=0,terminal_frame_idx=actions,initial_distance_m=float(ranges[0]),
            initial_observer_azimuth_rad=-spec['observer_initial_azimuth_rad'],initial_observer_azimuth_coordinate_system='AirSim NED',
            max_observer_yaw_step_deg=30.,observer_initial_height_agl_m=spec['observer_initial_height_agl_m'],
            observer_initial_ground_z_ned_m=-ground_z,observer_initial_height_reference='sampled vertical height above local mesh ground',
            ground_surface_source=dict(vertices=ground.vertices_path,faces=ground.faces_path),
            following_camera_distance_m=None,following_body_distance_m=None,
            following_camera_distance_policy=dict(kind='finite_variable_range_no_hold',constant_within_episode=False),
            camera_termination_distance_m=movement['camera_termination_distance_m'],maximum_clear_camera_distance_m=movement['maximum_clear_camera_distance_m'],
            termination=dict(reason=termination,near_limit_m=movement['camera_termination_distance_m'],
                first_camera_distance_m=camera_ranges[0],last_camera_distance_m=camera_ranges[-1],constant_speed_until_last_saved_pose=True),
            min_target_bbox_size_px=movement['min_target_bbox_size_px'],min_target_visible_pixels=movement['min_target_visible_pixels'],
            clear_visibility_required_all_frames=True,training_phases=['approach'],observation_sampling_policy='clear_variable_range_single_frame_v1',
            formation_plane=plane,formation_orientation='fixed world offsets with independent relative motion heading',
            formation_orientation_planner_azimuth_rad=spec['observer_initial_azimuth_rad'],
            formation_spacing_m=spec['formation_spacing_m'],formation_spacing_bounds_m=spec['formation_spacing_bounds_m'],
            formation_spacing_policy=spec['formation_spacing_policy'],formation_geometry_version=spec['formation_geometry_version'],
            formation_spacing_quality=validate_nearest_neighbours(spec,group*SIGN),
            group_size_policy=spec['group_size_policy'],formation_member_count_choices=spec['formation_member_count_choices'],
            target_bounding_radius_m=radius,member_asset_ids=spec['member_asset_ids'],group_asset_id=spec['group_asset_id'],
            target_scale_multiplier=spec['target_scale_multiplier'],asset_sampling=spec['asset_sampling'],asset_selection_policy=spec['asset_selection_policy'],
            target_reference=copy.deepcopy(spec['target_reference']),target_orientation='constant initial camera-facing yaw',
            map_boundary=boundary,map_boundary_quality=bounds,udf_path=str(field.path),udf_resolution_m=field.resolution,
            image_width=width,image_height=height,hfov_deg=hfov_deg,vfov_deg=policy.vfov_deg,camera_offset_body_m=[.46,0.,0.],minimum_image_margin_px=8.,
            route_parameters=route,length_derivation=dict(kind='first_near_or_clear_view_boundary',formula='number of accepted constant-speed approach poses'),
            uniform_sampling=dict(group_size=dict(distribution=('fixed_per_formation' if spec['group_size_policy']=='fixed_per_formation_v2'
                else 'uniform_within_formation'),choices=spec['formation_member_count_choices']),
                formation_type=dict(distribution='uniform',values=list(spec['formation_member_count_choices'])),
                formation_spacing_m=dict(distribution='continuous_uniform',low=spec['formation_spacing_bounds_m'][0],high=spec['formation_spacing_bounds_m'][1]),
                rejection_policy='Full scenario frozen during geometry attempts; failed viewing windows are explicitly rejected'),
            quality=dict(search_attempts=attempt+1,rejection_counts=dict(rejections),minimum_udf_clearance_m=endpoint,
                minimum_chord_clearance_m=chord,minimum_los_udf_clearance_m=min(q['minimum_los_clearance_m'] for q in checks),
                minimum_fov_margin_px=min(q['minimum_fov_margin_px'] for q in checks),
                minimum_camera_forward_depth_m=min(q['minimum_camera_forward_depth_m'] for q in checks),
                minimum_member_separation_m=float(spec['formation_spacing_m']),target_angular_overlap_check=True,
                minimum_projected_bbox_short_side_px=min(q['minimum_projected_bbox_short_side_px'] for q in projected),
                maximum_target_step_error_m=float(np.abs(target_steps-movement['target_step_m']).max()),
                maximum_observer_step_error_m=float(np.abs(observer_steps-movement['navigation_step_m']).max()),
                maximum_observer_yaw_step_deg=yaw_step,all_targets_in_fov_all_frames=True,ceiling_surface_check=True,
                geometric_validation_only=True,actual_rendered_bbox_validation_required=True),
            search_diagnostics=dict(geometry_candidate_index=geometric_candidates+1,policy=version,constructed_search_transitions=movement['maximum_frames']-1,
                discarded_search_transitions=movement['maximum_frames']-n))
        if unoccluded:
            for key in ('visibility_policy','visibility_geometry_contract','clarity_calibration','scene_family_id',
                    'training_sampling_policy','dataset_split_policy','sampling_assignment','sampling_mode','station_sampling_policy',
                    'formation_axis_scales','initial_far_fraction','view_search_diagnostics','observer_elevation_deg',
                    'formation_azimuth_offset_rad','selected_view_candidate_index'):
                meta[key]=copy.deepcopy(spec[key])
            meta['formation_axis_scale_bounds']=copy.deepcopy(spec.get('formation_axis_scale_bounds',[.85,1.15]))
            for key,default in dict(capture_modalities=['rgb','segmentation'],saved_image_modalities=['rgb'],
                    depth_saved=False,depth_required=False,target_position_reference='non_blade_mesh_aabb_v1').items():
                # Early, unpublished v4 specifications predate these explicit
                # fields; replay keeps their geometry and uses the v4 contract.
                meta[key]=copy.deepcopy(spec.get(key,default))
            meta.update(group_occlusion_free_required=True,min_target_bbox_long_side_px=movement['min_target_bbox_long_side_px'],
                min_target_bbox_area_px=movement['min_target_bbox_area_px'],max_observer_attitude_step_deg=30.,
                camera_orientation_body_wxyz=[1.,0.,0.,0.],target_orientation='constant initial motion-heading yaw in NED',
                formation_orientation_planner_azimuth_rad=spec['formation_azimuth_rad'],
                observation_sampling_policy='unoccluded_clear_variable_range_single_frame_v1')
            meta['quality'].update(group_occlusion_free_all_saved_frames=True,maximum_observer_attitude_step_deg=attitude_step,
                minimum_member_projection_gap_px=min(q['minimum_member_projection_gap_px'] for q in projected),
                minimum_projected_bbox_long_side_px=min(q['minimum_projected_bbox_long_side_px'] for q in projected),
                minimum_projected_hull_area_px=min(q['minimum_projected_hull_area_px'] for q in projected))
            if spec.get('sampling_assignment') is not None:
                meta['uniform_sampling'].update(group_size=(dict(distribution='fixed_per_formation',choices=spec['formation_member_count_choices'])
                    if spec['group_size_policy']=='fixed_per_formation_v2' else dict(distribution='assigned_balanced_scene_cell')),
                    formation_type=dict(distribution='assigned_balanced_scene_cell'))
        if expert:
            track_start=next(i for i,f in enumerate(frames) if f['phase']=='track')
            meta.update(expert_follow_policy=copy.deepcopy(spec['expert_follow_policy']),expert_goal=copy.deepcopy(projected[0]['expert_goal']),
                required_qualified_track_frames=spec['required_qualified_track_frames'],expert_success=True,
                expert_kind='causal_current_and_past_state_4D_pose_controller',allow_hold=True,allow_stationary_actions=True,
                max_observer_yaw_step_deg=spec['expert_follow_policy']['max_yaw_rate_deg_s'],
                max_observer_attitude_step_deg=spec['expert_follow_policy']['max_yaw_rate_deg_s'],
                training_phases=['approach','track'],tracking_start_frame=track_start,navigation_steps=track_start,
                navigation_step_count=track_start,navigation_frame_count=track_start,
                navigation_path_length_m=float(observer_steps[:track_start].sum()),
                tracking_frame_count=n-track_start,track_frame_count=n-track_start,tracking_step_count=n-track_start-1,
                tracking_transition_count=n-track_start-1,tracking_path_length_m=float(observer_steps[track_start:].sum()),
                observation_sampling_policy='expert_approach_follow_single_frame_v1',
                following_camera_distance_policy=dict(kind='explicit_goal_distance_band',constant_within_episode=False),
                length_derivation=dict(kind='qualified_expert_follow_duration',minimum_frames=movement['minimum_frames'],maximum_frames=movement['maximum_frames']),
                action_definition='4D source-body displacement in metres plus wrapped yaw delta in degrees; action[t] leads to frame[t+1]',
                controller_information='current target state and already observed backward velocity; declared initial velocity; no future target poses',
                controller_initial_group_velocity_planner_m_s=(movement['target_step_m']*np.array([np.cos(route['initial_motion_heading_planner_rad']),np.sin(route['initial_motion_heading_planner_rad']),0.])).tolist())
            meta['termination'].update(reason='expert_follow_complete',constant_speed_until_last_saved_pose=False,expert_success=True,
                qualified_track_frames=projected[-1]['expert_diagnostics']['consecutive_qualified_track_frames'])
            meta['quality']['maximum_observer_step_error_m']=None
            meta['quality']['maximum_observer_speed_m_s']=float(observer_steps.max())
            meta['quality']['maximum_observer_acceleration_m_s2']=float(np.linalg.norm(np.diff(np.diff(observer,axis=0),axis=0),axis=1).max())
            if spec['expert_follow_policy'].get('trajectory_mode')==FIXED_TRACK_MODE:
                meta.update(training_phases=['track'],expert_kind='scripted_synchronized_fixed_speed_track',
                    allow_hold=False,allow_stationary_actions=False,
                    observation_sampling_policy='fixed_speed_track_only_single_frame_v1',
                    length_derivation=dict(kind='sampled_full_tracking_duration',minimum_frames=movement['minimum_frames'],maximum_frames=movement['maximum_frames']),
                    following_camera_distance_policy=dict(kind='constant_range_track_only',constant_within_episode=True),
                    controller_information='shared prescribed group-center route and fixed observer offset; no causal chase controller')
                meta['termination']['constant_speed_until_last_saved_pose']=True
                meta['quality']['maximum_observer_step_error_m']=float(np.abs(observer_steps-movement['tracking_step_m']).max())
        if spec.get('observer_view_policy'):
            meta['observer_view_policy']=copy.deepcopy(spec['observer_view_policy'])
            meta['observer_fixed_pitch_deg']=spec['observer_fixed_pitch_deg']
            meta['observer_attitude_policy']='zero roll, episode-constant positive pitch, controlled yaw'
            if spec.get('expert_follow_policy',{}).get('trajectory_mode')==FIXED_TRACK_MODE:
                meta['observer_attitude_policy']='zero roll, episode-constant positive pitch and yaw'
            meta['quality']['minimum_camera_to_member_height_gap_m']=min(q['observer_view']['minimum_member_height_gap_m'] for q in projected)
            meta['quality']['center_elevation_deg_bounds']=[min(q['observer_view']['center_elevation_deg'] for q in projected),max(q['observer_view']['center_elevation_deg'] for q in projected)]
        if 'render_quality_policy' in spec:
            meta['render_quality_policy']=copy.deepcopy(spec['render_quality_policy'])
        geometric_candidates+=1;plan=dict(metadata=meta,frames=frames)
        if geometric_candidates<=candidate_offset:
            if route_guidance:route_guidance.replay(geometric_candidates,plan)
            continue
        if accept_plan_callback is not None:
            started=time.perf_counter()
            try:accepted=accept_plan_callback(plan)
            finally:timing['acceptor_seconds']+=time.perf_counter()-started
            if not accepted:
                rejections['radar_station']=rejections.get('radar_station',0)+1;checkpoint(attempt+1)
                if isinstance(accept_plan_callback,JointPlanAcceptor) and accept_plan_callback.report['status']=='budget_exhausted':
                    raise JointPlanningExhausted('Clear-approach station budget exhausted')
                continue
        if progress_callback:progress_callback(attempt+1,dict(rejections))
        return plan
    checkpoint(attempts)
    raise RuntimeError('No safe route for frozen scenario %s after %d attempts; rejections=%s'%(version,attempts,rejections))
