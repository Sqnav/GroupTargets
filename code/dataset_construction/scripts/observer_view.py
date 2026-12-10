"""Frozen below-group viewing contract, shared by planning and capture validation.

NED positions use positive z down. Positive body pitch points the rigid camera
upward. Pitch is constant within an episode, so xyz/yaw actions remain complete.
Historical episodes without this contract retain their original attitudes.
"""
import copy
import numpy as np
from group_visibility import quaternion_matrix,yaw_pitch_quaternion

VERSION='below_group_fixed_pitch_v1'


def view_policy(value):
    raw=value.get('observer_view_policy')
    if raw is None:return None
    if (not isinstance(raw,dict) or set(raw)!={'version','pitch_bounds_deg','center_elevation_bounds_deg','minimum_height_gap_m','scope'}
            or raw.get('version')!=VERSION or raw.get('scope')!='all_saved_frames'):
        raise ValueError('Invalid frozen observer look-up policy')
    pitch=np.asarray(raw['pitch_bounds_deg'],float);elevation=np.asarray(raw['center_elevation_bounds_deg'],float)
    gap=raw['minimum_height_gap_m']
    if (pitch.shape!=(2,) or elevation.shape!=(2,) or not np.isfinite([*pitch,*elevation,gap]).all()
            or not 0<elevation[0]<=pitch[0]<=pitch[1]<=elevation[1]<80 or gap<=0):
        raise ValueError('Look-up requires positive pitch, elevation and camera-to-member height gap')
    return copy.deepcopy(raw)


def fixed_pitch(spec):
    policy=view_policy(spec)
    if policy is None:return 0.
    degree=float(spec.get('observer_fixed_pitch_deg',float('nan')))
    if not policy['pitch_bounds_deg'][0]<=degree<=policy['pitch_bounds_deg'][1]:
        raise ValueError('Observer fixed pitch differs from its frozen look-up bounds')
    return float(np.deg2rad(degree))


def relative_axis(spec):
    az=float(spec['observer_initial_azimuth_rad']);pitch=fixed_pitch(spec)
    return np.array([np.cos(az)*np.cos(pitch),np.sin(az)*np.cos(pitch),-np.sin(pitch)])


def validate_fixed_attitude(spec,orientation,tolerance_deg=.05):
    rotation=quaternion_matrix(orientation)
    yaw=float(np.arctan2(rotation[1,0],rotation[0,0]))
    expected=quaternion_matrix(yaw_pitch_quaternion(yaw,fixed_pitch(spec)))
    angle=np.rad2deg(np.arccos(np.clip((np.trace(expected.T@rotation)-1)/2,-1,1)))
    if angle>tolerance_deg:raise ValueError('Observer roll/pitch differs from its frozen constant attitude')


def validate_view(spec,camera,orientation,group,tolerance_m=0.):
    policy=view_policy(spec)
    if policy is None:return None
    camera=np.asarray(camera,float);group=np.asarray(group,float)
    if (camera.shape!=(3,) or group.ndim!=2 or group.shape[1]!=3 or not len(group)
            or not np.isfinite(camera).all() or not np.isfinite(group).all()):
        raise ValueError('Finite camera and member positions required for look-up validation')
    delta=group.mean(axis=0)-camera
    gap=float(np.min(camera[2]-group[:,2]))
    elevation=float(np.rad2deg(np.arctan2(-delta[2],np.linalg.norm(delta[:2]))))
    optical_up=float(-quaternion_matrix(orientation)[2,0])
    low,high=policy['center_elevation_bounds_deg']
    angle_tolerance=float(np.rad2deg(np.arctan2(2*tolerance_m,max(np.linalg.norm(delta),1e-9))))
    if gap<policy['minimum_height_gap_m']-2*tolerance_m or not low-angle_tolerance<=elevation<=high+angle_tolerance or optical_up<=0:
        raise ValueError('Observer must remain below every member with an upward-looking camera')
    return dict(minimum_member_height_gap_m=gap,center_elevation_deg=elevation,
        camera_optical_elevation_deg=float(np.rad2deg(np.arcsin(np.clip(optical_up,-1,1)))))
