"""Hard map margins for full UAV envelopes in the exact cached map AABB."""
import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SIGN=np.array([1.,-1.,-1.])

def policy(field,target_radius):
    configured=json.loads((ROOT/'configs/dataset_config.json').read_text()).get('map_boundary',{})
    minimum=np.asarray(field.minimum,dtype=float)
    maximum=np.asarray(getattr(field,'maximum',minimum+np.asarray(field.grid.shape)*field.resolution),dtype=float)
    return dict(version=1,source='exact UDF metadata min_xyz/max_xyz; no padded grid extent',
        coordinate_system='planner XYZ; AirSim NED -> [x,-y,-z]',
        minimum_xyz_m=minimum.tolist(),maximum_xyz_m=maximum.tolist(),
        horizontal_margin_m=float(configured.get('horizontal_margin_m',100.)),
        preferred_horizontal_margin_m=float(configured.get('preferred_horizontal_margin_m',150.)),
        preferred_search_attempts=int(configured.get('preferred_search_attempts',20000)),
        vertical_margin_m=float(configured.get('vertical_margin_m',6.)),
        envelope_radius_m=max(1.5,float(target_radius)),
        scope='all target and observer model envelopes, every frame and connecting segment',
        segment_guarantee='axis-aligned inset box is convex; all straight frame transitions stay inside')

def validate_points_ned(points,settings,tolerance=1e-6):
    pts=np.asarray(points,dtype=float).reshape(-1,3)*SIGN
    lower=np.asarray(settings['minimum_xyz_m'],dtype=float);upper=np.asarray(settings['maximum_xyz_m'],dtype=float)
    radius=float(settings['envelope_radius_m']);margin=float(settings['horizontal_margin_m']);vertical=float(settings['vertical_margin_m'])
    if not np.isfinite(pts).all() or not np.isfinite([*lower,*upper,radius,margin,vertical]).all() or np.any(lower>=upper) or radius<0 or margin<0 or vertical<0:
        raise ValueError('Invalid map boundary policy or coordinates')
    clearance=np.minimum(pts-lower,upper-pts)-radius
    xy=float(clearance[:,:2].min());z=float(clearance[:,2].min())
    if xy<margin-tolerance or z<vertical-tolerance:
        raise ValueError(f'Map boundary margin violated: horizontal={xy:.3f}m (required {margin:g}m), vertical={z:.3f}m (required {vertical:g}m)')
    return dict(minimum_horizontal_envelope_clearance_m=xy,minimum_vertical_envelope_clearance_m=z)

def validate_trajectory(plan):
    settings=plan['metadata'].get('map_boundary')
    if settings is None:return None
    points=np.concatenate([np.asarray([f['group_positions_ned'] for f in plan['frames']]).reshape(-1,3),np.asarray([f['observer_reference_ned'] for f in plan['frames']])])
    return validate_points_ned(points,settings)
