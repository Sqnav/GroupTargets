"""Continuous minimum-spacing geometry and immutable historical 5m checks."""
import numpy as np
POLICY='fixed_nearest_neighbor_5m'
GEOMETRY_VERSION='fixed_spacing_v1'
SPACING_M=5.0
SAMPLED_POLICY='sampled_minimum_spacing_v2'
SAMPLED_GEOMETRY_VERSION='continuous_ten_formations_v2'

def sampling_metadata(low=4.,high=8.):
    return dict(distribution='continuous_uniform',low=float(low),high=float(high),meaning='minimum pairwise centre distance; other nearest-neighbour distances may be larger')

def validate_metadata(metadata):
    policy=metadata.get('formation_spacing_policy')
    if policy is None:return False
    if policy==SAMPLED_POLICY:
        from formation_counts import HORIZONTAL_GEOMETRY_VERSION
        if metadata.get('formation_geometry_version') not in (SAMPLED_GEOMETRY_VERSION,HORIZONTAL_GEOMETRY_VERSION):
            raise ValueError('Unsupported continuous formation geometry version')
        value=float(metadata.get('formation_spacing_m',float('nan')))
        bounds=metadata.get('formation_spacing_bounds_m',[4.,8.])
        if len(bounds)!=2 or not np.isfinite([*bounds,value]).all() or not 0<bounds[0]<bounds[1] or not bounds[0]<=value<=bounds[1]:
            raise ValueError('Sampled formation spacing differs from its frozen positive interval')
        return True
    if policy!=POLICY:raise ValueError('Unsupported formation spacing policy')
    if metadata.get('formation_geometry_version')!=GEOMETRY_VERSION:raise ValueError('Unsupported fixed formation geometry version')
    value=float(metadata.get('formation_spacing_m',float('nan')))
    if not np.isfinite(value) or abs(value-SPACING_M)>1e-9:raise ValueError('Fixed nearest-neighbor formation_spacing_m must equal 5m')
    return True

def validate_nearest_neighbours(metadata,positions,tolerance=1e-6):
    if not validate_metadata(metadata):return None
    points=np.asarray(positions,dtype=float)
    if points.ndim not in (2,3) or points.shape[-1]!=3 or points.shape[-2]<2 or not np.isfinite(points).all():
        raise ValueError('Formation spacing requires finite group positions')
    from formation_counts import HORIZONTAL_GEOMETRY_VERSION
    if metadata.get('formation_geometry_version')==HORIZONTAL_GEOMETRY_VERSION and np.any(np.ptp(points[...,2],axis=-1)>2*tolerance):
        raise ValueError('Horizontal formation members must have the same geometric-center height')
    distance=np.linalg.norm(points[..., :,None,:]-points[...,None,:,:],axis=-1)
    ids=np.arange(points.shape[-2]);distance[...,ids,ids]=np.inf
    nearest=distance.min(axis=-1);expected=float(metadata['formation_spacing_m'])
    measured=nearest.min(axis=-1) if metadata.get('formation_spacing_policy')==SAMPLED_POLICY else nearest
    error=np.abs(measured-expected)
    if np.any(error>tolerance):raise ValueError(f'Frozen formation spacing violated: expected {expected:.6f}m, maximum error {error.max():.6f}m')
    return dict(spacing_policy=metadata['formation_spacing_policy'],declared_spacing_m=expected,
        minimum_member_nearest_distance_m=float(nearest.min()),maximum_member_nearest_distance_m=float(nearest.max()),maximum_spacing_error_m=float(error.max()))

def declared_legacy_bounds(metadata):
    declared=metadata.get('uniform_sampling',{}).get('formation_spacing_m',{})
    try:
        low=float(declared['low']);high=float(declared['high'])
        if declared.get('distribution')=='continuous_uniform' and np.isfinite([low,high]).all() and 0<low<high:return low,high
    except (KeyError,TypeError,ValueError):pass
    raise ValueError('Legacy formation_spacing_m must declare valid continuous_uniform bounds')
