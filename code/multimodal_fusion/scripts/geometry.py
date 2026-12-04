"""Candidate hypotheses in one explicitly verified radar/base_local frame."""
import numpy as np

C=299792458.


def wrap_difference(a,b,period):
    return (np.asarray(a)-b+period/2)%period-period/2


def candidates(origin,direction,mu,sigma,velocity,velocity_valid,offsets,carrier_hz,minimum_depth=.001):
    mu=float(mu) if mu is not None else np.nan;sigma=float(sigma) if sigma is not None else np.nan
    if velocity is None and not velocity_valid:velocity=[np.nan]*3
    origin=np.asarray(origin,float);direction=np.asarray(direction,float);velocity=np.asarray(velocity,float)
    if origin.shape!=(3,) or direction.shape!=(3,) or not np.isfinite(origin).all() or not np.isfinite(direction).all():
        raise ValueError('Invalid camera ray')
    if not np.isclose(np.linalg.norm(direction),1.,rtol=0,atol=1e-5):raise ValueError('A unit visual ray is required')
    if velocity.shape!=(3,):raise ValueError('Expected three-dimensional velocity')
    available=bool(velocity_valid and np.isfinite(velocity).all());wave=C/carrier_hz
    result=[]
    for k,offset in enumerate(offsets):
        rho=float(mu+offset*sigma);p=origin+rho*direction;r=float(np.linalg.norm(p));reason=[]
        if not np.isfinite(mu) or not np.isfinite(sigma) or sigma<=0:reason.append('invalid_visual_depth_or_sigma')
        if not np.isfinite(rho) or rho<minimum_depth:reason.append('nonpositive_depth')
        if not np.isfinite(r) or r<=1e-10:reason.append('zero_or_invalid_radar_range')
        if np.isfinite(p).all() and p[0]<=0:reason.append('outside_forward_hemisphere')
        uv=p[1:]/r if r>1e-10 and np.isfinite(r) else np.full(2,np.nan)
        if not np.isfinite(uv).all() or uv@uv>1.+1e-10:reason.append('outside_direction_cosine_disk')
        vr=float(p@velocity/r) if available and r>1e-10 and np.isfinite(r) else None
        fd=-2*vr/wave if vr is not None else None
        result.append(dict(index=k,offset_sigma=float(offset),depth_m=rho,position=p,
            query=np.array([r,np.nan if fd is None else fd,*uv]),radial_velocity_m_s=vr,
            velocity_prior_available=fd is not None,geometry_valid=not reason,reasons=reason))
    return result


def verify_same_base(visual,hdf5):
    origin=np.asarray(visual['origin_ned'],float);basis=np.asarray(visual['basis_columns_in_ned'],float)
    if origin.shape!=(3,) or basis.shape!=(3,3) or not np.allclose(basis.T@basis,np.eye(3),atol=1e-8):
        raise ValueError('Invalid V2G base_local transform')
    if not np.allclose(origin,hdf5['station_position_ned_m'],rtol=0,atol=1e-6):
        raise ValueError('V2G and radar have different base_local origins')
    if not np.allclose(basis,hdf5['array_basis_in_ned'],rtol=0,atol=1e-8):
        raise ValueError('V2G and radar have different base_local axes')
