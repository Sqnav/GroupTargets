"""Robust group state from valid observations or explicit forecast members."""
import numpy as np


def covariance_matrix(value,size=3,floor=1e-9):
    matrix=np.asarray(value,float)
    if matrix.shape!=(size,size) or not np.isfinite(matrix).all():
        raise ValueError(f'Expected a finite {size} by {size} covariance')
    matrix=(matrix+matrix.T)*.5
    values,vectors=np.linalg.eigh(matrix)
    if values.min() < -1e-6*max(float(abs(values).max()),1.):
        raise ValueError('Covariance must be positive semidefinite')
    return (vectors*np.maximum(values,floor))@vectors.T


def robust_location(points,reliability,scale_floor=5.):
    """Permutation-invariant Huber location and its final normalized weights."""
    points=np.asarray(points,float).reshape(-1,3);base=np.asarray(reliability,float)
    if base.shape!=(len(points),) or not len(points) or not np.isfinite(points).all() or not np.isfinite(base).all():
        raise ValueError('Robust location requires finite nonempty aligned observations')
    base=np.clip(base,0.,1.)
    if base.sum()<=1e-12:base=np.ones_like(base)
    center=np.median(points,axis=0)
    scale=max(float(scale_floor),float(np.median(np.linalg.norm(points-center,axis=1))))
    for _ in range(40):
        distance=np.linalg.norm(points-center,axis=1)
        weights=base*np.minimum(1.,1.5*scale/np.maximum(distance,1e-12))
        weights/=weights.sum();updated=weights@points
        if np.linalg.norm(updated-center)<1e-9:center=updated;break
        center=updated
    return center,weights


def empty_group():
    return dict(valid=False,member_count=0,observed_member_count=0,center=None,velocity=None,acceleration=None,
        spatial_covariance=None,center_covariance=None,velocity_covariance=None,acceleration_covariance=None,
        extent=None,bounds_min=None,bounds_max=None,principal_axes=None,principal_axes_valid=False,
        shape_valid=False,eigenvalues=None,reliability=0.,velocity_valid=False,acceleration_valid=False,
        velocity_member_count=0,acceleration_member_count=0,aggregation_weights=[],
        covariance_semantics='spatial_covariance is member spread; uncertainty uses sum(w_i P_i), with a shared-camera position floor; conservative for fixed weights with arbitrary cross-member correlation, not certified for data-dependent robust weights',
        cross_member_covariance='not explicitly estimated; members can share camera and fusion observation errors',
        scope='valid current observations only, or separately requested forecast baseline; no GT initialization')


def aggregate_group(members,config=None):
    """Keep spatial spread separate from conservative engineering uncertainty.

    For fixed nonnegative weights summing to one, sum(w_i P_i) bounds the
    covariance of the weighted mean even with arbitrary unknown cross-member
    correlations (weighted Jensen inequality). The usual sum(w_i**2 P_i)
    would incorrectly assume independent member observation errors.
    Our robust weights depend on observations, so this
    is an engineering bound rather than a certified coverage guarantee.
    """
    config={} if config is None else config
    floor=float(config.get('shared_camera_error_floor_m',.5))
    scale=float(config.get('group_huber_scale_m',5.))
    minimum=int(config.get('minimum_group_members',1))
    active=[m for m in members if m.get('valid',True) and np.isfinite(m['position_3d']).all() and m.get('reliability',0.)>0]
    if len(active)<minimum:return empty_group()
    reliability=np.array([m['reliability'] for m in active],float)
    points=np.array([m['position_3d'] for m in active],float)
    center,weights=robust_location(points,reliability,scale)
    offsets=points-center;spatial=(offsets*weights[:,None]).T@offsets
    covariance=np.array([covariance_matrix(m['position_covariance']) for m in active])
    center_covariance=np.einsum('n,nij->ij',weights,covariance)+np.eye(3)*floor**2
    values,vectors=np.linalg.eigh(spatial);order=np.argsort(values)[::-1];values=values[order];vectors=vectors[:,order]
    for column in range(3):
        if vectors[np.argmax(abs(vectors[:,column])),column]<0:vectors[:,column]*=-1
    # A right-handed frame; signs remain geometrically ambiguous and are not IDs.
    if np.linalg.det(vectors)<0:vectors[:,-1]*=-1
    shape_valid=len(active)>=3 and values[0]>1e-8
    axes_valid=bool(shape_valid and min(values[0]-values[1],values[1]-values[2])>max(values[0]*.05,1e-8))
    low=np.quantile(points,.05,axis=0);high=np.quantile(points,.95,axis=0)
    result=dict(valid=True,member_count=len(active),observed_member_count=sum(bool(m.get('observed')) for m in active),
        center=center,spatial_covariance=spatial,center_covariance=center_covariance,
        bounds_min=low,bounds_max=high,extent=high-low,extent_kind='world-axis 5th-to-95th percentile span',
        principal_axes=vectors,principal_axes_valid=axes_valid,shape_valid=bool(shape_valid),eigenvalues=values,
        reliability=float(weights@reliability),aggregation_weights=weights,
        covariance_semantics='member spread and uncertainty are separate; uncertainty uses sum(w_i P_i), with a shared-camera position floor; conservative for fixed weights with arbitrary cross-member correlation, not certified for data-dependent robust weights',
        cross_member_covariance='not explicitly estimated; members can share camera and fusion observation errors',
        shared_camera_error_floor_m=floor,
        scope='explicit raw-CV forecast members' if all(m.get('forecast_only',False) for m in active) else 'valid current raw fusion observations only')
    for field,valid_key,covariance_key in (('velocity','velocity_valid','velocity_covariance'),('acceleration','acceleration_valid','acceleration_covariance')):
        rows=[m for m in active if m.get(valid_key,False) and np.isfinite(m.get(field,[np.nan]*3)).all()]
        if rows:
            value,w=robust_location([m[field] for m in rows],[m['reliability'] for m in rows],scale)
            cov=np.array([covariance_matrix(m.get(covariance_key,np.eye(3)*100.)) for m in rows])
            result.update({field:value,valid_key:True,covariance_key:np.einsum('n,nij->ij',w,cov),field+'_member_count':len(rows)})
        else:result.update({field:None,valid_key:False,covariance_key:None,field+'_member_count':0})
    return result


def group_and_lomo(members,config=None):
    """Every peer state is computed with the queried member excluded."""
    group=aggregate_group(members,config);lomo={}
    for member in members:
        identifier=member['world_track_id']
        peers=[other for other in members if other['world_track_id']!=identifier]
        state=aggregate_group(peers,config)
        state.update(excluded_world_track_id=identifier,peer_count=state['member_count'])
        lomo[identifier]=state
    return group,lomo


def serializable(value):
    if isinstance(value,np.ndarray):return serializable(value.tolist())
    if isinstance(value,np.generic):return serializable(value.item())
    if isinstance(value,dict):return {str(k):serializable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serializable(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value
