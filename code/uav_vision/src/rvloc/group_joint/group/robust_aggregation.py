"""Permutation-invariant bounded-influence location and observed spatial spread."""
import numpy as np


def aggregate(points,confidence=None):
    points=np.asarray(points,float).reshape(-1,3)
    if len(points)==0:return None
    if not np.isfinite(points).all():raise ValueError('Filter invalid members before aggregation')
    base=np.ones(len(points)) if confidence is None else np.clip(np.asarray(confidence,float),.05,1.)
    center=np.median(points,axis=0)
    distances=np.linalg.norm(points-center,axis=1)
    scale=max(float(np.median(distances)),.25)
    for _ in range(30):
        distance=np.linalg.norm(points-center,axis=1)
        weights=base*np.minimum(1.,1.5*scale/np.maximum(distance,1e-12))
        weights/=weights.sum()
        updated=(weights[:,None]*points).sum(axis=0)
        if np.linalg.norm(updated-center)<1e-9:
            center=updated;break
        center=updated
    residual=points-center
    covariance=(residual*weights[:,None]).T@residual
    values,vectors=np.linalg.eigh(covariance);order=np.argsort(values)[::-1];values=values[order];axis=vectors[:,order[0]]
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    reliable=len(points)>=3 and values[0]>1e-8 and (values[0]-values[1])/values[0]>.05
    return dict(center=center,covariance=covariance,eigenvalues=values,principal_axis=axis,
        principal_axis_valid=bool(reliable),weights=weights,
        bounds_min=np.quantile(points,.05,axis=0),bounds_max=np.quantile(points,.95,axis=0),
        observed_min=points.min(axis=0),observed_max=points.max(axis=0))
