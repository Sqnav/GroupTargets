"""Scalar longitudinal uncertainty calibration with explicit fit provenance."""
import hashlib
import numpy as np


def partition(names,fraction=.5):
    ordered=sorted(names,key=lambda name:hashlib.sha256(('phase15-calibration:'+name).encode()).hexdigest())
    if len(ordered)<2:raise ValueError('Need at least two episodes for calibration/diagnostic separation')
    count=max(1,min(len(ordered)-1,int(len(ordered)*fraction)))
    return ordered[:count],ordered[count:]


def calibrate(mu,sigma,target,episodes):
    z=np.abs(np.asarray(mu)-np.asarray(target))/np.asarray(sigma)
    if not len(z) or not np.isfinite(z).all():raise ValueError('Invalid calibration samples')
    # Upper empirical quantile; never narrow an already conservative interval.
    q=min(1.,np.ceil((len(z)+1)*.95)/len(z))
    scale=max(1.,float(np.quantile(z,q,method='higher'))/1.96)
    return dict(method='empirical_absolute_standardized_residual_q95',scale=scale,
        sample_count=len(z),fit_episode_ids=sorted(episodes),nominal_coverage=.95,
        raw_coverage=float(np.mean(z<=1.96)),calibrated_fit_coverage=float(np.mean(z<=1.96*scale)),
        limitation='marginal calibration; correlated episode frames do not provide an IID coverage guarantee')
