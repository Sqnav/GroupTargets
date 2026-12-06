"""Physical-mask-aware 4D local response regions from existing mixed power."""
from itertools import product
import numpy as np
from scipy.ndimage import maximum_filter
from ..scripts.geometry import wrap_difference

TOKEN_NAMES = [*(f'peak_{x}' for x in ('range_m','doppler_hz','u','v')),
    *(f'centroid_{x}' for x in ('range_m','doppler_hz','u','v')),
    'maximum_power','mean_power','integrated_power_bin_sum','contrast_db','background_median_power',
    *(f'extent_{x}' for x in ('range_m','doppler_hz','u','v')),
    *(f'covariance_{a}_{b}' for a,b in ((0,0),(0,1),(0,2),(0,3),(1,1),(1,2),(1,3),(2,2),(2,3),(3,3))),
    'valid_bin_fraction','normalized_entropy']
TOKEN_SIZE = len(TOKEN_NAMES)


def validate_config(config):
    c = dict(config)
    for key in ('maximum_evidence_regions','plot_episodes','plot_frames'):
        if type(c[key]) is not int or c[key] < 1: raise ValueError('Invalid ' + key)
    if type(c['maximum_edges_per_candidate']) is not int or c['maximum_edges_per_candidate'] != 0:
        raise ValueError('Evidence edges must remain many-to-many; maximum_edges_per_candidate must be 0')
    for key in ('peak_half_width_bins','region_half_width_bins'):
        if len(c[key]) != 4 or any(type(x) is not int or not 0 <= x <= 4 for x in c[key]):
            raise ValueError('Invalid bounded 4D window ' + key)
    for key in ('minimum_peak_contrast_db','minimum_peak_relative_db','minimum_peak_power',
                'power_floor','null_evidence_weight','group_covariance_floor_m2'):
        if not np.isfinite(c[key]): raise ValueError('Nonfinite ' + key)
    for key in ('power_floor','null_evidence_weight','group_covariance_floor_m2'):
        if c[key] <= 0: raise ValueError('Expected positive ' + key)
    if c['minimum_peak_power'] < 0 or c['minimum_peak_relative_db'] > 0: raise ValueError('Invalid peak threshold')
    return c


def support_ids(center, half, shape, valid):
    """Range is bounded; Doppler/u/v are native periodic FFT coordinates."""
    indices = []
    for dim,(index,width,n) in enumerate(zip(center,half,shape)):
        a = np.arange(index-width,index+width+1)
        indices.append(a[(a>=0)&(a<n)] if dim == 0 else np.unique(a % n))
    grids = np.meshgrid(*indices,indexing='ij')
    ids = np.ravel_multi_index(tuple(x.ravel() for x in grids),shape)
    return np.sort(ids[valid.ravel()[ids]]).astype(np.int32), int(np.prod([len(i) for i in indices]))


def extract_regions(power, axes, rd_valid, ae_valid, config):
    """Peaks are mixed-response regions, never assumed to identify one UAV.

    Reading one native float32 frame is 5 MiB. No FFT, interpolation, CFAR
    target count, or GT-dependent region generation occurs here.
    """
    c=validate_config(config); power=np.asarray(power)
    shape=tuple(map(len,axes))
    if power.shape != shape or power.ndim != 4: raise ValueError('Power/physical axis shape mismatch')
    if not np.isfinite(power).all() or np.any(power<0): raise ValueError('Expected finite nonnegative linear power')
    valid=np.asarray(rd_valid,bool)[:,:,None,None]&np.asarray(ae_valid,bool)[None,None,:,:]
    if valid.shape != shape: raise ValueError('Radar mask shape mismatch')
    values=power[valid].astype(float); background=float(np.median(values)) if len(values) else 0.
    maximum=float(values.max()) if len(values) else 0.
    threshold=max(c['minimum_peak_power'],background*10**(c['minimum_peak_contrast_db']/10),
                  maximum*10**(c['minimum_peak_relative_db']/10))
    working=np.where(valid,power,-np.inf)
    filtered=maximum_filter(working,size=tuple(2*x+1 for x in c['peak_half_width_bins']),
                            mode=('constant','wrap','wrap','wrap'),cval=-np.inf)
    ids=np.flatnonzero(valid&(power>0)&(power>=threshold)&(working==filtered))
    # Stable power/flat-index order collapses equal-valued peak plateaus.
    order=np.lexsort((ids,-power.ravel()[ids].astype(float))); ids=ids[order]
    selected=[]; suppressed=np.zeros(shape,bool)
    for index in ids:
        if suppressed.ravel()[index]: continue
        center=np.asarray(np.unravel_index(index,shape))
        selected.append(center)
        nms,_=support_ids(center,c['peak_half_width_bins'],shape,valid)
        suppressed.ravel()[nms]=True
        if len(selected)>=c['maximum_evidence_regions']:break
    extent_limit=int(np.prod([min(n,2*h+1) for n,h in zip(shape,c['region_half_width_bins'])]))
    n=len(selected); token=np.full((n,TOKEN_SIZE),np.nan); cov=np.zeros((n,4,4)); extent=np.zeros((n,4))
    cell_ids=np.full((n,extent_limit),-1,np.int32); cell_valid=np.zeros(cell_ids.shape,bool)
    profiles=np.full((n,shape[1]),np.nan); bin_stds=np.zeros((n,4)); peak_fraction=np.zeros(n)
    steps=np.asarray([a[1]-a[0] for a in axes]); periods=np.asarray(shape)*steps
    for j,center in enumerate(selected):
        cells,count=support_ids(center,c['region_half_width_bins'],shape,valid)
        coordinates=np.stack(np.unravel_index(cells,shape),axis=1)
        peak=np.asarray([axes[d][center[d]] for d in range(4)])
        physical=np.column_stack([np.asarray(axes[d])[coordinates[:,d]] for d in range(4)])
        offsets=physical-peak
        for dim in range(1,4):offsets[:,dim]=wrap_difference(physical[:,dim],peak[dim],periods[dim])
        p=power.ravel()[cells].astype(float);total=float(p.sum());weights=p/total
        delta=weights@offsets;centroid=peak+delta
        for dim in range(1,4):centroid[dim]=(centroid[dim]-axes[dim][0])%periods[dim]+axes[dim][0]
        centered=offsets-delta;cov[j]=(centered*weights[:,None]).T@centered
        extent[j]=np.ptp(offsets,axis=0)+steps;bin_stds[j]=np.sqrt(np.maximum(np.diag(cov[j]),0))/steps
        peak_fraction[j]=float(p.max()/total)
        entropy=-float(np.sum(weights[weights>0]*np.log(weights[weights>0])))/np.log(len(p)) if len(p)>1 else 0.
        # Local halo gives a region-specific contrast; global median only sets
        # the predeclared extraction threshold.
        halo,_=support_ids(center,[min(h+1,4) for h in c['region_half_width_bins']],shape,valid)
        halo=np.setdiff1d(halo,cells,assume_unique=True)
        bg=float(np.median(power.ravel()[halo])) if len(halo) else background
        contrast=10*np.log10((float(p.max())+c['power_floor'])/(bg+c['power_floor']))
        triangle=cov[j][np.triu_indices(4)]
        token[j]=np.r_[peak,centroid,p.max(),p.mean(),total,contrast,bg,extent[j],triangle,len(cells)/max(count,1),entropy]
        cell_ids[j,:len(cells)]=cells;cell_valid[j,:len(cells)]=True
        for d in np.unique(coordinates[:,1]): profiles[j,d]=float(p[coordinates[:,1]==d].mean())
    union=np.unique(cell_ids[cell_valid]);total_power=float(values.sum())
    return dict(evidence_tokens=token,evidence_token_valid=np.isfinite(token).all(axis=1),
        evidence_peak_indices=np.asarray(selected,np.int32).reshape(n,4),evidence_covariance=cov,
        evidence_extent=extent,evidence_support_bin_ids=cell_ids,evidence_support_valid=cell_valid,
        evidence_doppler_profile=profiles,evidence_shape=np.c_[peak_fraction,token[:,-1],bin_stds],
        evidence_token_names=np.asarray(TOKEN_NAMES),
        extraction_statistics=dict(evidence_node_count=n,peak_plateau_candidates=len(ids),
            region_limit_reached=n==c['maximum_evidence_regions'],threshold_power=threshold,
            global_background_median_power=background,total_valid_power_bin_sum=total_power,
            retained_region_union_power_bin_sum=float(power.ravel()[union].sum()) if len(union) else 0.,
            valid_bin_count=int(valid.sum()),retained_region_union_bin_count=len(union)))
