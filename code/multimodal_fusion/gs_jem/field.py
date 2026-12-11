"""Native mixed-radar fields with full Doppler support and no member proposals.

Normalization and shared node selection only depend on the measured volume.
Local continuous queries always retain the complete field, including regions
that were not selected as shared summary nodes.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from ..scripts.common import sha_file
from ..scripts.geometry import verify_same_base
from ..scripts.radar import RadarVolume


def encode_field(power, valid, axes, evidence_nodes=64):
    """Convert R,D,U,V power into D,R,U,V channels without dropping Doppler."""
    power=np.asarray(power,np.float32);valid=np.asarray(valid,bool)
    if power.shape!=(128,40,16,16) or valid.shape!=power.shape:
        raise ValueError('Continuous field requires native [128,40,16,16] power and validity')
    if evidence_nodes<1 or evidence_nodes>32768:raise ValueError('Invalid evidence node limit')
    if not np.isfinite(power[valid]).all() or np.any(power[valid]<0):
        raise ValueError('Joint power must be finite nonnegative linear power')
    positive=power[valid & (power>0)]
    scale=max(float(np.median(positive)) if len(positive) else 1.,1e-30)
    # float64 division avoids overflow in extreme but finite physical powers.
    safe=np.where(valid,power,0)
    normalized=np.log1p(np.maximum(safe,0).astype('f8')/scale).astype('f4')
    field=np.ascontiguousarray(normalized.transpose(1,0,2,3))
    mask=np.ascontiguousarray(valid.transpose(1,0,2,3))
    # Sum all native Doppler channels. This is selection of shared summaries,
    # never a hypothesis-conditioned Doppler slice or a target radar detection.
    score=np.where(valid,power,0).sum(axis=1,dtype=np.float64)
    usable=valid.any(axis=1)
    maxima=(score==maximum_filter(np.where(usable,score,-np.inf),size=3,mode='constant',cval=-np.inf)) & usable & (score>0)
    indices=np.flatnonzero(maxima)
    order=np.lexsort((indices,-score.reshape(-1)[indices]))
    selected=[];suppressed=np.zeros(score.shape,bool)
    for flat in indices[order]:
        cell=np.unravel_index(int(flat),score.shape)
        if suppressed[cell]:continue
        selected.append(cell)
        slices=tuple(slice(max(0,c-1),min(size,c+2)) for c,size in zip(cell,score.shape))
        suppressed[slices]=True
        if len(selected)==evidence_nodes:break
    count=len(selected);coordinates=np.zeros((evidence_nodes,3),np.float32)
    profiles=np.zeros((evidence_nodes,40),np.float32);profile_valid=np.zeros((evidence_nodes,40),bool);node_valid=np.zeros(evidence_nodes,bool)
    r,u,v=(np.asarray(axes[i],float) for i in (0,2,3))
    for i,(ri,ui,vi) in enumerate(selected):
        coordinates[i]=[r[ri],u[ui],v[vi]];profiles[i]=field[:,ri,ui,vi];profile_valid[i]=mask[:,ri,ui,vi];node_valid[i]=True
    return dict(radar_field=field,radar_valid=mask,
        radar_axis_start=np.asarray([r[0],u[0],v[0]],np.float32),
        radar_axis_step=np.asarray([r[1]-r[0],u[1]-u[0],v[1]-v[0]],np.float32),
        radar_doppler_axis=np.asarray(axes[1],np.float32),radar_log_scale=np.asarray(np.log(scale),np.float32),
        evidence_coordinates=coordinates,evidence_profiles=profiles,evidence_profile_valid=profile_valid,evidence_valid=node_valid)


def read_field(path,coordinate,evidence_nodes=64,expected_receipt=None):
    path=Path(path);receipt=json.loads(path.with_suffix('.json').read_text())
    if expected_receipt is not None and receipt!=expected_receipt:
        raise ValueError('Radar receipt changed before field extraction')
    if receipt.get('schema')!='radar_joint_power_v2' or receipt.get('window')!='rectangular':
        raise ValueError('Expected original rectangular native radar power')
    if sha_file(path)!=receipt.get('h5_sha256'):raise ValueError('Radar HDF5 differs from its published SHA')
    with RadarVolume(path,{'slab_cache_entries':1}) as radar:
        verify_same_base(coordinate,radar.attrs)
        for key in ('schema','fingerprint','source_iq_sha256','frame_idx','window'):
            if radar.attrs.get(key)!=receipt.get(key):raise ValueError('Radar HDF5/receipt identity differs: '+key)
        power=np.asarray(radar.joint,np.float32)
        valid=np.broadcast_to(radar.rd[:,:,None,None]&radar.ae[None,None],power.shape)
        return encode_field(power,valid,radar.axes,evidence_nodes)
