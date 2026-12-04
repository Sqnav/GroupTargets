"""Dynamic directed full graph with deterministic edge-conditioned attention."""
import numpy as np

FEATURE_NAMES=['image_dx','image_dy','ray_angle_rad','appearance_cosine',
    'relative_x','relative_y','relative_z','relative_vx','relative_vy','relative_vz',
    'source_std_trace','target_std_trace','source_association','target_association']


def relation_graph(members):
    n=len(members.ids)
    p=np.nan_to_num(members.positions);v=np.nan_to_num(members.velocities)
    relative=p[None,:,:]-p[:,None,:]
    dv=v[None,:,:]-v[:,None,:]
    velocity_valid=members.velocity_valid[:,None]&members.velocity_valid[None,:]
    dv=np.where(velocity_valid[:,:,None],dv,0.)
    image=members.image_centers[None,:,:]-members.image_centers[:,None,:]
    angle=np.arccos(np.clip(members.rays@members.rays.T,-1,1))
    appearance_finite=np.isfinite(members.appearance).all(axis=1)
    features=np.where(appearance_finite[:,None],members.appearance.astype(float),0.)
    norm=np.linalg.norm(features,axis=1);appearance_valid=(norm[:,None]>1e-8)&(norm[None,:]>1e-8)
    features/=np.maximum(norm[:,None],1e-8)
    cosine=np.clip(features@features.T,-1,1)
    std=np.sqrt(np.maximum(np.trace(np.nan_to_num(members.covariance),axis1=1,axis2=2),0))
    conf=np.clip(members.association_confidence,0,1)
    edge=np.concatenate([image,angle[:,:,None],cosine[:,:,None],relative,dv,
        np.broadcast_to(std[:,None,None],(n,n,1)),np.broadcast_to(std[None,:,None],(n,n,1)),
        np.broadcast_to(conf[:,None,None],(n,n,1)),np.broadcast_to(conf[None,:,None],(n,n,1))],axis=-1)
    valid=members.valid[:,None]&members.valid[None,:]&~np.eye(n,dtype=bool)
    finite=np.isfinite(edge).all(axis=2);valid &= finite
    edge=np.nan_to_num(edge)
    # Fixed, documented kernel; no randomly initialized or trained attention weights.
    score=cosine-.5*(np.linalg.norm(relative,axis=2)/20.)**2-.5*(angle/.35)**2
    score-=.5*np.where(velocity_valid,(np.linalg.norm(dv,axis=2)/5.)**2,0.)
    score-=np.log1p((std[:,None]+std[None,:])/5.)
    score+=np.log(np.maximum(conf[:,None]*conf[None,:],.05))
    weights=np.zeros((n,n))
    for i in range(n):
        js=np.flatnonzero(valid[i])
        if len(js):
            exp=np.exp(score[i,js]-score[i,js].max());weights[i,js]=exp/exp.sum()
    context=np.einsum('ij,ijk->ik',weights,edge) if n else np.empty((0,len(FEATURE_NAMES)))
    return dict(track_ids=members.ids,features=edge,feature_names=FEATURE_NAMES,edge_valid=valid,
        relative_velocity_valid=velocity_valid&valid,appearance_valid=appearance_valid&valid,
        attention=weights,member_context=context,context_valid=valid.any(axis=1),
        attention_kind='fixed edge-conditioned softmax kernel; untrained; no position correction',
        kernel_scales=dict(position_m=20.,velocity_m_s=5.,ray_angle_rad=.35,uncertainty_m=5.))
