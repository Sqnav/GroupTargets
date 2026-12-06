"""Many-to-many candidate/region graph with fixed, transparent kernels."""
import numpy as np
from ..scripts.geometry import wrap_difference

EDGE_NAMES = ['range_distance_bins','doppler_distance_bins','u_distance_bins','v_distance_bins',
    'distance_available_dimensions','window_intersection_bins','window_iou','candidate_covered_fraction',
    'evidence_covered_fraction','shape_cosine','doppler_profile_cosine','observer_region_fraction',
    'lomo_compatibility','relation_compatibility']
ABLATIONS = ['candidate_only','group_and_relation','with_observer','with_background']


def _cells(entry,shape,rd,ae):
    if not entry.get('valid') or 'window_indices' not in entry:return np.empty(0,np.int32)
    indices=[np.unique(np.asarray(a,int)) for a in entry['window_indices']]
    if len(indices)!=4 or any(np.any((a<0)|(a>=n)) for a,n in zip(indices,shape)):
        raise ValueError('Candidate window indices outside radar volume')
    if any(not len(a) for a in indices):return np.empty(0,np.int32)
    r,d,u,v=indices;ri,di=np.nonzero(rd[np.ix_(r,d)]);ui,vi=np.nonzero(ae[np.ix_(u,v)])
    return np.sort(((r[ri]*shape[1]+d[di])[:,None]*(shape[2]*shape[3])+
                   (u[ui]*shape[3]+v[vi])[None,:]).ravel()).astype(np.int32)


def cosine(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);mask=np.isfinite(a)&np.isfinite(b)
    if not mask.any():return np.nan
    aa=a[mask];bb=b[mask];norm=np.linalg.norm(aa)*np.linalg.norm(bb)
    return float(np.clip(aa@bb/norm,-1,1)) if norm>1e-30 else np.nan


def _compatibility(member,position,config):
    """LOMO geometry and DMRG average peer displacement, with validity flags.

    These are descriptive kernels, not a fitted depth score or an assertion
    that every member must lie at the group center.
    """
    lomo=member.get('lomo_state') or {};g=r=np.nan
    if lomo.get('valid') and np.isfinite(position).all():
        center=np.asarray(lomo.get('center'),float);cov=np.asarray(lomo.get('spatial_covariance'),float)
        if center.shape==(3,) and cov.shape==(3,3) and np.isfinite(center).all() and np.isfinite(cov).all():
            cov=(cov+cov.T)/2+np.eye(3)*config['group_covariance_floor_m2']
            eigenvalue,eigenvector=np.linalg.eigh(cov);eigenvalue=np.maximum(eigenvalue,config['group_covariance_floor_m2'])
            offset=(position-center)@eigenvector
            g=float(np.exp(-.5*np.clip(np.sum(offset**2/eigenvalue)/3,0,100)))
            context=np.asarray(member.get('relation_context'),float)
            if member.get('relation_context_valid') and context.shape==(14,) and np.isfinite(context[4:7]).all():
                error=center-position-context[4:7]
                scale2=float(np.trace(cov))+max(float(member.get('depth_std_m') or 0),0)**2
                r=float(np.exp(-.5*np.clip(error@error/max(scale2,1e-12),0,100)))
    return g,r


def build_shared_evidence(record,arrays,regions,observer,config):
    """Preserve all intersecting edges; no one-to-one target assignment.

    The four ablations change deterministic attention/context only. They do
    not change token extraction or turn any candidate into a final position.
    """
    members=record['members'];n=len(members);k=len(arrays['depth_offsets_sigma'])
    tokens=regions['evidence_tokens'];e=len(tokens);shape=tuple(len(arrays[key]) for key in ('range_axis','doppler_axis','u_axis','v_axis'))
    axes=[np.asarray(arrays[key],float) for key in ('range_axis','doppler_axis','u_axis','v_axis')]
    steps=np.asarray([a[1]-a[0] for a in axes]);periods=steps*np.asarray(shape)
    rd=np.asarray(arrays['rd_valid'],bool);ae=np.asarray(arrays['ae_valid'],bool)
    token_cells=[a[m] for a,m in zip(regions['evidence_support_bin_ids'],regions['evidence_support_valid'])]
    obs=np.asarray(observer.get('core_bin_ids',[]),np.int32)
    if np.any((obs<0)|(obs>=np.prod(shape))):raise ValueError('Observer bins outside radar volume')
    obs=np.unique(obs);observer_valid=bool(len(obs))
    observer_overlap=np.asarray([len(np.intersect1d(a,obs,assume_unique=True))/max(len(a),1) for a in token_cells])
    edges=np.full((n,k,e,len(EDGE_NAMES)),np.nan);edge_valid=np.zeros((n,k,e),bool)
    candidate_valid=np.asarray(arrays['candidate_valid'],bool).copy();group_valid=np.zeros((n,k),bool);relation_valid=np.zeros((n,k),bool)
    base=np.zeros((n,k,e));groups=np.ones((n,k));relations=np.ones((n,k))
    union_candidate_cells=[]
    for i,member in enumerate(members):
        if len(member['candidates'])!=k:raise ValueError('Candidate count differs from query tensor')
        for j,entry in enumerate(member['candidates']):
            if not candidate_valid[i,j]:continue
            cells=_cells(entry,shape,rd,ae)
            if not len(cells):candidate_valid[i,j]=False;continue
            union_candidate_cells.append(cells)
            q=np.asarray(arrays['query_r_fD_u_v'][i,j],float)
            position=np.asarray(arrays['candidate_position_3d'][i,j],float)
            g,r=_compatibility(member,position,config)
            group_valid[i,j]=np.isfinite(g);relation_valid[i,j]=np.isfinite(r)
            if np.isfinite(g):groups[i,j]=g
            if np.isfinite(r):relations[i,j]=r
            f=np.asarray(arrays['features'][i,j]);cs=np.r_[f[6],f[7],f[12:16]]
            for t,tcells in enumerate(token_cells):
                overlap=len(np.intersect1d(cells,tcells,assume_unique=True))
                if not overlap:continue
                delta=tokens[t,:4]-q
                for dim in range(1,4):delta[dim]=wrap_difference(tokens[t,dim],q[dim],periods[dim])
                delta=delta/steps
                # Native full-D search deliberately has no trusted velocity
                # hypothesis: do not smuggle it into a distance score.
                if not entry.get('doppler_prior_used') or not record['radar_processing'].get('physical_velocity_axis_verified',False):delta[1]=np.nan
                shape_similarity=cosine(cs,regions['evidence_shape'][t])
                profile_similarity=cosine(arrays['doppler_profile_power'][i,j],regions['evidence_doppler_profile'][t])
                fraction=overlap/max(len(tcells),1)
                edges[i,j,t]=np.r_[delta,np.isfinite(delta).sum(),overlap,overlap/(len(cells)+len(tcells)-overlap),
                    overlap/len(cells),fraction,shape_similarity,profile_similarity,observer_overlap[t],g,r]
                edge_valid[i,j,t]=True
                # Fixed bounded descriptive response weight. It is not a
                # calibrated membership probability or a candidate selector.
                contrast=np.clip(tokens[t,11],0,60)/60
                similarity=(.5+.5*max(profile_similarity,0)) if np.isfinite(profile_similarity) else .5
                similarity*=((.5+.5*max(shape_similarity,0)) if np.isfinite(shape_similarity) else .5)
                base[i,j,t]=fraction*(.25+.75*contrast)*similarity
    member_access=edge_valid.any(axis=1) # [member,evidence], candidate duplicates count once
    member_degree=member_access.sum(axis=0).astype(np.int32)
    candidate_degree=edge_valid.sum(axis=(0,1)).astype(np.int32)
    member_union=np.unique(np.concatenate(union_candidate_cells)) if union_candidate_cells else np.empty(0,np.int32)
    covered=np.unique(np.r_[member_union,obs])
    unexplained=np.asarray([len(np.setdiff1d(a,covered,assume_unique=True))/max(len(a),1) for a in token_cells])
    unaccessed=(member_degree==0)&(observer_overlap==0)
    weights=np.zeros((len(ABLATIONS),n,k,e));null=np.ones((len(ABLATIONS),n,k));contexts=np.zeros((len(ABLATIONS),n,k,tokens.shape[1]))
    auxiliary=np.zeros((len(ABLATIONS),n,k,2))
    # Auxiliary node tokens summarize overlapping retained response regions;
    # they do not estimate physically separable observer/background power.
    auxiliary_tokens=np.zeros((2,tokens.shape[1]));auxiliary_valid=np.zeros(2,bool)
    for node,importance in enumerate((observer_overlap,unexplained)):
        if importance.sum()>0:
            auxiliary_tokens[node]=importance@tokens/importance.sum();auxiliary_valid[node]=True
    for variant in range(len(ABLATIONS)):
        score=base.copy()
        if variant>=1:score*=groups[:,:,None]*relations[:,:,None]
        if variant>=2:score/=1+observer_overlap[None,None,:]
        slack=np.full((n,k),config['null_evidence_weight'])
        if variant>=3 and e:slack*=1+float(unexplained.mean())
        node_score=np.zeros((n,k,2))
        if variant>=2 and observer_valid and e:
            # A candidate accesses the observer node only through region
            # overlap in its own retained many-to-many neighborhood.
            node_score[:,:,0]=np.sum(base*observer_overlap[None,None,:],axis=2)
        if variant>=3 and e:
            node_score[:,:,1]=np.sum(base*unexplained[None,None,:],axis=2)
        total=score.sum(axis=2)+node_score.sum(axis=2)+slack
        weights[variant]=np.divide(score,total[:,:,None],out=np.zeros_like(score),where=total[:,:,None]>0)
        auxiliary[variant]=np.divide(node_score,total[:,:,None],out=np.zeros_like(node_score),where=total[:,:,None]>0)
        null[variant]=slack/total
        contexts[variant]=np.einsum('ike,ef->ikf',weights[variant],tokens)
        contexts[variant]+=np.einsum('ika,af->ikf',auxiliary[variant],auxiliary_tokens)
    valid_counts=candidate_valid.sum(axis=1)
    member_context=np.divide(np.sum(contexts*candidate_valid[None,:,:,None],axis=2),valid_counts[None,:,None],
        out=np.zeros((len(ABLATIONS),n,tokens.shape[1])),where=valid_counts[None,:,None]>0)
    ambiguity=np.zeros((n,k))
    context_valid=edge_valid.any(axis=2)
    if e:
        last=weights[-1];combined=np.concatenate([last,auxiliary[-1],null[-1,:,:,None]],axis=2)
        ambiguity=-np.sum(np.where(combined>0,combined*np.log(np.maximum(combined,1e-300)),0),axis=2)/np.log(e+3)
    stats=dict(evidence_node_count=e,candidate_count=int(candidate_valid.sum()),
        candidate_evidence_edge_count=int(edge_valid.sum()),
        candidate_evidence_connectivity=float(edge_valid.sum()/max(int(candidate_valid.sum()),1)),
        multi_member_evidence_degree=float(member_degree.mean()) if e else 0.,
        shared_by_multiple_members_fraction=float(np.mean(member_degree>=2)) if e else 0.,
        observer_evidence_overlap=float(observer_overlap.mean()) if e and observer_valid else None,
        observer_overlapping_evidence_fraction=float(np.mean(observer_overlap>0)) if e and observer_valid else None,
        unexplained_evidence_ratio=float(np.mean(unaccessed)) if e else None,
        unexplained_region_bin_fraction=float(unexplained.mean()) if e else None,
        mean_candidate_ambiguity=float(ambiguity[context_valid].mean()) if context_valid.any() else None)
    ablation_stats={name:dict(mean_null_weight=float(null[a][candidate_valid].mean()) if candidate_valid.any() else None,
        mean_evidence_attention_mass=float(weights[a][candidate_valid].sum(axis=-1).mean()) if candidate_valid.any() else None,
        mean_observer_attention_mass=float(auxiliary[a,:,:,0][candidate_valid].mean()) if candidate_valid.any() else None,
        mean_background_attention_mass=float(auxiliary[a,:,:,1][candidate_valid].mean()) if candidate_valid.any() else None,
        mean_context_norm=float(np.linalg.norm(member_context[a],axis=1).mean()) if n else None,
        observer_node_enabled=a>=2,background_node_enabled=a>=3) for a,name in enumerate(ABLATIONS)}
    return dict(candidate_evidence_edges=edges,candidate_evidence_edge_valid=edge_valid,
        candidate_evidence_edge_names=np.asarray(EDGE_NAMES),candidate_evidence_attention=weights,
        candidate_null_weight=null,candidate_evidence_context=contexts,member_evidence_context=member_context,
        candidate_auxiliary_attention=auxiliary,auxiliary_node_tokens=auxiliary_tokens,
        auxiliary_node_names=np.asarray(['observer_support','background_unknown']),auxiliary_node_valid=auxiliary_valid,
        member_evidence_context_valid=context_valid.any(axis=1),candidate_evidence_context_valid=context_valid,
        ablation_names=np.asarray(ABLATIONS),
        candidate_valid=candidate_valid,group_compatibility_valid=group_valid,relation_compatibility_valid=relation_valid,
        member_evidence_access=member_access,evidence_member_degree=member_degree,evidence_candidate_degree=candidate_degree,
        observer_support_bin_ids=obs,observer_support_valid=np.asarray(observer_valid),
        observer_evidence_overlap=observer_overlap,background_evidence=unaccessed,
        background_unexplained_bin_fraction=unexplained,ambiguity_scores=ambiguity,ambiguity_valid=context_valid,
        statistics=stats,ablation_statistics=ablation_stats)
