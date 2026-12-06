"""Two capacity-matched ray-depth models with one shared-evidence switch.

All tensors are padded by frame: B=batch, N=members, K=candidates, E=regions.
Inputs contain observations only. Labels are deliberately a separate loss API.
B1 restricts evidence feedback and member interaction to the current member;
B2 pools members accessing a region, then propagates over shared-region links.
Both models receive identical group, observer, background and local evidence.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def finite_features(value, valid=None, compress=True):
    """Encode missingness explicitly; fixed transforms do not fit on DEV."""
    finite=torch.isfinite(value)
    if valid is not None:finite=finite&valid.bool()
    clean=torch.where(finite,value,torch.zeros_like(value))
    if compress:clean=torch.sign(clean)*torch.log1p(torch.abs(clean))
    clean=torch.clamp(clean,-30.,30.)
    return torch.cat((clean,finite.to(value.dtype)),dim=-1)


def masked_softmax(scores,mask,dim=-1):
    """Empty neighborhoods have zero mass; caller supplies an explicit null."""
    mask=mask.bool()
    if scores.shape[dim]==0:return torch.zeros_like(scores)
    safe=scores.masked_fill(~mask,-torch.finfo(scores.dtype).max)
    weights=torch.softmax(safe,dim=dim)*mask.to(scores.dtype)
    return weights/weights.sum(dim=dim,keepdim=True).clamp_min(1e-12)


def mlp(size,hidden,output=None):
    return nn.Sequential(nn.Linear(size,hidden),nn.SiLU(),nn.Linear(hidden,hidden if output is None else output))


class LocalizationNetwork(nn.Module):
    """Group-aware Shared Evidence Localization Network (B1/B2).

    Required input keys:
      roi [...,1024], geometry [...,12], group_features [...,20], relation_context [...,14];
      mu/sigma/member_valid [B,N], ray_origin/ray_direction [B,N,3];
      candidate_depth/candidate_valid [B,N,K], candidate_features [B,N,K,24];
      evidence_tokens [B,E,29], evidence_valid [B,E];
      edge_features [B,N,K,E,14], edge_valid [B,N,K,E];
      auxiliary_tokens [B,2,29], auxiliary_valid [B,2].
    Optional detection_confidence [B,N], doppler_verified [B], and feature-valid
    masks preserve explicit unknowns. Evidence tokens remain mixed power.
    """
    def __init__(self,variant='B1',config=None):
        super().__init__();config={} if config is None else config
        if variant not in ('B1','B2'):raise ValueError('Only B1 and B2 are trained; B0 is the frozen visual baseline')
        self.variant=variant;self.hidden=int(config.get('hidden_dim',96));self.group_dim=int(config.get('group_dim',20))
        self.minimum_depth=float(config.get('minimum_depth_m',.001));self.sigma_floor=float(config.get('sigma_floor_m',.1))
        self.max_residual=float(config.get('max_residual_m',30.));self.residual_sigma_multiplier=float(config.get('residual_sigma_multiplier',3.))
        if self.hidden<8 or min(self.minimum_depth,self.sigma_floor,self.max_residual,self.residual_sigma_multiplier)<=0:
            raise ValueError('Invalid localization model dimensions or physical bounds')
        h=self.hidden
        self.roi_encoder=mlp(1024,h)
        self.member_encoder=mlp(2*(12+self.group_dim+14+3+3+3),h)
        self.member_norm=nn.LayerNorm(h)
        self.candidate_encoder=mlp(2*(24+3),h)
        self.evidence_encoder=mlp(2*29,h)
        self.edge_encoder=mlp(2*14,h)
        self.edge_score=nn.Linear(h,1)
        self.evidence_update=mlp(2*h,h)
        self.candidate_query=nn.Linear(h,h,bias=False)
        self.evidence_key=nn.Linear(h,h,bias=False)
        self.null_evidence=nn.Parameter(torch.zeros(h))
        self.auxiliary_type=nn.Parameter(torch.zeros(2,h))
        self.candidate_fusion=mlp(2*h,h)
        self.member_query=nn.Linear(h,h,bias=False)
        self.member_key=nn.Linear(h,h,bias=False)
        self.member_value=nn.Linear(h,h,bias=False)
        self.member_update=mlp(2*h,h)
        self.candidate_score=nn.Linear(h,1)
        self.residual_head=mlp(h,h,1)
        self.sigma_head=mlp(h,h,1)
        # Residuals start at zero; candidate probabilities start from the visual
        # prior. Learned interaction gradients begin after the first update.
        nn.init.zeros_(self.candidate_score.weight);nn.init.zeros_(self.candidate_score.bias)
        nn.init.zeros_(self.residual_head[-1].weight);nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.zeros_(self.sigma_head[-1].weight);nn.init.zeros_(self.sigma_head[-1].bias)

    def forward(self,inputs):
        mu=inputs['mu'];sigma=inputs['sigma'];b,n=mu.shape
        rho_candidates=inputs['candidate_depth'];k=rho_candidates.shape[-1]
        if k<1:raise ValueError('At least one candidate slot is required')
        if n==0:
            return dict(depth_mean_m=mu,depth_std_m=sigma,position_3d=inputs['ray_origin'],
                candidate_probability=mu.new_zeros((b,0,k)),depth_residual_m=mu,
                localization_valid=inputs['member_valid'].bool(),candidate_valid=inputs['candidate_valid'].bool())
        origin=inputs['ray_origin'];direction=inputs['ray_direction']
        ray_norm=torch.linalg.vector_norm(torch.nan_to_num(direction),dim=-1)
        member_valid=inputs['member_valid'].bool()&torch.isfinite(mu)&(mu>0)&torch.isfinite(sigma)&(sigma>0)
        member_valid &= torch.isfinite(origin).all(-1)&torch.isfinite(direction).all(-1)&((ray_norm-1).abs()<1e-3)
        safe_mu=torch.where(member_valid,mu,torch.zeros_like(mu))
        safe_sigma=torch.where(member_valid,sigma,torch.full_like(sigma,self.sigma_floor)).clamp_min(self.sigma_floor)
        confidence=inputs.get('detection_confidence',torch.ones_like(mu))
        features=torch.cat((inputs['geometry'],inputs['group_features'],inputs['relation_context'],origin,direction,
            torch.stack((safe_mu,safe_sigma,confidence),dim=-1)),dim=-1)
        roi=torch.nan_to_num(inputs['roi'],nan=0.,posinf=0.,neginf=0.)
        roi=F.layer_norm(roi,(roi.shape[-1],))
        member=self.member_norm(self.roi_encoder(roi)+self.member_encoder(finite_features(features)))
        member=member*member_valid[...,None]
        candidate_valid=inputs['candidate_valid'].bool()&member_valid[...,None]&torch.isfinite(rho_candidates)&(rho_candidates>0)
        offsets=(torch.nan_to_num(rho_candidates)-safe_mu[...,None])/safe_sigma[...,None]
        local=inputs['candidate_features'].clone()
        verified=inputs.get('doppler_verified',torch.zeros(b,dtype=torch.bool,device=mu.device)).bool()
        if verified.ndim!=1 or len(verified)!=b:raise ValueError('doppler_verified must have one flag per frame')
        # These four slots condition observations on a velocity hypothesis. A
        # measured Doppler spread/profile is still allowed as an FFT feature.
        local[..., [9,17,20,21]]=torch.where(verified[:,None,None,None],local[..., [9,17,20,21]],torch.nan)
        candidate_input=torch.cat((local,torch.stack((rho_candidates,offsets,safe_sigma[...,None].expand(-1,-1,k)),dim=-1)),dim=-1)
        candidate=member[:,:,None,:]+self.candidate_encoder(finite_features(candidate_input))
        candidate=candidate*candidate_valid[...,None]
        token=inputs['evidence_tokens'];e=token.shape[1]
        evidence_valid=inputs['evidence_valid'].bool()&torch.isfinite(token).all(-1)
        evidence=self.evidence_encoder(finite_features(token))*evidence_valid[...,None]
        edges=inputs['edge_features'].clone()
        edges[...,1]=torch.where(verified[:,None,None,None],edges[...,1],torch.nan)
        edge_valid=inputs['edge_valid'].bool()&candidate_valid[...,None]&evidence_valid[:,None,None,:]
        access=edge_valid.any(dim=2)
        # Distinct members count once even when all five candidates hit the same
        # region. In B1 every evidence update sees only the current member.
        if self.variant=='B2':
            source=torch.einsum('bne,bnh->beh',access.to(member.dtype),member)
            source=source/access.sum(dim=1).clamp_min(1)[...,None]
            updated=evidence+self.evidence_update(torch.cat((evidence,source),dim=-1))
            updated=updated[:,None,:,:].expand(-1,n,-1,-1)
        else:
            expanded=evidence[:,None,:,:].expand(-1,n,-1,-1)
            source=member[:,:,None,:].expand(-1,-1,e,-1)
            updated=expanded+self.evidence_update(torch.cat((expanded,source),dim=-1))
        q=self.candidate_query(candidate)
        score=torch.einsum('bnkh,bneh->bnke',q,self.evidence_key(updated))/math.sqrt(self.hidden)
        score=score+self.edge_score(self.edge_encoder(finite_features(edges))).squeeze(-1)
        auxiliary_tokens=inputs['auxiliary_tokens']
        auxiliary_valid=inputs['auxiliary_valid'].bool()&torch.isfinite(auxiliary_tokens).all(-1)
        auxiliary=self.evidence_encoder(finite_features(auxiliary_tokens))+self.auxiliary_type[None]
        # Observer/background are common input tokens for both model variants.
        aux_score=torch.einsum('bnkh,bah->bnka',q,self.evidence_key(auxiliary))/math.sqrt(self.hidden)
        null=self.null_evidence[None,None,None,:].expand(b,n,1,-1)
        null_score=torch.einsum('bnkh,bnah->bnka',q,self.evidence_key(null))/math.sqrt(self.hidden)
        all_score=torch.cat((score,aux_score,null_score),dim=-1)
        all_mask=torch.cat((edge_valid,auxiliary_valid[:,None,None,:].expand(-1,n,k,-1)&candidate_valid[...,None],candidate_valid[...,None]),dim=-1)
        attention=masked_softmax(all_score,all_mask)
        context=torch.einsum('bnke,bneh->bnkh',attention[...,:e],updated)
        context=context+torch.einsum('bnka,bah->bnkh',attention[...,e:e+2],auxiliary)
        context=context+attention[...,-1,None]*self.null_evidence
        candidate=self.candidate_fusion(torch.cat((candidate,context),dim=-1))*candidate_valid[...,None]
        pooled=candidate.sum(dim=2)/candidate_valid.sum(dim=2).clamp_min(1)[...,None]
        pooled=member+pooled
        links=torch.eye(n,dtype=torch.bool,device=mu.device)[None].expand(b,-1,-1)
        if self.variant=='B2':links=links|(torch.einsum('bne,bme->bnm',access.float(),access.float())>0)
        links=links&member_valid[:,:,None]&member_valid[:,None,:]
        member_score=torch.einsum('bnh,bmh->bnm',self.member_query(pooled),self.member_key(pooled))/math.sqrt(self.hidden)
        member_attention=masked_softmax(member_score,links)
        peer_context=member_attention@self.member_value(pooled)
        state=pooled+self.member_update(torch.cat((pooled,peer_context),dim=-1))
        logits=self.candidate_score(torch.tanh(candidate+state[:,:,None,:])).squeeze(-1)-.5*offsets.clamp(-20,20).square()
        probability=masked_softmax(logits,candidate_valid)
        base=(probability*torch.nan_to_num(rho_candidates,nan=0.,posinf=0.,neginf=0.)).sum(dim=-1)
        base=torch.where(candidate_valid.any(-1),base,safe_mu)
        bound=(safe_sigma*self.residual_sigma_multiplier).clamp(min=.5,max=self.max_residual)
        residual=torch.tanh(self.residual_head(state).squeeze(-1))*bound
        predicted=(base+residual).clamp_min(self.minimum_depth)
        predicted_sigma=(safe_sigma*torch.exp(self.sigma_head(state).squeeze(-1).clamp(-4,4))).clamp(min=self.sigma_floor,max=1e4)
        # Invalid rows remain explicit through the mask; zeros are storage fillers.
        predicted=torch.where(member_valid,predicted,torch.zeros_like(predicted))
        predicted_sigma=torch.where(member_valid,predicted_sigma,torch.zeros_like(predicted_sigma))
        position=torch.nan_to_num(origin)+predicted[...,None]*torch.nan_to_num(direction)
        position=torch.where(member_valid[...,None],position,torch.zeros_like(position))
        return dict(depth_mean_m=predicted,depth_std_m=predicted_sigma,position_3d=position,
            candidate_probability=probability,depth_residual_m=torch.where(member_valid,residual,torch.zeros_like(residual)),
            localization_valid=member_valid,candidate_valid=candidate_valid,
            member_attention=member_attention,evidence_attention=attention)
