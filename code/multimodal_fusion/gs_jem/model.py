"""Continuous ray-depth updates with learned, repeatedly sampled radar patterns.

Ray samples are numerical integration points, never depth classes. Individual
blocks all other-member paths, including observer and shared-node feedback.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from ..localization.model import finite_features, masked_softmax, mlp
from .sampling import sample_field,sample_ray_neighborhood,position_to_ruv,ray_range_bounds,adapt_interval

MODEL_CONTRACT='gsjem_continuous_native_field_iterative_depth_v2'

def _masked(value,mask):return torch.where(mask,value,torch.full_like(value,torch.nan))

def _native_delta(left,right,step,field):
    delta=left-right
    period_u=step[...,1]*field.shape[3];period_v=step[...,2]*field.shape[4]
    delta=torch.stack((delta[...,0],(delta[...,1]+period_u/2).remainder(period_u)-period_u/2,
                       (delta[...,2]+period_v/2).remainder(period_v)-period_v/2),-1)
    return delta/step

class JointRound(nn.Module):
    def __init__(self,h):
        super().__init__();self.h=h
        self.query=nn.Linear(h,h,bias=False);self.key=nn.Linear(h,h,bias=False)
        self.evidence_update=mlp(2*h,h);self.evidence_norm=nn.LayerNorm(h)
        self.observer_update=mlp(3*h,h);self.observer_norm=nn.LayerNorm(h)
        self.member_update=mlp(4*h,h);self.member_norm=nn.LayerNorm(h)
        self.pair_encoder=mlp(2*(14+7),h);self.pair_score=nn.Linear(h,1);self.pair_value=nn.Linear(h,h)
        self.observer_geometry=mlp(2*5,h,1);self.evidence_geometry=mlp(2*4,h,1)
        self.residual_head=mlp(h,h,1);self.sigma_head=mlp(h,h,1)
        for head in (self.residual_head,self.sigma_head):
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)

    def dot(self,left,right):
        return torch.einsum('...h,...h->...',self.query(left),self.key(right))/math.sqrt(self.h)

    def forward(self,inputs,state,local,evidence,observer,unknown,null,position,sigma,
                member_valid,evidence_valid,observer_valid,full):
        b,n,h=state.shape;e=evidence.shape[1]
        coords=torch.nan_to_num(inputs['evidence_coordinates'],nan=0.,posinf=0.,neginf=0.);q=position_to_ruv(position)
        displacement=_native_delta(coords[:,None],q[:,:,None],inputs['radar_axis_step'][:,None,None],inputs['radar_field'])
        geometry=torch.cat((displacement,displacement.norm(dim=-1,keepdim=True)),dim=-1)
        width=1+sigma[:,:,None]/inputs['radar_axis_step'][:,None,0:1].clamp_min(1e-6)
        distance=displacement.square().sum(-1)/width.square()
        geometric_score=self.evidence_geometry(finite_features(geometry)).squeeze(-1)-.5*distance.clamp_max(100)
        score=self.dot(state[:,:,None],evidence[:,None])+geometric_score
        member_edges=member_valid[:,:,None]&evidence_valid[:,None]
        obs_position=torch.nan_to_num(inputs['observer_state'][:,:3])
        oq=position_to_ruv(obs_position);obs_delta=_native_delta(coords,oq[:,None],inputs['radar_axis_step'][:,None],inputs['radar_field'])
        observer_score=self.dot(observer[:,None],evidence)-.5*(obs_delta/2).square().sum(-1).clamp_max(100)
        obs_mask=evidence_valid&observer_valid[:,None]
        unknown_score=self.dot(unknown[None,None],evidence)
        # Individual evidence receives only sensor and navigation information.
        source_member_mask=member_edges.transpose(1,2) if full else torch.zeros((b,e,n),dtype=torch.bool,device=state.device)
        source_score=torch.cat((score.transpose(1,2),observer_score[...,None],unknown_score[...,None]),dim=-1)
        source_mask=torch.cat((source_member_mask,obs_mask[...,None],evidence_valid[...,None]),dim=-1)
        source_attention=masked_softmax(source_score,source_mask)
        sources=torch.cat((state,observer[:,None],unknown[None,None].expand(b,1,-1)),dim=1)
        shared=source_attention@sources
        evidence=self.evidence_norm(evidence+self.evidence_update(torch.cat((evidence,shared),-1)))*evidence_valid[...,None]
        observer_evidence_attention=masked_softmax(observer_score,obs_mask)
        observer_radar=torch.einsum('be,beh->bh',observer_evidence_attention,evidence)
        relative=position-obs_position[:,None];length=relative.norm(dim=-1).clamp_min(1e-8)
        cosine=(relative/length[...,None]*torch.nan_to_num(inputs['ray_direction'])).sum(-1)
        obs_geometry=torch.cat((relative,length[...,None],cosine[...,None]),-1)
        obs_member_score=self.dot(observer[:,None],state)+self.observer_geometry(finite_features(obs_geometry)).squeeze(-1)
        obs_member_mask=member_valid&observer_valid[:,None] if full else torch.zeros_like(member_valid)
        observer_member_attention=masked_softmax(obs_member_score,obs_member_mask)
        observer_members=torch.einsum('bn,bnh->bh',observer_member_attention,state)
        observer=self.observer_norm(observer+self.observer_update(torch.cat((observer,observer_radar,observer_members),-1)))*observer_valid[...,None]
        score=self.dot(state[:,:,None],evidence[:,None])+geometric_score
        obs_score=self.dot(state,observer[:,None])+self.observer_geometry(finite_features(obs_geometry)).squeeze(-1)
        extra=torch.stack((obs_score,self.dot(state,unknown[None,None]),self.dot(state,null[None,None])),-1)
        mask=torch.cat((member_edges,(member_valid&observer_valid[:,None])[...,None],member_valid[...,None],member_valid[...,None]),-1)
        attention=masked_softmax(torch.cat((score,extra),-1),mask)
        context=attention[...,:e]@evidence+attention[...,e,None]*observer[:,None]
        context=context+attention[...,e+1,None]*unknown+attention[...,e+2,None]*null
        pair_valid=inputs['relation_edge_valid'].bool()&member_valid[:,:,None]&member_valid[:,None,:]
        pair_valid=pair_valid&~torch.eye(n,dtype=torch.bool,device=state.device)[None]
        if not full:pair_valid=torch.zeros_like(pair_valid)
        relations=inputs['relation_edges']
        feature_valid=pair_valid[...,None].expand_as(relations).clone()&torch.isfinite(relations)
        feature_valid[...,3]&=inputs['relation_appearance_valid'].bool()
        feature_valid[...,7:10]&=inputs['relation_velocity_valid'].bool()[...,None]
        clean_rel=_masked(relations,feature_valid)
        delta=position[:,None]-position[:,:,None];discrepancy=delta-torch.nan_to_num(clean_rel[...,4:7])
        spread=torch.sqrt(sigma[:,:,None].square()+sigma[:,None].square())
        dynamic=torch.cat((delta,discrepancy,spread[...,None]),-1)
        pair=self.pair_encoder(torch.cat((finite_features(clean_rel),finite_features(_masked(dynamic,pair_valid[...,None]))),-1))
        pair_score=self.dot(state[:,:,None],state[:,None])+self.pair_score(pair).squeeze(-1)
        member_attention=masked_softmax(pair_score,pair_valid)
        peers=member_attention@state+(member_attention[...,None]*self.pair_value(pair)).sum(-2)
        state=self.member_norm(state+self.member_update(torch.cat((state,local,context,peers),-1)))*member_valid[...,None]
        return state,evidence,observer,self.residual_head(state).squeeze(-1),self.sigma_head(state).squeeze(-1),dict(
            evidence_attention=attention,member_evidence_attention=attention[...,:e],
            evidence_source_attention=source_attention,observer_evidence_attention=observer_evidence_attention,
            observer_member_attention=observer_member_attention,member_attention=member_attention)


class GSJEMNetwork(nn.Module):
    def __init__(self,config=None,variant='Full'):
        super().__init__();config={} if config is None else config
        if variant not in ('Full','Individual'):raise ValueError('Continuous GS-JEM variant must be Full or Individual')
        self.variant=variant;self.full=variant=='Full';self.hidden=h=int(config.get('hidden_dim',96))
        self.round_count=int(config.get('joint_rounds',3))
        self.sample_counts=list(config.get('sample_counts',[7+4*i for i in range(self.round_count)]))
        self.settings=dict(minimum_depth_m=float(config.get('minimum_depth_m',.001)),
            initial_sigma_multiplier=float(config.get('initial_sigma_multiplier',3.)),
            min_search_half_width_m=float(config.get('min_search_half_width_m',1.)),
            max_search_half_width_m=float(config.get('max_search_half_width_m',60.)),
            boundary_fraction=float(config.get('boundary_fraction',.8)),expansion_factor=float(config.get('expansion_factor',2.)))
        self.sigma_floor=float(config.get('sigma_floor_m',.1));self.max_residual=float(config.get('max_residual_m',30.))
        self.stop_sigma=float(config.get('refinement_sigma_threshold_m',.3));self.max_step_sigma=float(config.get('residual_sigma_multiplier',3.))
        if h<8 or self.round_count<1 or len(self.sample_counts)!=self.round_count or any(type(x)!=int or x<3 or x%2!=1 for x in self.sample_counts):
            raise ValueError('Positive rounds and odd numerical sample counts >=3 are required')
        if any(not math.isfinite(x) or x<=0 for x in [*self.settings.values(),self.sigma_floor,self.max_residual,self.stop_sigma,self.max_step_sigma]):raise ValueError('Invalid continuous sampling bounds')
        if not 0<self.settings['boundary_fraction']<1 or self.settings['expansion_factor']<=1:raise ValueError('Invalid adaptive expansion policy')
        if self.settings['max_search_half_width_m']<self.settings['min_search_half_width_m']:raise ValueError('Invalid search half-width interval')
        self.roi_encoder=mlp(1024,h);self.member_encoder=mlp(2*26,h);self.group_encoder=mlp(2*40,h);self.member_norm=nn.LayerNorm(h)
        # Complete 40-bin Doppler pattern at seven neighboring native positions.
        self.sample_encoder=mlp(7*40*2+2*4,h);self.local_encoder=mlp(3*h,h);self.iteration_encoder=mlp(2*h+2*2,h)
        self.evidence_encoder=mlp(2*(40+3+1),h);self.observer_encoder=mlp(2*(31+40+1),h)
        self.unknown=nn.Parameter(torch.zeros(h));self.null=nn.Parameter(torch.zeros(h))
        self.rounds=nn.ModuleList(JointRound(h) for _ in range(self.round_count))

    def _groups(self,inputs,member_valid):
        b,n=member_valid.shape
        if not self.full:return inputs['mu'].new_full((b,n,40),float('nan'))
        context=inputs['relation_context'].clone()
        edges=inputs['relation_edge_valid'].bool()&member_valid[:,:,None]&member_valid[:,None]
        motion=(~edges|inputs['relation_velocity_valid'].bool()).all(-1)&edges.any(-1)
        appearance=(~edges|inputs['relation_appearance_valid'].bool()).all(-1)&edges.any(-1)
        context[...,7:10]=_masked(context[...,7:10],motion[...,None]);context[...,3]=_masked(context[...,3],appearance)
        measured=inputs['lomo_center_measurement_covariance'];indices=torch.triu_indices(3,3,device=measured.device)
        measured=_masked(measured[...,indices[0],indices[1]],inputs['lomo_center_covariance_valid'].bool()[...,None])
        return torch.cat((inputs['group_features'],context,measured),-1)

    def forward(self,inputs):
        if any(key.startswith('candidate_') for key in inputs):raise ValueError('Continuous GS-JEM does not accept fixed candidate tensors')
        mu=inputs['mu'];sigma=inputs['sigma'];b,n=mu.shape;dtype=mu.dtype;device=mu.device
        origin=torch.nan_to_num(inputs['ray_origin']);direction=torch.nan_to_num(inputs['ray_direction'])
        valid=inputs['member_valid'].bool()&torch.isfinite(mu)&(mu>0)&torch.isfinite(sigma)&(sigma>0)
        valid=valid&torch.isfinite(inputs['ray_origin']).all(-1)&torch.isfinite(inputs['ray_direction']).all(-1)&((direction.norm(dim=-1)-1).abs()<1e-3)
        depth=torch.where(valid,mu,torch.zeros_like(mu));sigma=torch.where(valid,sigma,torch.full_like(sigma,self.sigma_floor)).clamp_min(self.sigma_floor)
        original_depth=depth;original_sigma=sigma;e=inputs['evidence_coordinates'].shape[1];smax=max(self.sample_counts)
        if n==0:
            return dict(depth_mean_m=depth,depth_std_m=depth,position_3d=origin,localization_valid=valid,depth_residual_m=depth,
                depth_history=depth[...,None].expand(b,0,self.round_count+1),sigma_history=depth[...,None].expand(b,0,self.round_count+1),
                search_bounds_history=depth.new_empty((b,0,self.round_count,2)),sample_depth_history=depth.new_empty((b,0,self.round_count,smax)),
                sample_valid_history=valid.new_empty((b,0,self.round_count,smax)),query_coverage_history=depth.new_empty((b,0,self.round_count,smax)),
                sample_count_history=depth.new_empty((b,0,self.round_count)),search_expanded_history=valid.new_empty((b,0,self.round_count)),
                evidence_attention=depth.new_zeros((b,0,e+3)),member_evidence_attention=depth.new_zeros((b,0,e)),
                evidence_source_attention=depth.new_zeros((b,e,2)),observer_evidence_attention=depth.new_zeros((b,e)),
                observer_member_attention=depth,member_attention=depth.new_zeros((b,0,0)))
        logscale=inputs['radar_log_scale'][:,None,None].expand(b,n,1)
        velocity=inputs.get('member_velocity',depth.new_full((b,n,3),float('nan')))
        velocity_valid=inputs.get('member_velocity_valid',torch.zeros_like(valid)).bool();velocity=_masked(velocity,velocity_valid[...,None])
        own=torch.cat((inputs['geometry'],origin,direction,torch.stack((depth,sigma,inputs['detection_confidence']),-1),
            velocity,velocity_valid[...,None].to(dtype),logscale),-1)
        roi=F.layer_norm(torch.nan_to_num(inputs['roi'],nan=0.,posinf=0.,neginf=0.),(1024,))
        state=self.member_norm(self.roi_encoder(roi)+self.member_encoder(finite_features(own))+self.group_encoder(finite_features(self._groups(inputs,valid))))*valid[...,None]
        profiles=inputs['evidence_profiles'];coords=inputs['evidence_coordinates']
        profile_valid=inputs.get('evidence_profile_valid',torch.isfinite(profiles)).bool()&torch.isfinite(profiles)
        evidence_valid=inputs['evidence_valid'].bool()&torch.isfinite(coords).all(-1)&profile_valid.any(-1)
        profiles=_masked(profiles,profile_valid)
        ev_input=torch.cat((profiles,coords,inputs['radar_log_scale'][:,None,None].expand(b,e,1)),-1)
        evidence=self.evidence_encoder(finite_features(ev_input))*evidence_valid[...,None]
        nav=inputs['observer_state'];nav_mask=inputs['observer_feature_valid'].bool()&torch.isfinite(nav)
        observer_valid=inputs['observer_valid'].bool()&nav_mask[:,:3].all(-1)
        obsprofile,obscoverage=sample_field(inputs,position_to_ruv(torch.nan_to_num(nav[:,:3]))[:,None])
        obsprofile=_masked(obsprofile[:,0],obscoverage[:,0]>1e-6)
        observer=self.observer_encoder(finite_features(torch.cat((_masked(nav,nav_mask),obsprofile,inputs['radar_log_scale'][:,None]),-1)))*observer_valid[...,None]
        lower_domain,upper_domain,domain_valid=ray_range_bounds(inputs,origin,direction,self.settings['minimum_depth_m'])
        domain_valid=domain_valid&valid&(depth>=lower_domain)&(depth<=upper_domain)
        half=(sigma*self.settings['initial_sigma_multiplier']).clamp(self.settings['min_search_half_width_m'],self.settings['max_search_half_width_m'])
        lower=(depth-half).clamp_min(self.settings['minimum_depth_m']);upper=depth+half
        lower=torch.where(domain_valid,torch.maximum(lower,lower_domain),lower);upper=torch.where(domain_valid,torch.minimum(upper,upper_domain),upper)
        histories={'depth_history':[depth],'sigma_history':[sigma],'search_bounds_history':[],
            'sample_depth_history':[],'sample_valid_history':[],'query_coverage_history':[],'sample_count_history':[],'search_expanded_history':[]}
        expanded=torch.zeros_like(valid)
        for iteration,layer in enumerate(self.rounds):
            active=valid if iteration==0 else valid&((sigma>self.stop_sigma)|expanded)
            count=self.sample_counts[iteration];unit=torch.linspace(-1,1,count,device=device,dtype=dtype)
            samples=(lower+upper)[...,None]/2+(upper-lower)[...,None]/2*unit;sample_valid=active[...,None].expand(-1,-1,count)
            power,coverage,_=sample_ray_neighborhood(inputs,origin,direction,samples,active=active)
            coverage=coverage*sample_valid[...,None,None];power=power*(coverage>0)
            sample_valid=sample_valid&(coverage[...,0,:].mean(-1)>1e-6)
            normalized=(samples-depth[...,None])/((upper-lower)/2).clamp_min(1e-5)[...,None]
            coordinates=torch.stack((samples,normalized,depth[...,None].expand_as(samples),sigma[...,None].expand_as(samples)),-1)
            encoded=self.sample_encoder(torch.cat((power.flatten(-2),coverage.flatten(-2),finite_features(coordinates)),-1))*sample_valid[...,None]
            denominator=sample_valid.sum(-1).clamp_min(1)[...,None]
            moments=torch.cat((encoded.sum(-2)/denominator,(encoded*normalized[...,None]).sum(-2)/denominator,
                               (encoded*normalized.square()[...,None]).sum(-2)/denominator),-1)
            local=self.local_encoder(moments)
            iteration_features=torch.stack(((depth-original_depth)/original_sigma,(sigma/original_sigma).log()),-1)
            state=self.iteration_encoder(torch.cat((state,local,finite_features(iteration_features)),-1))*valid[...,None]
            position=origin+depth[...,None]*direction
            state,evidence,observer,increment,log_sigma,associations=layer(inputs,state,local,evidence,observer,self.unknown,self.null,
                position,sigma,valid,evidence_valid,observer_valid,self.full)
            step_limit=(sigma*self.max_step_sigma).clamp(min=.5,max=self.max_residual)
            proposed=(depth+torch.tanh(increment)*step_limit).clamp_min(self.settings['minimum_depth_m'])
            proposed=torch.maximum(original_depth-self.max_residual,torch.minimum(original_depth+self.max_residual,proposed)).clamp_min(self.settings['minimum_depth_m'])
            proposed=torch.where(domain_valid,torch.maximum(lower_domain,torch.minimum(upper_domain,proposed)),proposed)
            depth=torch.where(active,proposed,depth)
            proposed_sigma=(sigma*torch.exp(log_sigma.clamp(-2,2))).clamp(self.sigma_floor,1e4);sigma=torch.where(active,proposed_sigma,sigma)
            new_lower,new_upper,expanded=adapt_interval(depth,sigma,lower,upper,lower_domain,upper_domain,domain_valid,self.settings);expanded=expanded&active
            histories['depth_history'].append(depth);histories['sigma_history'].append(sigma)
            histories['search_bounds_history'].append(torch.stack((lower,upper),-1))
            histories['sample_depth_history'].append(F.pad(samples,(0,smax-count),value=float('nan')))
            histories['sample_valid_history'].append(F.pad(sample_valid,(0,smax-count),value=False))
            histories['query_coverage_history'].append(F.pad(coverage[...,0,:].mean(-1),(0,smax-count)))
            histories['sample_count_history'].append(active.to(dtype)*count);histories['search_expanded_history'].append(expanded)
            lower,upper=new_lower,new_upper
        output={name:torch.stack(values,dim=2) for name,values in histories.items()}
        depth=torch.where(valid,depth,torch.zeros_like(depth));sigma=torch.where(valid,sigma,torch.zeros_like(sigma))
        output.update(depth_mean_m=depth,depth_std_m=sigma,position_3d=torch.where(valid[...,None],origin+depth[...,None]*direction,torch.zeros_like(origin)),
            localization_valid=valid,depth_residual_m=torch.where(valid,depth-original_depth,torch.zeros_like(depth)),**associations)
        return output
