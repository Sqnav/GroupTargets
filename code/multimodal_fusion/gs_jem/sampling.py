"""Differentiable native-grid sampling; interpolation is not super-resolution."""
import torch
from torch.nn import functional as F


def position_to_ruv(position):
    distance=torch.linalg.vector_norm(position,dim=-1).clamp_min(1e-8)
    return torch.stack((distance,position[...,1]/distance,position[...,2]/distance),dim=-1)


def sample_field(inputs, coordinates, query_mask=None):
    """Interpolate all 40 measured Doppler channels at continuous (r,u,v).

    Range is bounded; spatial FFT axes are periodic. Spatial wrap padding lets
    u=.95 interpolate the .875 / -1 native samples without inventing a bin.
    Invalid physical directions and missing corners retain explicit coverage.
    Partial neighborhoods are normalized by coverage, never disguised as zeros.
    """
    field=inputs['radar_field']
    b,c,r,u,v=field.shape
    if c!=40 or inputs['radar_valid'].shape!=field.shape:raise ValueError('Full 40-bin Doppler field and channel validity required')
    shape=coordinates.shape[1:-1]
    q=coordinates.reshape(b,-1,3)
    start=inputs['radar_axis_start'];step=inputs['radar_axis_step']
    if start.shape!=(b,3) or step.shape!=(b,3):raise ValueError('Physical RUV axes must have three entries per frame')
    finite=torch.isfinite(q).all(-1)
    q=torch.nan_to_num(q,nan=0.,posinf=0.,neginf=0.)
    index=(q-start[:,None])/step[:,None]
    geometric=finite&(q[...,0]>1e-8)&(index[...,0]>=0)&(index[...,0]<=r-1)&(q[...,1:].square().sum(-1)<=1+1e-6)
    if query_mask is not None:
        if query_mask.shape!=coordinates.shape[:-1]:raise ValueError('Query mask must match continuous coordinate slots')
        geometric=geometric&query_mask.reshape(b,-1).bool()
    slots=q.shape[1]
    width=int(geometric.sum(-1).max().item())
    if width==0:
        # Keep a zero derivative to query coordinates while avoiding both
        # grid_sample calls and full-volume temporary buffers entirely.
        zero=q.sum()*0
        empty=field.new_zeros((b,*shape,c))+zero
        return empty,empty
    # Compact each frame's active queries, pad only to the largest active count
    # in this batch, and later scatter them back to the public sample layout.
    order=torch.arange(slots,device=q.device)[None].expand(b,-1)
    selected=torch.where(geometric,order,slots).sort(dim=1).values[:,:width]
    present=selected<slots;selected=selected.clamp_max(slots-1)
    index=index.gather(1,selected[...,None].expand(-1,-1,3))
    index=torch.where(present[...,None],index,torch.zeros_like(index))
    grid=torch.stack((index[...,2].remainder(v)*2/v-1,
                      index[...,1].remainder(u)*2/u-1,
                      index[...,0]*2/max(r-1,1)-1),dim=-1)
    # Off-grid points stay off grid; zero padding is accompanied by invalidity.
    grid=grid.reshape(b,-1,1,1,3)
    valid=inputs['radar_valid'].bool()&torch.isfinite(field)
    clean=torch.where(valid,field,torch.zeros_like(field))
    weight=valid.to(field.dtype)
    def wrap(array):
        array=torch.cat((array,array[:,:,:,0:1,:]),dim=3)
        return torch.cat((array,array[:,:,:,:,0:1]),dim=4)
    numerator=F.grid_sample(wrap(clean),grid,mode='bilinear',padding_mode='zeros',align_corners=True)
    coverage=F.grid_sample(wrap(weight),grid,mode='bilinear',padding_mode='zeros',align_corners=True)
    numerator=numerator[:,:, :,0,0].transpose(1,2)
    coverage=coverage[:,:, :,0,0].transpose(1,2)*present[...,None]
    value=torch.where(coverage>1e-6,numerator/coverage.clamp_min(1e-6),torch.zeros_like(numerator))
    indices=selected[...,None].expand(-1,-1,c)
    value=field.new_zeros((b,slots,c)).scatter_add(1,indices,value)
    coverage=field.new_zeros((b,slots,c)).scatter_add(1,indices,coverage)
    return value.reshape(b,*shape,c),coverage.reshape(b,*shape,c)


def sample_ray_neighborhood(inputs, origin, direction, depths, active=None):
    """Seven native-neighbor positions per ray sample, each with all Doppler bins."""
    positions=origin[:,:,None]+depths[...,None]*direction[:,:,None]
    query=position_to_ruv(positions)
    offsets=query.new_tensor([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    neighborhoods=query[...,None,:]+offsets[None,None,None]*inputs['radar_axis_step'][:,None,None,None]
    # Retain the existing member forward-hemisphere query convention. Observer
    # queries call sample_field directly and retain their two-sided convention.
    valid=positions[...,0]>0
    if active is not None:
        if active.shape==depths.shape[:-1]:active=active[...,None].expand_as(depths)
        if active.shape!=depths.shape:raise ValueError('Active ray mask must match members or numerical samples')
        valid=valid&active.bool()
    power,coverage=sample_field(inputs,neighborhoods,valid[...,None].expand_as(neighborhoods[...,0]))
    power=torch.where(coverage>0,power,torch.zeros_like(power))
    return power,coverage,query


def ray_range_bounds(inputs,origin,direction,minimum_depth):
    """Intersection with the native range ball, not a five-hypothesis interval."""
    maximum=(inputs['radar_axis_start'][:,0]+inputs['radar_axis_step'][:,0]*(inputs['radar_field'].shape[2]-1))[:,None]
    projection=(origin*direction).sum(-1)
    discriminant=projection.square()+maximum.square()-origin.square().sum(-1)
    root=discriminant.clamp_min(0).sqrt()
    lower=(-projection-root).clamp_min(minimum_depth)
    upper=-projection+root
    valid=(discriminant>=0)&(upper>lower)&torch.isfinite(upper)
    return lower,upper,valid


def adapt_interval(depth,sigma,lower,upper,domain_lower,domain_upper,domain_valid,config):
    """Expand at a boundary; otherwise tighten around the new continuous state."""
    half=(upper-lower).clamp_min(1e-5)/2
    midpoint=(upper+lower)/2
    expanded=(depth-midpoint).abs()>=float(config['boundary_fraction'])*half
    proposed=(sigma*float(config['initial_sigma_multiplier'])).clamp(
        min=float(config['min_search_half_width_m']),max=float(config['max_search_half_width_m']))
    half=torch.where(expanded,torch.maximum(half*float(config['expansion_factor']),proposed),proposed)
    half=half.clamp_max(float(config['max_search_half_width_m']))
    low=(depth-half).clamp_min(float(config['minimum_depth_m']));high=depth+half
    # Clamp both interval endpoints. Even an external caller proposing a state
    # outside the support cannot turn extrapolation into a claimed valid range.
    low=torch.where(domain_valid,torch.maximum(domain_lower,torch.minimum(low,domain_upper)),low)
    high=torch.where(domain_valid,torch.maximum(domain_lower,torch.minimum(high,domain_upper)),high)
    return low,torch.maximum(high,low),expanded
