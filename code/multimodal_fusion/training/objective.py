"""Dense masked reductions, equivalent to the original Huber/Gaussian NLL."""
import torch
from torch.nn import functional as F


def sums(output,labels,config):
    pred=output['depth_mean_m'];sigma=output['depth_std_m'];target=labels['target_depth']
    valid=(labels['matched'].bool() & output['localization_valid'].bool()
           & torch.isfinite(target) & (target>0) & torch.isfinite(pred)
           & torch.isfinite(sigma) & (sigma>0))
    safe_pred=torch.where(valid,pred,torch.zeros_like(pred))
    safe_target=torch.where(valid,target,torch.zeros_like(target))
    safe_sigma=torch.where(valid,sigma,torch.ones_like(sigma))
    delta=float(config.get('huber_delta_m',1.))
    huber=F.huber_loss(safe_pred,safe_target,delta=delta,reduction='none')
    nll=F.gaussian_nll_loss(safe_pred,safe_target,safe_sigma.square(),
                            full=False,eps=1e-6,reduction='none')
    position=output['position_3d'];gt=labels['gt_position']
    positional=valid & torch.isfinite(gt).all(-1)
    safe_position=torch.where(positional[...,None],position,torch.zeros_like(position))
    safe_gt=torch.where(positional[...,None],gt,torch.zeros_like(gt))
    pos=F.huber_loss(safe_position,safe_gt,delta=delta,reduction='none')
    rmse_valid=(labels['matched'].bool() & output['localization_valid'].bool()
                & torch.isfinite(gt).all(-1))
    error=torch.where(rmse_valid[...,None],position-torch.nan_to_num(gt),torch.zeros_like(position))
    return (huber.sum(),nll.sum(),pos.sum(),valid.sum(),positional.sum(),error.square().sum())


def weighted_loss(parts,counts,config,world=1):
    h,n,p,*_=parts
    count,position_count=counts.unbind()
    return world*(float(config['lambda_huber'])*h/count.clamp_min(1)
                  +float(config['lambda_nll'])*n/count.clamp_min(1)
                  +float(config.get('lambda_position',0))*p/(3*position_count.clamp_min(1)))


def metric_sums(parts,counts,config,frames):
    h,n,p,count,_,squared=parts
    # Original epoch metrics weight each batch's position Huber by depth count.
    pos=p*counts[0]/(3*counts[1].clamp_min(1))
    total=config['lambda_huber']*h+config['lambda_nll']*n+config.get('lambda_position',0)*pos
    return torch.stack((total,h,n,pos,squared,count.to(h.dtype),h.new_tensor(frames))).detach().double()
