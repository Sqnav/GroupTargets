"""GT supervision is consumed here, outside the observation-only forward path."""
import torch
from torch.nn import functional as F


def localization_loss(output,labels,config=None):
    """Huber projected ray-depth + stable Gaussian NLL, optionally 3D Huber.

    target_depth=(GT position-ray_origin) dot ray_direction, never norm(GT-o).
    Returns differentiable total and scalar terms; trainer skips count==0.
    """
    config={} if config is None else config
    target=labels['target_depth'];pred=output['depth_mean_m'];sigma=output['depth_std_m']
    valid=labels['matched'].bool()&output['localization_valid'].bool()&torch.isfinite(target)&(target>0)
    valid &= torch.isfinite(pred)&torch.isfinite(sigma)&(sigma>0)
    count=int(valid.sum().item())
    if not count:
        zero=pred.sum()*0.
        return zero,dict(huber=zero,nll=zero,position_huber=zero,count=0)
    delta=float(config.get('huber_delta_m',1.))
    if delta<=0:raise ValueError('huber_delta_m must be positive')
    huber=F.huber_loss(pred[valid],target[valid],delta=delta)
    nll=F.gaussian_nll_loss(pred[valid],target[valid],sigma[valid].square(),full=False,eps=1e-6)
    position_huber=pred.sum()*0.
    if 'gt_position' in labels:
        positional=valid&torch.isfinite(labels['gt_position']).all(-1)
        if positional.any():position_huber=F.huber_loss(output['position_3d'][positional],labels['gt_position'][positional],delta=delta)
    total=float(config.get('lambda_huber',1.))*huber+float(config.get('lambda_nll',.05))*nll+float(config.get('lambda_position',0.))*position_huber
    return total,dict(huber=huber,nll=nll,position_huber=position_huber,count=count)
