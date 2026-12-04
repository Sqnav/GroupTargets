import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import GEOMETRY_DIM


class DepthHead(nn.Module):
    def __init__(self, sigma_floor_m=.1):
        super().__init__()
        self.sigma_floor_m = sigma_floor_m
        self.roi_projection = nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,256),nn.GELU())
        self.geometry_encoder = nn.Sequential(nn.Linear(GEOMETRY_DIM,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
        self.head = nn.Sequential(nn.Linear(320,128),nn.GELU(),nn.Linear(128,2))

    def forward(self, roi, geometry):
        output = self.head(torch.cat([self.roi_projection(roi),self.geometry_encoder(geometry)],dim=-1))
        mu = F.softplus(output[:,0])*50. + 1e-3
        sigma = F.softplus(output[:,1])*10. + self.sigma_floor_m
        return mu,sigma


def loss_terms(mu,sigma,target,config):
    huber = F.huber_loss(mu,target,delta=config['huber_delta_m'])
    nll = (.5*((target-mu)/sigma).square()+sigma.log()+.5*math.log(2*math.pi)).mean()
    return config['lambda_huber']*huber+config['lambda_nll']*nll, huber, nll


@torch.inference_mode()
def localize(model,roi,geometry,origins,directions):
    """No GT input: return ray depth, longitudinal std and world NED position."""
    mu,sigma = model(roi,geometry)
    return mu,sigma,origins+mu[:,None]*directions
