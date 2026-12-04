import hashlib
import io
import json
from pathlib import Path
import numpy as np
import torch
from ...layout import result_path
from ..features import validate_episode,digest
from ..model import DepthHead
from ..partitions import read_splits,validation_key
from uav_vision.scripts.dinov3_detector import sha256


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


class FeatureStore:
    def __init__(self,baseline):
        self.baseline=result_path(baseline)
        self.run=json.loads((self.baseline/'run_config.json').read_text())
        self.config=self.run['config'];self.root=Path(self.config['data_root'])
        self.protocol=json.loads((self.root/'protocol.json').read_text())
        self.splits=read_splits(self.root,self.protocol,self.config)
        self.cache=self.baseline/'features'/self.run['feature_fingerprint'][:16]
        manifest=json.loads((self.cache/'manifest.json').read_text())
        if digest(manifest['binding'])!=self.run['feature_fingerprint']:raise ValueError('Feature manifest hash mismatch')
        if manifest['binding']['protocol_sha256']!=sha256(self.root/'protocol.json'):raise ValueError('Published protocol changed')
        if manifest['binding']['splits']!=self.splits:raise ValueError('Full published episode splits required')
        if manifest['binding']['detector_sha256']!=sha256(self.config['detector_weights']):raise ValueError('Frozen detector changed')
        self.detector_sha=manifest['binding']['detector_sha256']

    def episode(self,name):
        if name not in self.splits['train']+self.splits[validation_key(self.splits)]:raise ValueError('TEST access prohibited in Phase 1.5')
        meta,frames=validate_episode(self.root,name,self.protocol)
        path=self.cache/f'{name}.pt';raw=path.read_bytes();receipt=json.loads(path.with_suffix('.json').read_text())
        if hashlib.sha256(raw).hexdigest()!=receipt['sha256'] or receipt['fingerprint']!=self.run['feature_fingerprint']:
            raise ValueError('Feature cache mismatch '+name)
        return torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False),meta,frames

    def tensors(self,names):
        rows=[self.episode(name)[0] for name in names]
        return {key:torch.cat([r[key][r['matched']] for r in rows]) for key in ('roi','geometry','rho')}


def load_head(path,device):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    if saved.get('schema') not in ('visual_ray_depth_head_v1','phase15_oof_depth_v1'):raise ValueError('Unrecognized depth checkpoint')
    model=DepthHead(saved['config']['sigma_floor_m']).to(device)
    model.load_state_dict(saved['model'],strict=True);model.requires_grad_(False).eval()
    return model,saved


@torch.inference_mode()
def predict(model,data,device):
    mu=[];sigma=[]
    for start in range(0,len(data['roi']),1024):
        m,s=model(data['roi'][start:start+1024].to(device),data['geometry'][start:start+1024].to(device))
        mu.append(m.cpu().numpy());sigma.append(s.cpu().numpy())
    return (np.concatenate(mu),np.concatenate(sigma)) if mu else (np.empty(0),np.empty(0))
