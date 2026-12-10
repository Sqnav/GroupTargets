"""Episode-level depth-head cross fitting, conditional on the existing detector."""
import hashlib
from pathlib import Path
import torch
from torch.utils.data import TensorDataset,DataLoader
from ..model import DepthHead,loss_terms
from ..features import atomic_torch
from .data import FeatureStore,predict,load_head
from .calibration import partition,calibrate
import distributed_training as distributed


def folds(names,count):
    if count<2 or count>len(names):raise ValueError('Invalid OOF fold count')
    ordered=sorted(names,key=lambda n:hashlib.sha256(('phase15-oof:'+n).encode()).hexdigest())
    return [ordered[i::count] for i in range(count)]


def train_fold(baseline,path,heldout,all_train,epochs,device):
    path=Path(path);device=distributed.device_for(device);store=FeatureStore(baseline)
    allowed=sorted(set(all_train)-set(heldout));calibration_names,fit_names=partition(allowed,.15)
    if path.exists():
        _,saved=load_head(path,device)
        if saved['config']!=store.config:raise ValueError('OOF training configuration changed')
        if saved['epochs']!=epochs or saved['detector_sha']!=store.detector_sha or saved['feature_fingerprint']!=store.run['feature_fingerprint']:
            raise ValueError('OOF checkpoint provenance mismatch')
        if saved['heldout_episodes']!=heldout or saved['fit_episodes']!=fit_names or saved['calibration']['fit_episode_ids']!=sorted(calibration_names):
            raise ValueError('OOF split provenance mismatch')
        return
    if distributed.launch(__name__,'train_fold',(baseline,str(path),heldout,all_train,epochs,str(device)),device=device):return
    data=store.tensors(fit_names);calibration=store.tensors(calibration_names)
    seed=store.config['seed']+int(hashlib.sha256(','.join(heldout).encode()).hexdigest()[:6],16)
    torch.manual_seed(seed);torch.set_num_threads(2)
    model=DepthHead(store.config['sigma_floor_m']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=store.config['learning_rate'],weight_decay=store.config['weight_decay'])
    model=distributed.wrap(model,device)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(data['roi'],data['geometry'],data['rho']),batch_size=512,shuffle=True,generator=generator)
    for epoch in range(epochs):
        model.train();loss_sum=0.;n=0
        for roi,geometry,target in loader:
            roi,geometry,target=(x.to(device) for x in (roi,geometry,target))
            optimizer.zero_grad(set_to_none=True);mu,sigma=model(roi,geometry)
            loss,_,_=loss_terms(mu,sigma,target,store.config)
            if not torch.isfinite(loss):raise ValueError('Nonfinite OOF loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            loss_sum+=float(loss.detach())*len(target);n+=len(target)
        if distributed.primary() and ((epoch+1)%10==0 or epoch+1==epochs):print(f'OOF {path.stem}: epoch {epoch+1}/{epochs}, loss={loss_sum/max(n,1):.4f}',flush=True)
    if not distributed.primary():
        distributed.barrier();return
    model=distributed.unwrap(model)
    model.eval().requires_grad_(False)
    mu,sigma=predict(model,calibration,device)
    calibrated=calibrate(mu,sigma,calibration['rho'].numpy(),calibration_names)
    atomic_torch(path,dict(schema='phase15_oof_depth_v1',model=model.cpu().state_dict(),config=store.config,
        heldout_episodes=heldout,fit_episodes=fit_names,calibration=calibrated,epochs=epochs,seed=seed,
        detector_sha=store.detector_sha,feature_fingerprint=store.run['feature_fingerprint'],
        oof_scope='depth head and sigma calibration only; fixed detector was trained on TRAIN',execution=distributed.execution_record()))
    distributed.barrier()


def fold_worker(baseline,jobs,all_train,epochs,device):
    if str(device).startswith('cuda'):torch.cuda.set_device(torch.device(device))
    for path,heldout in jobs:train_fold(baseline,path,heldout,all_train,epochs,device)
