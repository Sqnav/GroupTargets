"""Current-checkpoint TRAIN-only depth-head OOF calibration preparation."""
import argparse
import fcntl
import json
from pathlib import Path
import numpy as np
import distributed_training as distributed
from ..scripts.common import atomic_json,digest,sha_file
from ..scripts.query_radar import PROJECT
from .calibration import fit_scale


def plan(visual_root, splits_path, epochs, folds):
    root=Path(visual_root);baseline=root/'localization/training'
    run=json.loads((baseline/'run_config.json').read_text())
    public=json.loads((root/'localization/prediction_results/current/manifest.json').read_text())
    phase=Path(public.get('binding',public)['phase_output'])
    frozen=json.loads((phase/'manifest.json').read_text())
    splits=json.loads(Path(splits_path).read_text());train=splits['splits']['train']
    if set(splits['splits'])!={'train','validation'} or set(train)&set(splits['splits']['validation']):raise ValueError('Expected disjoint TRAIN/validation splits')
    if sha_file(baseline/'best.pt')!=frozen['checkpoint_sha']:raise ValueError('Frozen visual head differs from current baseline')
    protocol_path=Path(run['config']['data_root'])/'protocol.json'
    if sha_file(protocol_path)!=frozen['protocol_sha256'] or splits.get('capture_protocol_sha256')!=frozen['protocol_sha256']:
        raise ValueError('OOF capture protocol/split differs from frozen visual inputs')
    if sha_file(run['config']['detector_weights'])!=frozen['detector_sha']:
        raise ValueError('OOF detector weights differ from frozen visual inputs')
    cache=baseline/'features'/run['feature_fingerprint'][:16]
    sources={str(p.resolve()):sha_file(p) for p in (baseline/'run_config.json',baseline/'best.pt',phase/'manifest.json',Path(splits_path),cache/'manifest.json')}
    sources[str((Path(run['config']['data_root'])/'protocol.json').resolve())]=sha_file(Path(run['config']['data_root'])/'protocol.json')
    for name in train:
        receipt=cache/(name+'.json');row=json.loads(receipt.read_text());p=cache/(name+'.pt')
        if row['fingerprint']!=run['feature_fingerprint'] or sha_file(p)!=row['sha256']:raise ValueError('TRAIN feature cache changed: '+name)
        sources[str(p.resolve())]=row['sha256'];sources[str(receipt.resolve())]=sha_file(receipt)
    if not 2<=folds<=len(train) or epochs<1:raise ValueError('Invalid OOF epochs/fold count')
    binding=dict(checkpoint_sha=frozen['checkpoint_sha'],detector_sha=frozen['detector_sha'],
        protocol_sha256=frozen['protocol_sha256'],sources=sources,epochs=epochs,folds=folds,
        split_manifest_file=str(Path(splits_path).resolve()),split_manifest_digest=digest(splits),
        implementation_sha256=digest({str(p):distributed.source_identity(p,sha_file(p)) for p in (Path(__file__),Path(__file__).with_name('calibration.py'),PROJECT/'code/uav_vision/scripts/model.py')}))
    return binding,baseline,train,splits


def reusable(output,binding):
    try:
        state=json.loads((output/'complete.json').read_text())
        if state.get('status')!='complete' or state.get('binding')!=binding:return False
        return all(sha_file(output/name)==sha for name,sha in state['artifacts_sha256'].items())
    except (OSError,KeyError,ValueError):return False


def run(args):
    binding,baseline,train,splits=plan(args.visual_root,args.splits,args.oof_epochs,args.oof_folds)
    out=Path(args.sigma_output)
    if reusable(out,binding):print('[sigma] Compatible TRAIN OOF calibration verified; reused.',flush=True);return 0
    if args.check_only:return 1
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.sigma.lock').open('a+b') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('TRAIN OOF calibration is already running') from None
        if distributed.launch(__name__,'_run_folds',(args,binding,baseline,train,splits),device=args.device):return 0
        return _run_folds(args,binding,baseline,train,splits)


def _run_folds(args,binding,baseline,train,splits):
    import torch
    from torch.utils.data import TensorDataset,DataLoader
    from tqdm import tqdm
    from uav_vision.scripts.phase15.data import FeatureStore,predict
    from uav_vision.scripts.phase15.oof import folds
    from uav_vision.scripts.model import DepthHead,loss_terms
    from uav_vision.scripts.features import atomic_torch
    out=Path(args.sigma_output)
    store=FeatureStore(baseline)
    if store.splits!=splits['splits'] or store.detector_sha!=binding['detector_sha']:raise ValueError('OOF feature split/detector differs from frozen inputs')
    device=distributed.device_for(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable; choose --device cpu')
    torch.set_num_threads(2);errors=[];sigma=[];artifacts={};receipt_sources={}
    with tqdm(total=args.oof_folds*args.oof_epochs,desc='TRAIN OOF sigma',unit='epoch',dynamic_ncols=True,disable=not distributed.primary()) as progress:
        for fold,heldout in enumerate(folds(train,args.oof_folds)):
            fit=sorted(set(train)-set(heldout));foldbinding=dict(global_binding_sha256=digest(binding),heldout=heldout,fit=fit)
            folder=out/f'fold_{fold}';folder.mkdir(exist_ok=True);checkpoint=folder/'last.pt';pred=folder/'heldout.npz';complete=folder/'complete.json'
            if complete.exists():
                try:
                    state=json.loads(complete.read_text())
                    valid=state.get('binding')==foldbinding and sha_file(checkpoint)==state['checkpoint_sha256'] and sha_file(pred)==state['prediction_sha256']
                except (OSError,ValueError,KeyError):valid=False
                if valid:
                    with np.load(pred,allow_pickle=False) as data:errors.extend(data['error']);sigma.extend(data['sigma'])
                    for p in (checkpoint,pred,complete):artifacts[str(p.relative_to(out))]=sha_file(p)
                    progress.update(args.oof_epochs);continue
            seed=store.config['seed']+fold;torch.manual_seed(seed)
            head=DepthHead(store.config['sigma_floor_m']).to(device)
            model=distributed.wrap(head,device)
            optimizer=torch.optim.AdamW(head.parameters(),lr=store.config['learning_rate'],weight_decay=store.config['weight_decay'])
            start=0
            if checkpoint.exists():
                import pickle
                try:saved=torch.load(checkpoint,map_location=device,weights_only=False)
                except (OSError,RuntimeError,EOFError,pickle.UnpicklingError):saved={}
                if saved.get('binding')==foldbinding:
                    head.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);start=saved['epoch']
                    progress.update(start)
            data=store.tensors(fit);held=store.tensors(heldout)
            dataset=TensorDataset(data['roi'],data['geometry'],data['rho'])
            for epoch in range(start,args.oof_epochs):
                generator=torch.Generator().manual_seed(seed+epoch)
                loader=DataLoader(dataset,batch_size=512,shuffle=True,generator=generator,num_workers=0)
                model.train();total=count=0
                for roi,geo,target in loader:
                    optimizer.zero_grad(set_to_none=True);mu,std=model(roi.to(device),geo.to(device))
                    loss,_,_=loss_terms(mu,std,target.to(device),store.config)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite OOF loss')
                    loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5.);optimizer.step()
                    total+=float(loss.detach())*len(target);count+=len(target)
                if distributed.primary():atomic_torch(checkpoint,dict(binding=foldbinding,model=head.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,execution=distributed.execution_record()))
                distributed.barrier()
                progress.update(1);progress.set_postfix(fold=f'{fold+1}/{args.oof_folds}',loss=f'{total/max(count,1):.4f}')
            if distributed.primary():
                head.eval().requires_grad_(False);mu,std=predict(head,held,device)
                error=held['rho'].numpy()-mu
                from ..artifacts import atomic_npz
                atomic_npz(pred,dict(error=error,sigma=std))
                atomic_json(complete,dict(binding=foldbinding,checkpoint_sha256=sha_file(checkpoint),prediction_sha256=sha_file(pred),fit_episode_ids=fit,heldout_episode_ids=heldout))
            distributed.barrier()
            with np.load(pred,allow_pickle=False) as values:error=values['error'];std=values['sigma']
            errors.extend(error);sigma.extend(std)
            for p in (checkpoint,pred,complete):artifacts[str(p.relative_to(out))]=sha_file(p)
            del model,head,optimizer,data,held,dataset
    if not distributed.primary():distributed.barrier();return 0
    calibration=fit_scale(errors,sigma,train,train,splits['splits']['validation'])
    calibration.update({k:binding[k] for k in ('checkpoint_sha','detector_sha','protocol_sha256','split_manifest_file','split_manifest_digest')})
    receipt_sources.update(binding['sources'])
    receipt_sources.update({str((out/name).resolve()):sha for name,sha in artifacts.items()})
    calibration.update(sources=receipt_sources,GT_used_for_fit_only=True,OOF_scope='depth head conditional on fixed TRAIN-trained detector; not full visual chain OOF')
    calibration['content_sha256']=digest(calibration);atomic_json(out/'sigma_calibration.json',calibration)
    artifacts['sigma_calibration.json']=sha_file(out/'sigma_calibration.json')
    atomic_json(out/'complete.json',dict(status='complete',binding=binding,artifacts_sha256=artifacts))
    print(f'[sigma] TRAIN-only OOF scale={calibration["scale"]:.6f}; original visual model unchanged.',flush=True)
    distributed.barrier()
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--visual-root',default=str(PROJECT/'results/uav_vision'))
    p.add_argument('--splits',default=str(PROJECT/'code/uav_vision/configs/dataset_split.json'))
    p.add_argument('--sigma-output',default=str(PROJECT/'results/joint_processing/input_protocol/train_oof_calibration'))
    p.add_argument('--oof-epochs',type=int,default=50);p.add_argument('--oof-folds',type=int,default=5)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--gpus')
    p.add_argument('--check-only',action='store_true')
    return run(p.parse_args(argv))


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError) as error:
        import sys
        print('[sigma] '+str(error),file=sys.stderr,flush=True);raise SystemExit(2)
