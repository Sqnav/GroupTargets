"""Fit longitudinal sigma using compatible TRAIN episode-OOF predictions only."""
import json
from pathlib import Path
import numpy as np
from ..scripts.common import digest, sha_file
from ..diagnostics.vision_geometry import match_boxes


def validate_sigma_binding(query_summary,protocol_manifest):
    """A new calibrated protocol cannot certify old, unscaled D1 candidates."""
    sigma=protocol_manifest['acceptance']['sigma']
    expected=sigma.get('content_sha256') if sigma.get('status')=='calibrated' else None
    actual=query_summary.get('config',{}).get('sigma_calibration')
    if expected is None:
        if actual:raise ValueError('D1 sigma scale differs from frozen protocol; rerun the default workflow to regenerate D1')
    elif not actual or actual.get('certificate_content_sha256')!=expected or not np.isclose(actual.get('scale',np.nan),sigma['scale']):
        raise ValueError('D1 uses an older sigma certificate; rerun the default workflow to regenerate D1 before D2/Phase E')


def fit_scale(errors, sigma, episodes, train_episodes, validation_episodes):
    errors=np.asarray(errors,float);sigma=np.asarray(sigma,float)
    if errors.shape!=sigma.shape or errors.ndim!=1 or not len(errors):
        raise ValueError('Calibration requires nonempty aligned residuals and sigmas')
    if not np.isfinite(errors).all() or not np.isfinite(sigma).all() or np.any(sigma<=0):
        raise ValueError('Calibration residuals/sigmas must be finite; sigma must be positive')
    names=set(episodes)
    if len(names)<2 or not names<=set(train_episodes) or names&set(validation_episodes):
        raise ValueError('Sigma calibration must use at least two TRAIN episodes and no validation episodes')
    standardized=np.abs(errors)/sigma
    quantile=min(1.,np.ceil((len(errors)+1)*.95)/len(errors))
    scale=max(1.,float(np.quantile(standardized,quantile,method='higher'))/1.96)
    return dict(status='calibrated',method='TRAIN_depth_head_OOF_absolute_residual_q95',scale=scale,
        fit_episode_ids=sorted(names),sample_count=len(errors),nominal_coverage=.95,
        raw_fit_coverage=float(np.mean(standardized<=1.96)),
        calibrated_fit_coverage=float(np.mean(standardized<=1.96*scale)),
        validation_used_for_fit=False,
        limitation='Marginal TRAIN-OOF scale transfer; DEV coverage is validation, not an IID coverage guarantee. Detector itself is not OOF.')


def compatible_oof(root, current, splits):
    """Reject stale detectors, depth heads, datasets, splits and non-OOF exports."""
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text())
    if manifest.get('checkpoint_sha')!=current.get('checkpoint_sha'):
        raise ValueError('OOF baseline depth checkpoint differs from current frozen model')
    if manifest.get('detector_sha')!=current.get('detector_sha'):
        raise ValueError('OOF detector checkpoint differs from current frozen detector')
    if manifest.get('depth_head_oof') is not True or manifest.get('TEST_read') is not False:
        raise ValueError('OOF must declare depth_head_oof=true and TEST_read=false')
    folds=manifest.get('oof_folds') or []
    names=[name for fold in folds for name in fold]
    train=set(splits['splits']['train'])
    if len(set(names))!=len(names) or set(names)!=train:
        raise ValueError('OOF held-out episodes do not match the current TRAIN split')
    state=json.loads((root/'complete.json').read_text())
    if state.get('status')!='complete':raise ValueError('OOF export is incomplete')
    if state.get('run_fingerprint')!=manifest.get('run_fingerprint'):
        raise ValueError('OOF completion/manifest fingerprints differ')
    return manifest,state


def fit_oof(root, current, splits, data_root, split_path):
    """GT is used at this offline fit boundary only, never by radar query modules."""
    root=Path(root);data_root=Path(data_root)
    manifest,state=compatible_oof(root,current,splits)
    artifacts=state.get('artifacts_sha256')
    if artifacts is None:
        if state.get('artifacts_sha')!=sha_file(root/'artifacts.json'):
            raise ValueError('OOF artifact manifest SHA mismatch')
        artifacts=json.loads((root/'artifacts.json').read_text())
    if not isinstance(artifacts,dict):raise ValueError('Invalid OOF artifact index')
    errors=[];sigmas=[];names=[];sources={str(data_root/'protocol.json'):sha_file(data_root/'protocol.json'),
        str(Path(split_path).resolve()):sha_file(split_path)}
    def checked(path):
        relative=str(path.relative_to(root));actual=sha_file(path)
        if artifacts.get(relative)!=actual:raise ValueError('Unverified OOF artifact: '+str(path))
        sources[str(path)]=actual
    checked(root/'manifest.json')
    protocol=json.loads((data_root/'protocol.json').read_text())
    # Fold receipts prove that every evaluated episode was excluded from both fitting and calibration.
    # Read only trusted local PyTorch checkpoints, and only in the optional calibration stage.
    import torch
    for index,fold in enumerate(manifest['oof_folds']):
        checkpoint=root/'oof'/f'fold_{index}.pt';checked(checkpoint)
        model=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if set(model['heldout_episodes'])!=set(fold):raise ValueError('OOF fold held-out receipt mismatch')
        if set(fold)&(set(model['fit_episodes'])|set(model['calibration']['fit_episode_ids'])):
            raise ValueError('OOF training/calibration leakage')
        fit=set(model['fit_episodes']);cal=set(model['calibration']['fit_episode_ids'])
        if not (fit|cal)<=set(splits['splits']['train']) or fit&cal:
            raise ValueError('OOF fold fitting and internal calibration must be disjoint TRAIN episodes')
        checkpoint_sha=sha_file(checkpoint)
        for name in fold:
            coordinate=root/'train_oof'/name/'coordinate_frame.json';checked(coordinate)
            coord=json.loads(coordinate.read_text());basis=np.asarray(coord['basis_columns_in_ned']);origin=np.asarray(coord['origin_ned'])
            source=root/'train_oof'/name/'frames.jsonl';checked(source)
            capture=data_root/name/'frames.jsonl';sources[str(capture)]=sha_file(capture)
            if sources[str(capture)]!=protocol['episodes'][name]['files']['frames.jsonl']:
                raise ValueError('OOF calibration GT differs from published capture')
            echo_metadata=data_root/name/'echoes/metadata.json';sources[str(echo_metadata)]=sha_file(echo_metadata)
            if manifest['extrinsics_sha'].get(name)!=sources[str(echo_metadata)] or coord.get('extrinsics_sha256')!=sources[str(echo_metadata)]:
                raise ValueError('OOF calibration uses different camera/radar extrinsics')
            truth={r['frame_idx']:r for r in map(json.loads,capture.read_text().splitlines())}
            for row in map(json.loads,source.read_text().splitlines()):
                group=truth[row['frame_idx']]['group'];obs=row['observations']
                pairs=match_boxes([r['bbox_xyxy'] for r in obs],group['bboxes_xywh'],.5)
                positions=(np.asarray(group['positions_ned'])-origin)@basis
                for i,j in pairs:
                    r=obs[i]
                    if r['checkpoint_sha']!=checkpoint_sha or r.get('detector_checkpoint_sha')!=current['detector_sha']:
                        raise ValueError('OOF per-observation checkpoint differs from its fold')
                    if not r['localization_valid']:continue
                    target=float((positions[j]-np.asarray(r['ray_origin']))@np.asarray(r['ray_direction']))
                    errors.append(target-r['depth_mean_m']);sigmas.append(r.get('depth_std_raw_m',r['depth_std_m']))
            names.append(name)
    result=fit_scale(errors,sigmas,names,splits['splits']['train'],splits['splits'].get('validation',[]))
    result.update(checkpoint_sha=current['checkpoint_sha'],detector_sha=current['detector_sha'],
        sources=sources,source_manifest_sha256=sha_file(root/'manifest.json'),GT_used_for_fit_only=True,
        protocol_sha256=sha_file(data_root/'protocol.json'),split_manifest_file=str(Path(split_path).resolve()),split_manifest_digest=digest(splits))
    result['content_sha256']=digest(result)
    return result
