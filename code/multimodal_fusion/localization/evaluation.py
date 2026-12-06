"""Held-out metrics and paired episode bootstrap; never model input features."""
from collections import defaultdict
import numpy as np
import torch


def _numpy(value):return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def prediction_rows(batch,output,model_name):
    """Offline evaluation records. Save separately from GT-free predictions."""
    depth=_numpy(output.get('depth_mean_m',output.get('depth',output.get('rho'))))
    position=output.get('position_3d',output.get('position'))
    if position is None:position=_numpy(batch['inputs']['ray_origin'])+depth[...,None]*_numpy(batch['inputs']['ray_direction'])
    position=_numpy(position);labels=batch['labels'];target=_numpy(labels['target_depth']);gt=_numpy(labels['gt_position'])
    matched=_numpy(labels['matched']).astype(bool)&_numpy(batch['inputs']['member_valid']).astype(bool)
    if 'localization_valid' in output and np.any(matched&~_numpy(output['localization_valid']).astype(bool)):
        raise ValueError('A model invalidated matched observations; refusing to silently alter the paired evaluation population')
    rows=[]
    for i,meta in enumerate(batch['metadata']):
        count=meta['detection_count'];valid=matched[i,:count]
        errors=np.linalg.norm(position[i,:count]-gt[i,:count],axis=-1)
        depth_error=depth[i,:count]-target[i,:count]
        if np.any(valid&(~np.isfinite(errors)|~np.isfinite(depth_error))):raise ValueError('Nonfinite matched predictions cannot be removed from evaluation')
        rows.append(dict(episode_id=meta['episode_id'],frame_idx=meta['frame_idx'],model=model_name,
            gt_count=meta['gt_count'],group_size=meta['group_size'],visible_fraction=meta['visible_fraction'],
            detected_count=count,matched_count=int(valid.sum()),
            matched_uids=[uid for uid,keep in zip(meta['detection_uids'],valid) if keep],
            errors_m=errors[valid].tolist(),depth_errors_m=depth_error[valid].tolist()))
    return rows


def _metrics(rows):
    errors=np.asarray([x for r in rows for x in r['errors_m']],float)
    depth=np.asarray([x for r in rows for x in r.get('depth_errors_m',[])],float)
    if not np.isfinite(errors).all():raise ValueError('Nonfinite evaluation errors')
    gt=sum(r['gt_count'] for r in rows)
    return dict(frame_count=len(rows),gt_count=gt,matched_count=len(errors),
        position_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        position_mae_m=float(np.mean(errors)) if len(errors) else None,
        position_p95_m=float(np.quantile(errors,.95)) if len(errors) else None,
        depth_rmse_m=float(np.sqrt(np.mean(depth**2))) if len(depth) else None,
        success_1m=float(np.sum(errors<=1)/gt) if gt else None,
        success_3m=float(np.sum(errors<=3)/gt) if gt else None,
        success_denominator='all GT, including unmatched GT as failure',
        position_error_denominator='IoU-matched valid predictions; no favorable 3D reassignment')


def evaluate_rows(rows):
    rows=list(rows);by_size=defaultdict(list);by_visibility=defaultdict(list)
    seen=set()
    for row in rows:
        key=(row['episode_id'],row['frame_idx'])
        if key in seen:raise ValueError('Duplicate physical frame in evaluation (do not pool two windows)')
        seen.add(key);by_size[str(row['group_size'])].append(row)
        visible=row['visible_fraction']
        if not np.isfinite(visible) or not 0<=visible<=1:raise ValueError('Invalid visibility fraction')
        label='100%' if visible>=1-1e-8 else '75-100%' if visible>=.75 else '50-75%' if visible>=.5 else '25-50%' if visible>=.25 else '0-25%'
        by_visibility[label].append(row)
    return dict(overall=_metrics(rows),by_group_size={k:_metrics(v) for k,v in sorted(by_size.items())},
        by_visible_fraction={k:_metrics(v) for k,v in sorted(by_visibility.items())},episode_count=len({r['episode_id'] for r in rows}))


METRICS=('position_rmse_m','position_mae_m','position_p95_m','success_1m','success_3m')


def paired_bootstrap(reference,compared,repeats=1000,seed=20261204):
    """Resample whole paired episodes, preserving all their members and frames."""
    reference=list(reference);compared=list(compared)
    a={(r['episode_id'],r['frame_idx']):r for r in reference};b={(r['episode_id'],r['frame_idx']):r for r in compared}
    if len(a)!=len(reference) or len(b)!=len(compared) or set(a)!=set(b):raise ValueError('Paired evaluation frame scopes differ')
    episodes=sorted({k[0] for k in a});buckets={name:[k for k in sorted(a) if k[0]==name] for name in episodes}
    for key in a:
        if a[key]['gt_count']!=b[key]['gt_count'] or a[key]['matched_uids']!=b[key]['matched_uids']:
            raise ValueError('Paired models do not evaluate the same detection/GT matches')
    am=_metrics(reference);bm=_metrics(compared)
    result={key:dict(estimate=bm[key]-am[key] if bm[key] is not None and am[key] is not None else None,
        lower=None,upper=None,confidence=.95) for key in METRICS}
    if repeats<1:raise ValueError('Bootstrap repeats must be positive')
    if len(episodes)>=2:
        rng=np.random.default_rng(seed);values={key:[] for key in METRICS}
        for _ in range(repeats):
            sampled=rng.integers(0,len(episodes),len(episodes));keys=[k for index in sampled for k in buckets[episodes[index]]]
            aa=_metrics([a[k] for k in keys]);bb=_metrics([b[k] for k in keys])
            for metric in METRICS:
                if aa[metric] is not None and bb[metric] is not None:values[metric].append(bb[metric]-aa[metric])
        for metric,value in values.items():
            if value:result[metric].update(lower=float(np.quantile(value,.025)),upper=float(np.quantile(value,.975)))
    return dict(episode_count=len(episodes),repeats=repeats,seed=seed,
        resampling='whole paired episodes; members/frames within episodes remain together',
        direction='compared minus reference; lower errors and higher successes are favorable',
        interval_status='estimated' if len(episodes)>=2 else 'insufficient_episodes',metrics=result)


def compare_models(records,bootstrap_replicates=1000,seed=20261204):
    if set(records)!={'B0','B1','B2'}:raise ValueError('Expected exactly B0 visual baseline and trained B1/B2')
    records={name:list(rows) for name,rows in records.items()}
    return dict(models={name:evaluate_rows(rows) for name,rows in records.items()},
        paired_comparisons={f'B2_minus_{ref}':paired_bootstrap(records[ref],records['B2'],bootstrap_replicates,seed) for ref in ('B0','B1')},
        evaluation_split='validation (development validation, not a blind TEST)',
        new_models=['B1','B2'],baseline='B0 frozen visual depth',TEST_added=False)
