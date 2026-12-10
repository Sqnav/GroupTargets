#!/usr/bin/env python3
"""Native-grid FFT detection: save only PNGs; print evaluation to the terminal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import multiprocessing
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, maximum_filter, label
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from process_echoes import WORKSPACE, ROOT, real, sha_file, sha_bytes

SCHEMA = 'native_fft_detection_visualization_v2'
PNG_RECORD = 'fft_detection_record'
DEFAULT = dict(training_half_width=[3,3,2,2], guard_half_width=[1,1,1,1],
               minimum_contrast_db=14., peak_drop_db=24., max_detections=128,
               evaluation_gate_m=5., plot_episodes=0, plot_frames=0)


def configuration(path):
    cfg = dict(DEFAULT)
    if path:
        incoming=json.loads(Path(path).read_text())
        if set(incoming)-set(cfg): raise ValueError('Unknown detection configuration keys')
        cfg.update(incoming)
    for key in ('training_half_width','guard_half_width'):
        if len(cfg[key])!=4 or any(type(v) is not int or v<0 for v in cfg[key]):
            raise ValueError('Four nonnegative integer half widths required')
    if any(t<=g for t,g in zip(cfg['training_half_width'],cfg['guard_half_width'])):
        raise ValueError('Training window must exceed guard window on each axis')
    for key in ('minimum_contrast_db','peak_drop_db','evaluation_gate_m'):
        if not np.isfinite(cfg[key]) or cfg[key]<=0: raise ValueError('Invalid '+key)
    if type(cfg['max_detections']) is not int or cfg['max_detections']<1:
        raise ValueError('Invalid max_detections')
    for key in ('plot_episodes','plot_frames'):
        if type(cfg[key]) is not int or cfg[key]<0: raise ValueError('Invalid '+key)
    return cfg


def plot_indices(total, limit):
    """A zero limit means every item; positive limits explicitly request sampling."""
    return set(range(total)) if limit==0 else set(np.linspace(0,total-1,min(limit,total),dtype=int).tolist())


def detect(power, axes, valid, cfg):
    """CA local-background threshold + 4D maxima, with no target-count prior.

    Doppler and spatial frequency are periodic; range is not wrapped.
    Threshold is an empirical contrast, NOT a calibrated false-alarm probability.
    """
    if power.ndim!=4 or not np.isfinite(power).all() or (power<0).any():
        raise ValueError('Invalid linear 4D power')
    mask=np.broadcast_to(valid, power.shape).copy()
    if any(len(axis)!=size or not np.isfinite(axis).all() or (np.diff(axis)<=0).any()
           for axis,size in zip(axes,power.shape)): raise ValueError('Invalid FFT axes')
    mask &= (np.asarray(axes[0])>0)[:,None,None,None]
    mode=('constant','wrap','wrap','wrap')
    def box(values, half):
        size=tuple(2*x+1 for x in half)
        return uniform_filter(values.astype(np.float64),size=size,mode=mode,cval=0.)*np.prod(size)
    values=np.where(mask,power,0.)
    noise_sum=box(values,cfg['training_half_width'])-box(values,cfg['guard_half_width'])
    count=box(mask,cfg['training_half_width'])-box(mask,cfg['guard_half_width'])
    background=np.maximum(noise_sum/np.maximum(count,1),np.finfo(np.float32).tiny)
    local=maximum_filter(np.where(mask,power,-np.inf),size=3,mode=mode,cval=-np.inf)
    peak=float(values.max())
    selected=mask&(count>0)&(power>0)&(power==local)
    selected &= power >= background*10**(cfg['minimum_contrast_db']/10)
    selected &= power >= peak*10**(-cfg['peak_drop_db']/10)
    # Collapse equal-valued connected plateaus; deterministic representative.
    components,_=label(selected,structure=np.ones((3,3,3,3)))
    points=np.argwhere(selected)
    representatives={}
    for point in points:
        key=tuple(point); component=int(components[key])
        if component not in representatives or power[key]>power[representatives[component]]:
            representatives[component]=key
    ordered=sorted(representatives.values(),key=lambda key:(-float(power[key]),key))
    kept=[]
    for point in ordered:
        # NMS also joins peaks/plateaus across periodic FFT boundaries.
        if any(all(min(abs(a-b),size-abs(a-b))<=1 if axis else abs(a-b)<=1
                   for axis,(a,b,size) in enumerate(zip(point,old,power.shape))) for old in kept):continue
        kept.append(point)
    total=len(kept); detections=[]
    for point in kept[:cfg['max_detections']]:
        r,fd,u,v=[float(axis[index]) for axis,index in zip(axes,point)]
        if r<=0:continue
        position=[r*np.sqrt(max(0.,1-u*u-v*v)),r*u,r*v]
        detections.append(dict(detection_id=len(detections),grid_index=list(map(int,point)),
            range_m=r,doppler_hz=fd,u=u,v=v,position_base_local=position,
            power=float(power[point]),local_background=float(background[point]),
            contrast_db=float(10*np.log10(power[point]/background[point]))))
    return detections,dict(peaks_before_cap=total,cap_reached=total>cfg['max_detections'])


def evaluate(detections, row, origin, basis, gate):
    # Use true physical positions, never mirrored/aliased GT positions.
    positions=list(row['target_positions_ned_m']); ids=list(row['target_ids'])
    kinds=['member']*len(ids)
    observer=row.get('observer_reference',{})
    if observer.get('included_in_iq'):
        positions.append(observer['position_ned_m']);ids.append(observer['object_id']);kinds.append('observer')
    if len(positions)!=len(ids) or len(set(ids))!=len(ids):raise ValueError('Invalid GT identities')
    truth=(np.asarray(positions,float).reshape(-1,3)-origin)@basis
    pred=np.asarray([d['position_base_local'] for d in detections],float).reshape(-1,3)
    if not np.isfinite(truth).all():raise ValueError('Invalid GT positions')
    pairs=[]
    if len(pred) and len(truth):
        distance=np.linalg.norm(pred[:,None]-truth[None],axis=-1)
        cost=np.where(distance<=gate,distance,(min(distance.shape)+1)*(gate+1))
        rows,cols=linear_sum_assignment(cost)
        pairs=[dict(detection_id=int(i),gt_id=ids[j],kind=kinds[j],gt_index=int(j),
                    error_m=float(distance[i,j]),range_error_m=float(np.linalg.norm(pred[i])-np.linalg.norm(truth[j])))
               for i,j in zip(rows,cols) if distance[i,j]<=gate]
    matched={r['gt_index'] for r in pairs}
    return dict(gt_count=len(ids),member_gt_count=kinds.count('member'),observer_gt_count=kinds.count('observer'),
        tp=len(pairs),fp=len(pred)-len(pairs),fn=len(ids)-len(pairs),matches=pairs,
        unmatched_detection_ids=sorted(set(range(len(pred)))-{p['detection_id'] for p in pairs}),
        missed_gt_ids=[name for j,name in enumerate(ids) if j not in matched],
        member_tp=sum(p['kind']=='member' for p in pairs),observer_tp=sum(p['kind']=='observer' for p in pairs),
        gt_positions_base_local=truth.tolist(),gt_ids=ids,gt_kinds=kinds)


def plot(path, power, axes, detections, evaluation, title, binding):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(13,5),layout='constrained')
    try:
        ax=fig.add_subplot(121); valid=axes[2][:,None]**2+axes[3][None,:]**2<=1+1e-12; rd=np.sum(power,axis=(2,3),where=valid);db=10*np.log10(np.maximum(rd/max(float(rd.max()),1e-30),1e-5))
        dr,df=axes[0][1]-axes[0][0],axes[1][1]-axes[1][0]
        ax.imshow(db,origin='lower',aspect='auto',extent=[axes[1][0]-df/2,axes[1][-1]+df/2,axes[0][0]-dr/2,axes[0][-1]+dr/2],vmin=-50,vmax=0,cmap='turbo')
        if detections:ax.scatter([d['doppler_hz'] for d in detections],[d['range_m'] for d in detections],marker='x',c='red',label='FFT peaks');ax.legend()
        ax.set(xlabel='Doppler (Hz)',ylabel='Range (m)',title='RD + FFT detections')
        ax=fig.add_subplot(122,projection='3d')
        truth=np.asarray(evaluation['gt_positions_base_local']).reshape(-1,3)
        pred=np.asarray([d['position_base_local'] for d in detections]).reshape(-1,3)
        for kind,color in [('member','royalblue'),('observer','green')]:
            subset=truth[np.asarray([k==kind for k in evaluation['gt_kinds']])]
            if len(subset):ax.scatter(*subset.T,c=color,marker='o',label='GT '+kind)
        if len(pred):ax.scatter(*pred.T,c='red',marker='x',label='FFT')
        for match in evaluation['matches']:
            line=np.stack([pred[match['detection_id']],truth[match['gt_index']]])
            ax.plot(*line.T,c='gray',alpha=.5)
        ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title=f"TP={evaluation['tp']} FP={evaluation['fp']} FN={evaluation['fn']}")
        ax.legend();fig.suptitle(title)
        # Keep provenance and the small per-frame evaluation inside the PNG,
        # so resumability does not require thousands of JSON sidecars.
        record=json.dumps(dict(binding=binding,evaluation=evaluation),sort_keys=True)
        fig.savefig(path,dpi=140,metadata={PNG_RECORD:record})
    finally:plt.close(fig)


def saved_evaluation(path, binding):
    with Image.open(path) as image:
        record=json.loads(image.info[PNG_RECORD])
        image.verify()
    if record.get('binding')!=binding:
        raise ValueError('Visualization inputs/configuration changed')
    evaluation=record['evaluation']
    required=('gt_count','member_gt_count','observer_gt_count','tp','fp','fn',
              'member_tp','observer_tp','matches','cap_reached')
    if not isinstance(evaluation,dict) or any(key not in evaluation for key in required):
        raise ValueError('Incomplete visualization evaluation')
    return evaluation


def process(job):
    path, row, meta, output, cfg, make_plot, check, overwrite, code_sha=job
    path,output=Path(path),Path(output); receipt=json.loads(path.with_suffix('.json').read_text())
    fingerprint=dict(schema=SCHEMA,source_h5_sha256=sha_file(path),source_iq_sha256=row['iq_sha256'],
        labels_sha256=sha_bytes(json.dumps(row,sort_keys=True).encode()),config=cfg,code_sha256=code_sha,plot=make_plot)
    if fingerprint['source_h5_sha256']!=receipt['h5_sha256'] or row['iq_sha256']!=receipt['source_iq_sha256']:
        raise ValueError('Spectrum/IQ source mismatch: '+str(path))
    image_path=output/'visualizations'/path.parent.name/path.with_suffix('.png').name
    if make_plot and image_path.exists():
        try:return saved_evaluation(image_path,fingerprint),True
        except (ValueError,KeyError,OSError,SyntaxError) as error:
            if check or not overwrite:
                raise ValueError('FFT visualization changed/corrupt; use --overwrite: '+str(image_path)) from error
    if check:raise ValueError('Incomplete FFT visualization: '+str(image_path))
    with h5py.File(path,'r') as f:
        if f.attrs['source_iq_sha256']!=row['iq_sha256']:raise ValueError('HDF5 IQ identity mismatch')
        origin=np.asarray(f.attrs['station_position_ned_m']);basis=np.asarray(f.attrs['array_basis_in_ned'])
        if not np.allclose(origin,meta['station_position_ned_m'],rtol=0,atol=1e-6) or not np.allclose(basis,meta['array_basis_in_ned'],rtol=0,atol=1e-8):raise ValueError('Radar coordinate mismatch')
        if basis.shape!=(3,3) or not np.allclose(basis.T@basis,np.eye(3),atol=1e-8):raise ValueError('Invalid radar basis')
        power=f['joint_power'][:];axes=[f[key][:] for key in ('range_axis','doppler_axis','u_axis','v_axis')]
        valid=f['rd_valid'][:][:,:,None,None]&f['ae_valid'][:][None,None,:,:]
        if power.shape!=(128,40,16,16):raise ValueError('Expected native FFT grid')
    detections,diagnostic=detect(power,axes,valid,cfg)
    evaluation=evaluate(detections,row,origin,basis,cfg['evaluation_gate_m'])
    evaluation.update(episode_id=path.parent.name,frame_idx=row['frame_idx'],**diagnostic)
    if make_plot:
        image_path.parent.mkdir(parents=True,exist_ok=True)
        temp=image_path.with_suffix('.tmp.png')
        try:
            plot(temp,power,axes,detections,evaluation,f'{path.parent.name}/{path.stem}',fingerprint)
            if sha_file(path)!=fingerprint['source_h5_sha256']:raise ValueError('HDF5 changed during detection')
            temp.replace(image_path)
        finally:temp.unlink(missing_ok=True)
    elif sha_file(path)!=fingerprint['source_h5_sha256']:raise ValueError('HDF5 changed during detection')
    return evaluation,False


def summarize(rows, cfg):
    counts={key:sum(row[key] for row in rows) for key in ('gt_count','member_gt_count','observer_gt_count','tp','fp','fn','member_tp','observer_tp')}
    def errors(kind=None):
        pairs=[p for row in rows for p in row['matches'] if kind is None or p['kind']==kind]
        e=np.array([p['error_m'] for p in pairs]);r=np.array([p['range_error_m'] for p in pairs])
        return dict(count=len(e),rmse_m=float(np.sqrt(np.mean(e**2))) if len(e) else None,
            mae_m=float(e.mean()) if len(e) else None,p95_m=float(np.percentile(e,95)) if len(e) else None,
            range_rmse_m=float(np.sqrt(np.mean(r**2))) if len(e) else None)
    def ratio(a,b):return a/b if b else None
    return dict(**counts,frames=len(rows),precision=ratio(counts['tp'],counts['tp']+counts['fp']),
        recall=ratio(counts['tp'],counts['gt_count']),member_recall=ratio(counts['member_tp'],counts['member_gt_count']),
        observer_recall=ratio(counts['observer_tp'],counts['observer_gt_count']),
        f1=ratio(2*counts['tp'],2*counts['tp']+counts['fp']+counts['fn']),
        localization=errors(),member_localization=errors('member'),observer_localization=errors('observer'),
        all_gt_success={f'within_{threshold}m':ratio(sum(p['error_m']<=threshold for row in rows for p in row['matches']),counts['gt_count']) for threshold in (1,3,5) if threshold<=cfg['evaluation_gate_m']},
        capped_frames=sum(r['cap_reached'] for r in rows),evaluation_gate_m=cfg['evaluation_gate_m'],
        metric_scope='One-to-one maximum-cardinality minimum-distance matching including observer; localization errors conditional on matches inside gate; all-GT success includes misses',
        limitations=['Native-grid FFT; no super-resolution','Front hemisphere solution; planar front/back ambiguity remains',
            'Contrast threshold is not a calibrated false-alarm probability','Doppler reported in Hz, not certified radial velocity','Mixed peaks may represent multiple scatterers'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=WORKSPACE/'data');p.add_argument('--output-dir',type=Path,default=WORKSPACE/'results/BS_echo/radar_spectra')
    p.add_argument('--detection-output',type=Path);p.add_argument('--detection-config',type=Path)
    p.add_argument('--workers',type=int,default=32);p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int)
    p.add_argument('--episode',action='append');p.add_argument('--frame',type=int,action='append')
    p.add_argument('--overwrite',action='store_true');p.add_argument('--check-only',action='store_true');p.add_argument('--no-progress',action='store_true')
    p.add_argument('--visualize-only',action='store_true',help='Use existing spectra to visualize/evaluate every selected frame by default; explicit plot limits enable sampling')
    p.add_argument('--config');p.add_argument('--window',choices=['rectangular'],default='rectangular') # spectrum options forwarded by shell
    a=p.parse_args();cfg=configuration(a.detection_config)
    if not 1<=a.workers<=64 or a.start<1 or (a.count is not None and a.count<1):p.error('Invalid workers/start/count')
    source,spectra=real(a.input_dir),real(a.output_dir);output=real(a.detection_output or spectra.parent/'fft_detection')
    if any(output==base or output.is_relative_to(base) or base.is_relative_to(output) for base in (source,spectra)):
        p.error('Detection output must be separate from data and spectra')
    folders=sorted(source.glob('episode_*'))
    if a.episode:
        folders=[f for f in folders if f.name in a.episode]
        if {f.name for f in folders}!=set(a.episode):p.error('Missing requested episodes')
    else:
        folders=[f for f in folders if f.name[8:].isdigit() and int(f.name[8:])>=a.start and (a.count is None or int(f.name[8:])<a.start+a.count)]
        if a.count is not None and len(folders)!=a.count:p.error('Incomplete requested episodes')
    if not folders:p.error('No input episodes')
    plot_ids=plot_indices(len(folders),cfg['plot_episodes'])
    code_sha={name:sha_file(ROOT/'scripts'/name) for name in ('fft_detection.py','process_echoes.py')};jobs=[];bindings={};selected_total=0
    for i,folder in enumerate(folders):
        meta_path=real(folder/'echoes/metadata.json');frames_path=real(folder/'echoes/frames.jsonl')
        meta=json.loads(meta_path.read_text()); rows=[json.loads(s) for s in frames_path.read_text().splitlines()]
        if meta.get('status')!='complete' or len(rows)!=meta['frame_count'] or [r['frame_idx'] for r in rows]!=list(range(len(rows))):raise ValueError('Incomplete IQ manifest')
        if meta.get('frames_sha256') and sha_file(frames_path)!=meta['frames_sha256']:raise ValueError('Changed IQ manifest')
        for file in (meta_path,frames_path):bindings[str(file)]=sha_file(file)
        selected=[r for r in rows if a.frame is None or r['frame_idx'] in a.frame]
        if a.frame is not None and {r['frame_idx'] for r in selected}!=set(a.frame):p.error('Missing frame')
        selected_total+=len(selected)
        plot_frames=plot_indices(len(selected),cfg['plot_frames'])
        sensor_meta={key:meta[key] for key in ('station_position_ned_m','array_basis_in_ned')}
        for j,row in enumerate(selected):
            make_plot=i in plot_ids and j in plot_frames
            if (a.visualize_only or a.check_only) and not make_plot:continue
            row={key:row[key] for key in ('frame_idx','physical_time_s','iq_sha256','target_ids','target_positions_ned_m','observer_reference') if key in row}
            path=real(spectra/folder.name/f"frame_{row['frame_idx']:05d}.h5")
            jobs.append((str(path),row,sensor_meta,str(output),cfg,make_plot,a.check_only,a.overwrite,code_sha))
    if a.check_only and not output.is_dir():raise ValueError('Missing detection output')
    output.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        for path,mode in [(spectra/'.processing.lock',fcntl.LOCK_SH),(output/'.detection.lock',fcntl.LOCK_EX)]:
            f=stack.enter_context(path.open('a+'));fcntl.flock(f,mode|fcntl.LOCK_NB)
        results=[];reused=0
        with ProcessPoolExecutor(max_workers=min(a.workers,len(jobs)),mp_context=multiprocessing.get_context('spawn')) as pool:
            for value,reuse in tqdm(pool.map(process,jobs,chunksize=1),total=len(jobs),desc='FFT detection + localization',unit='frame',disable=a.no_progress):
                results.append(value);reused+=reuse
        for file,sha in bindings.items():
            if sha_file(file)!=sha:raise ValueError('Input changed: '+file)
        metrics=summarize(results,cfg)
    def number(x):return 'N/A' if x is None else f'{x:.4f}'
    scope='all selected frames' if len(jobs)==selected_total else 'sampled visualization frames only (NOT full-dataset metrics)'
    print(f'Evaluation scope: {scope}; reused PNG evaluations={reused}')
    print(f"Frames evaluated: {len(jobs)}/{selected_total}; episodes selected: {len(folders)}; visualization frames: {sum(job[5] for job in jobs)}")
    print(f"FFT results: frames={metrics['frames']} TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}")
    print(f"Precision={number(metrics['precision'])} Recall={number(metrics['recall'])} F1={number(metrics['f1'])}; member recall={number(metrics['member_recall'])}; observer recall={number(metrics['observer_recall'])}")
    print(f"Matched 3D RMSE={number(metrics['localization']['rmse_m'])} m MAE={number(metrics['localization']['mae_m'])} m P95={number(metrics['localization']['p95_m'])} m (gate={cfg['evaluation_gate_m']} m)")
    print(f"Matched member 3D RMSE={number(metrics['member_localization']['rmse_m'])} m; range RMSE={number(metrics['localization']['range_rmse_m'])} m")
    print('All-GT localization success: '+', '.join(f'{name}={number(value)}' for name,value in metrics['all_gt_success'].items()))
    if metrics['capped_frames']:print(f"Detection safety cap reached in {metrics['capped_frames']} frame(s).")
    print('Visualizations: '+str(output/'visualizations'))
    print('Only PNG files are saved; predictions/evaluation/receipts and aggregate JSON files are not written.')


if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError) as error:raise SystemExit('FFT detection: '+str(error))
