"""Post-inference 3-D group/GT comparison, with isolated CPU plot workers."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

PRED_COLOR = '#dd7315'
GT_COLOR = '#2477b9'
SETTINGS = dict(image_size_px=[1600, 1100], dpi=100, elevation_deg=24., azimuth_deg=-60.,
    azimuth_strategy='per episode, perpendicular to the dominant horizontal formation direction',
    spatial_spread_standard_deviations=2., velocity_arrow_seconds=1.,
    coordinate_frame='base_local',equal_axis_scale=True,episode_fixed_scale=True,
    camera_center='follow the current comparison bounds',GT_used_for_inference=False)


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def binding_for(phase_output,results_root,config):
    return dict(schema='group_3d_visualizations_v1',phase_sha256=_sha(Path(phase_output)/'complete.json'),
        modules_sha256=_sha(Path(results_root)/'.workflow/current/complete.json'),
        protocol_sha256=_sha(Path(config['data_root'])/'protocol.json'),data_root=str(Path(config['data_root']).resolve()),
        implementation_sha256=_sha(__file__),settings=SETTINGS)


def group_visualization_status(phase_output,results_root,config):
    folder=Path(results_root)/'group_state/visualizations';marker=folder/'manifest.json'
    if not marker.is_file():return dict(status='pending',reason='缺少逐帧群状态 3D 对比图')
    saved=json.loads(marker.read_text())
    if saved.get('binding')!=binding_for(phase_output,results_root,config):
        return dict(status='pending',reason='群状态 3D 图输入或绘图配置已变化')
    for rel,checksum in saved['artifacts'].items():
        path=folder/rel
        if not path.is_file() or _sha(path)!=checksum:
            return dict(status='pending',reason='群状态 3D 图片缺失或校验失败')
    return dict(status='complete',frames=saved['counts']['frames'])


def _principal(covariance,count):
    values,vectors=np.linalg.eigh(covariance)
    valid=count>=3 and values[-1]>1e-8 and (values[-1]-values[-2])/values[-1]>.05
    return vectors[:,-1],bool(valid)


def _frame_data(frame,truth,positions,metadata):
    """GT is introduced only after the exported prediction has been loaded."""
    fid=frame['frame_idx'];state=frame['group'];gt=positions[fid]
    gt_points=np.asarray(list(gt.values()),float).reshape(-1,3)
    observations=[o for o in frame['observations'] if o['localization_valid'] and np.isfinite(o['position_3d']).all()]
    predicted=np.asarray([o['position_3d'] for o in observations],float).reshape(-1,3)
    center=gt_points.mean(axis=0) if len(gt_points) else None
    covariance=(gt_points-center).T@(gt_points-center)/len(gt_points) if len(gt_points) else None
    axis,axis_valid=_principal(covariance,len(gt_points)) if center is not None else (None,False)
    pred_center=np.asarray(state['center'],float) if state['valid'] else None
    pred_covariance=np.asarray(state['spatial_covariance'],float) if state['valid'] else None
    pred_velocity=np.asarray(state['velocity'],float) if state['velocity_valid'] else None
    gt_velocity=None;interval=state.get('velocity_interval_s')
    if interval is not None and interval>0:
        start=fid-interval/metadata['frame_interval_s'];past_fid=int(round(start))
        past=positions.get(past_fid)
        if abs(start-past_fid)<1e-8 and past is not None and len(gt) and set(past)==set(gt):
            gt_velocity=np.mean([(p-past[gid])/interval for gid,p in gt.items()],axis=0)
    metrics=dict(predicted_members=len(predicted),gt_members=len(gt_points),
        center_error_m=float(np.linalg.norm(pred_center-center)) if pred_center is not None and center is not None else None,
        velocity_error_m_s=float(np.linalg.norm(pred_velocity-gt_velocity)) if pred_velocity is not None and gt_velocity is not None else None,
        velocity_interval_s=interval,velocity_interval_mixed=state.get('velocity_interval_mixed',False),
        gt_center=center.tolist() if center is not None else None,
        predicted_center=pred_center.tolist() if pred_center is not None else None,
        predicted_velocity_m_s=pred_velocity.tolist() if pred_velocity is not None else None,
        gt_velocity_m_s=gt_velocity.tolist() if gt_velocity is not None else None,
        gt_span_m=np.ptp(np.quantile(gt_points,[.05,.95],axis=0),axis=0).tolist() if len(gt_points) else None,
        predicted_span_m=(np.asarray(state['bounds_max'])-state['bounds_min']).tolist() if state['valid'] else None,
        principal_axis_error_deg=float(np.rad2deg(np.arccos(np.clip(abs(np.asarray(state['principal_axis'])@axis),0.,1.))))
            if state['principal_axis_valid'] and axis_valid else None)
    view=[]
    for points,c,cov,v in ((predicted,pred_center,pred_covariance,pred_velocity),(gt_points,center,covariance,gt_velocity)):
        view.extend(points)
        if c is not None:
            spread=2*np.sqrt(np.maximum(np.diag(cov),0));view.extend((c-spread,c+spread,c))
            if v is not None:view.append(c+v*SETTINGS['velocity_arrow_seconds'])
    view=np.asarray(view,float).reshape(-1,3)
    if not len(view):view=np.zeros((1,3))
    return dict(frame=frame,observations=observations,predicted=predicted,gt=gt_points,
        gt_center=center,gt_covariance=covariance,gt_axis=axis,gt_axis_valid=axis_valid,
        predicted_center=pred_center,predicted_covariance=pred_covariance,
        predicted_velocity=pred_velocity,gt_velocity=gt_velocity,metrics=metrics,
        view_center=(view.min(axis=0)+view.max(axis=0))/2,view_span=float(np.ptp(view,axis=0).max()))


_PLOTTER=None


def _plotter():
    global _PLOTTER
    if _PLOTTER is None:
        os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/f'group_targets_matplotlib_{os.getuid()}'))
        Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True,exist_ok=True)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator,FormatStrFormatter
        _PLOTTER=(Figure,FigureCanvasAgg,Line2D,MaxNLocator,FormatStrFormatter)
    return _PLOTTER


def _draw_3d(data,path,span):
    Figure,Canvas,Line2D,Locator,Formatter=_plotter()
    fig=Figure(figsize=(16,11),dpi=100,facecolor='white');Canvas(fig)
    ax=fig.add_axes([.015,.075,.70,.80],projection='3d',proj_type='ortho')
    ax.view_init(elev=SETTINGS['elevation_deg'],azim=data.get('azimuth_deg',SETTINGS['azimuth_deg']));ax.set_box_aspect((1,1,1))
    for setter,c in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),data['view_center']):setter(c-span/2,c+span/2)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_major_locator(Locator(nbins=4));axis.set_major_formatter(Formatter('%.1f'))
        axis.set_tick_params(labelsize=13,pad=2)
    ax.set_xlabel('X (m)',fontsize=16,labelpad=12);ax.set_ylabel('Y (m)',fontsize=16,labelpad=12);ax.set_zlabel('Z (m)',fontsize=16,labelpad=12)
    for points,color,marker in ((data['gt'],GT_COLOR,'x'),(data['predicted'],PRED_COLOR,'o')):
        if len(points):ax.scatter(*points.T,s=180 if color==GT_COLOR else 65,c=color,marker=marker,linewidths=2,depthshade=False)
    state=data['frame']['group']
    for c,cov,axis,valid,velocity,color in (
        (data['gt_center'],data['gt_covariance'],data['gt_axis'],data['gt_axis_valid'],data['gt_velocity'],GT_COLOR),
        (data['predicted_center'],data['predicted_covariance'],state['principal_axis'],state['principal_axis_valid'],data['predicted_velocity'],PRED_COLOR)):
        if c is None:continue
        if color==GT_COLOR:
            ax.scatter(*c,s=450,marker='*',facecolors='none',edgecolors=color,linewidths=2,depthshade=False)
        else:ax.scatter(*c,s=240,c=color,marker='*',edgecolors='white',linewidths=.8,depthshade=False)
        values,vectors=np.linalg.eigh(cov);radii=2*np.sqrt(np.maximum(values,0))
        # Three principal-plane ellipses depict the spatial-spread ellipsoid.
        theta=np.linspace(0,2*np.pi,65)
        for first,second in ((0,1),(0,2),(1,2)):
            ring=c+np.cos(theta)[:,None]*radii[first]*vectors[:,first]+np.sin(theta)[:,None]*radii[second]*vectors[:,second]
            ax.plot(*ring.T,color=color,lw=1.1,alpha=.4)
        if valid:
            direction=np.asarray(axis)*radii[-1];ends=np.array([c-direction,c+direction])
            ax.plot(*ends.T,color=color,lw=2.8,ls='--' if color==GT_COLOR else '-',alpha=.85)
        if velocity is not None and np.linalg.norm(velocity)>1e-8:
            ax.quiver(*c,*(velocity*SETTINGS['velocity_arrow_seconds']),color=color,linewidth=2.5,arrow_length_ratio=.22)
    if data['predicted_center'] is not None and data['gt_center'] is not None:
        line=np.array([data['predicted_center'],data['gt_center']]);ax.plot(*line.T,color='#9d3442',ls='--',lw=2)
    # Place readable ID labels in screen coordinates, preserving true 3-D points.
    from mpl_toolkits.mplot3d import proj3d
    from matplotlib.font_manager import FontProperties
    ax.apply_aspect();renderer=fig.canvas.get_renderer();regions=[]
    point_regions=[]
    for points in (data['gt'],data['predicted']):
        for point in points:
            x,y,_=proj3d.proj_transform(*point,ax.get_proj());px,py=ax.transData.transform((x,y))
            point_regions.append((px-9,py-9,px+9,py+9))
    def overlaps(a,b):return a[0]<b[2]+3 and a[2]>b[0]-3 and a[1]<b[3]+3 and a[3]>b[1]-3
    for point,row in zip(data['predicted'],data['observations']):
        label=row.get('track_label','UAV'+str(row['track_id']).zfill(3))
        width,height,_=renderer.get_text_width_height_descent(label,FontProperties(size=14),False);height+=6;width+=6
        x,y,_=proj3d.proj_transform(*point,ax.get_proj());px,py=ax.transData.transform((x,y));candidates=[]
        for step in range(10):
            for dx,dy in ((10,12+step*(height+5)),(10,-height-12-step*(height+5)),
                          (-width-10,12+step*(height+5)),(-width-10,-height-12-step*(height+5))):
                rect=(px+dx,py+dy,px+dx+width,py+dy+height)
                if ax.bbox.x0+3<=rect[0] and rect[2]<=ax.bbox.x1-3 and ax.bbox.y0+3<=rect[1] and rect[3]<=ax.bbox.y1-3:candidates.append(rect)
        region=next((r for r in candidates if not any(overlaps(r,q) for q in regions+point_regions)),candidates[0] if candidates else (px+10,py+12,px+10+width,py+12+height))
        regions.append(region)
        ax.annotate(label,xy=(x,y),xytext=(region[0]-px,region[1]-py),textcoords='offset pixels',
            fontsize=14,color=PRED_COLOR,va='bottom',annotation_clip=False,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1),arrowprops=dict(arrowstyle='-',color=PRED_COLOR,lw=.8))
    handles=[Line2D([],[],marker='o',color=PRED_COLOR,lw=0,markersize=9,label='Predicted members'),
        Line2D([],[],marker='x',color=GT_COLOR,lw=0,markersize=9,label='GT members'),
        Line2D([],[],marker='*',color=PRED_COLOR,lw=0,markersize=15,label='Predicted center'),
        Line2D([],[],marker='*',color=GT_COLOR,markerfacecolor='none',lw=0,markersize=18,label='GT center')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.69,.88),frameon=False,fontsize=15)
    frame=data['frame'];m=data['metrics']
    def value(x,unit):return 'unavailable' if x is None else f'{x:.3f} {unit}'
    def vector(x):return 'unavailable' if x is None else ' / '.join(f'{v:.2f}' for v in x)
    lines=[f"Members: pred {m['predicted_members']} / GT {m['gt_members']}",'',
        'Center error',value(m['center_error_m'],'m'),'',
        'Velocity error',value(m['velocity_error_m_s'],'m/s'),
        'Interval: '+value(m['velocity_interval_s'],'s'),'',
        'Principal direction error',value(m['principal_axis_error_deg'],'deg'),'',
        '5-95% spans: X / Y / Z (m)', 'Pred: '+vector(m['predicted_span_m']), 'GT:    '+vector(m['gt_span_m'])]
    fig.text(.715,.65,'\n'.join(lines),va='top',fontsize=15,linespacing=1.4,color='#263243')
    fig.suptitle(f"{frame['episode_id']}  |  frame {frame['frame_idx']:05d}  |  t = {frame['physical_time_s']:.2f} s",fontsize=22,y=.965)
    fig.text(.05,.045,'base_local, meters  |  rings: spatial spread (2 SD)  |  thick lines: principal axes',fontsize=14,color='#465568')
    fig.text(.05,.015,'Velocity arrows show 1-second displacement. First-frame / missing-history comparisons are unavailable.',fontsize=13,color='#465568')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.png.tmp')
    try:
        fig.savefig(temporary,format='png',dpi=100,pil_kwargs=dict(compress_level=1))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True);fig.clear()


def _episode_job(job):
    path,root,data_root,declared,binding,flat=job
    path=Path(path);root=Path(root);data_root=Path(data_root);name=path.parent.name
    label=data_root/name/'frames.jsonl';meta=data_root/name/'metadata.json'
    for file in (label,meta):
        if _sha(file)!=declared['files'][file.name]:raise ValueError('Published GT labels changed: '+str(file))
    truth={f['frame_idx']:f for f in map(json.loads,label.read_text().splitlines())};metadata=json.loads(meta.read_text())
    coord_file=path.parent/'coordinate_frame.json';coord=json.loads(coord_file.read_text())
    origin=np.asarray(coord['origin_ned']);basis=np.asarray(coord['basis_columns_in_ned'])
    positions={fid:{str(gid):p for gid,p in zip(f.get('group',{}).get('ids',[]),
        (np.asarray(f.get('group',{}).get('positions_ned',[]),float).reshape(-1,3)-origin)@basis)} for fid,f in truth.items()}
    frames=list(map(json.loads,path.read_text().splitlines()))
    prepared=[_frame_data(f,truth,positions,metadata) for f in frames]
    span=max(4.,max((d['view_span'] for d in prepared),default=1.)*1.3)
    centered=[d['gt']-d['gt_center'] for d in prepared if d['gt_center'] is not None]
    azimuth=SETTINGS['azimuth_deg']
    if centered:
        centered=np.concatenate(centered);covariance=centered.T@centered/max(len(centered),1)
        axis,reliable=_principal(covariance,len(centered))
        if reliable and np.linalg.norm(axis[:2])>1e-8:azimuth=float((np.rad2deg(np.arctan2(axis[1],axis[0]))+270)%360-180)
    for d in prepared:d['azimuth_deg']=azimuth
    folder=root/'group_state/visualizations'/Path(name if flat else path.parent.parent.name+'/'+name)
    counts=Counter();files={}
    for data in prepared:
        frame=data['frame'];picture=folder/f"frame_{frame['frame_idx']:05d}.png";receipt=picture.with_suffix('.json')
        key=_digest(dict(binding=binding,frame=frame,GT=truth[frame['frame_idx']],coordinate_sha256=_sha(coord_file),span=span,azimuth_deg=azimuth))
        saved=json.loads(receipt.read_text()) if receipt.is_file() else {}
        reuse=saved.get('key')==key and picture.is_file() and _sha(picture)==saved.get('image_sha256')
        if not reuse:
            _draw_3d(data,picture,span)
            _atomic_json(receipt,dict(key=key,image_sha256=_sha(picture),episode_id=name,frame_idx=frame['frame_idx'],
                physical_time_s=frame['physical_time_s'],coordinate_frame='base_local',GT_used_for_inference=False,
                plot_span_m=span,azimuth_deg=azimuth,view_center=data['view_center'].tolist(),metrics=data['metrics']))
        counts.update(frames=1,reused=int(reuse),rendered=int(not reuse))
        for file in (picture,receipt):files[str(file.relative_to(root/'group_state/visualizations'))]=_sha(file)
    return counts,files


def _render_groups(phase_output,results_root,config,workers=16):
    from tqdm import tqdm
    from .result_integrity import phase_read_lock
    root=Path(results_root).resolve();locks=root/'.workflow';locks.mkdir(parents=True,exist_ok=True)
    with (locks/'.group_visualizations.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('群状态 3D 图片正在生成，请等待完成') from None
        with phase_read_lock(phase_output) as source:
            binding=binding_for(source,root,config);protocol=json.loads((Path(config['data_root'])/'protocol.json').read_text())
            manifest=source/'manifest.json';flat=manifest.is_file() and json.loads(manifest.read_text()).get('schema')=='frozen_all_episodes_v1'
            paths=sorted((source/'episodes').glob('*/frames.jsonl')) if flat else sorted([*source.glob('dev/*/frames.jsonl'),*source.glob('train_oof/*/frames.jsonl')])
            if not paths:raise ValueError('No group state predictions to visualize')
            if flat and {p.parent.name for p in paths}!=set(protocol['episodes']):raise ValueError('Incomplete all-episode group predictions')
            if not flat and any(p.parent.name in protocol['splits'].get('test',[]) for p in paths):raise ValueError('TEST excluded from development visualization')
            jobs=[(str(p),str(root),str(config['data_root']),protocol['episodes'][p.parent.name],binding,flat) for p in paths]
            totals=Counter();artifacts={};total=sum(protocol['episodes'][p.parent.name]['frames'] for p in paths)
            with tqdm(total=total,desc='Group state 3D + GT',unit='frame',dynamic_ncols=True) as progress:
                def consume(result):
                    counts,files=result;totals.update(counts);artifacts.update(files)
                    progress.update(counts['frames']);progress.set_postfix(rendered=totals['rendered'],reused=totals['reused'],refresh=False)
                if workers==1:
                    for job in jobs:consume(_episode_job(job))
                else:
                    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                        for future in as_completed([pool.submit(_episode_job,job) for job in jobs]):consume(future.result())
            if totals['frames']!=total:raise ValueError('Group visualization frame count differs from published data')
            if binding_for(source,root,config)!=binding:raise ValueError('Group visualization inputs changed during rendering')
            folder=root/'group_state/visualizations'
            for p in folder.rglob('*'):
                if p.is_file() and p.suffix in ('.png','.json') and p.name!='manifest.json' and str(p.relative_to(folder)) not in artifacts:p.unlink()
            for p in sorted(folder.rglob('*'),key=lambda p:len(p.parts),reverse=True):
                if p.is_dir() and not any(p.iterdir()):p.rmdir()
            _atomic_json(folder/'manifest.json',dict(binding=binding,counts=dict(totals),artifacts=artifacts,
                note='Post-hoc GT comparison only. Spatial spread ellipsoids use 2 SD; velocity uses the same physical interval as contributing predictions.'))
            print('[group 3D] '+json.dumps(dict(totals),ensure_ascii=False),flush=True)
            return dict(totals)


def render_groups(phase_output,results_root,config,workers=16):
    """Run a light plotting parent, so spawn workers do not import training/CUDA."""
    command=[sys.executable,'-B','-u','-m','uav_vision.scripts.group_visualization',
        '--phase-output',str(phase_output),'--results-root',str(results_root),
        '--data-root',str(config['data_root']),'--workers',str(workers)]
    subprocess.run(command,check=True)
    return json.loads((Path(results_root)/'group_state/visualizations/manifest.json').read_text())['counts']


def main():
    parser=argparse.ArgumentParser(description='CPU-only per-frame 3-D group state and GT plots')
    parser.add_argument('--phase-output',type=Path,required=True);parser.add_argument('--results-root',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True);parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    if args.workers<1:parser.error('workers must be positive')
    _render_groups(args.phase_output,args.results_root,dict(data_root=str(args.data_root)),args.workers)


if __name__=='__main__':main()
