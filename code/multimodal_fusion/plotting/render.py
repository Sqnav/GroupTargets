"""Per-frame, per-member radar support diagnostics; no GT or model training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gc
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import tempfile

import h5py
import numpy as np
from tqdm import tqdm

from ..scripts.common import atomic_json, clean, digest, sha_file
from ..scripts.query_radar import PROJECT, SCHEMA, episode_name

SETTINGS = dict(width_inches=24, member_row_inches=3.5, dpi=110, dynamic_range_db=40,
    member_order='ascending track ID', candidate_slice='closest sigma offset to zero',
    rd_range_margin_bins=3, normalization='per-panel positive maximum; display only',
    layout='one row per member: depth support, candidate-Doppler, conditional RD, conditional AE')
PLOT_SCHEMA = 'radar_query_visualizations_v1'
DEFAULT_SAMPLE_EPISODES = 5
DEFAULT_SAMPLE_FRAMES = 3
# These identify the existing drawing implementation, before sampling was added.
# Changes to scheduling must not invalidate expensive, otherwise identical PNGs.
LEGACY_IMPLEMENTATION_SHA = 'd7c1a9495edced7e8097c46251ec074926ee571ffdffb975fd085c3ad21e5e34'
LEGACY_DRAWING_SHA = '946006039eafa98b309b9a3e201147bb7c7abef2c2d78e7bfd0b7db731a19406'


def relative_db(power):
    """Do not invent a peak for zero power; input arrays are never modified."""
    power = np.asarray(power, float)
    valid = np.isfinite(power) & (power > 0)
    result = np.full(power.shape, np.nan)
    if valid.any():
        result[valid] = np.maximum(10*np.log10(power[valid]/power[valid].max()), -SETTINGS['dynamic_range_db'])
    return result


def load_query(path):
    path = Path(path)
    record = json.loads(path.with_suffix('.json').read_text())
    checksum = record.pop('content_sha256')
    if record.get('schema') != SCHEMA or digest(record) != checksum or sha_file(path) != record['npz_sha256']:
        raise ValueError('Query file/receipt SHA validation failed: ' + str(path))
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    n, k = len(arrays['track_ids']), len(arrays['depth_offsets_sigma'])
    if arrays['features'].shape[:2] != (n,k) or arrays['query_r_fD_u_v'].shape != (n,k,4) or len(record['members']) != n:
        raise ValueError('Query array/member shapes differ')
    if any(int(arrays['track_ids'][i]) != member['track_id'] or str(arrays['detection_uids'][i]) != member['detection_uid']
           for i, member in enumerate(record['members'])):
        raise ValueError('Query member identity differs')
    return record, arrays


def conditioned_slices(hdf5, arrays, member_index, nominal):
    """Read a small range slab, keep RD/AE masks and the actual Doppler search."""
    indices = nominal.get('window_indices')
    if not nominal['valid'] or indices is None:
        return None
    rs, ds, us, vs = [np.asarray(index, int) for index in indices]
    ranges = arrays['range_axis'];margin = SETTINGS['rd_range_margin_bins']
    lo, hi = max(int(rs.min())-margin, 0), min(int(rs.max())+margin+1, len(ranges))
    power = np.asarray(hdf5['joint_power'][lo:hi,:,:,:], float)
    rd_valid = np.asarray(hdf5['rd_valid'][lo:hi,:], bool) if 'rd_valid' in hdf5 else np.ones(power.shape[:2], bool)
    ae_valid = np.asarray(hdf5['ae_valid'], bool)
    angular = np.take(np.take(power, us, axis=2), vs, axis=3)
    angular_mask = ae_valid[np.ix_(us,vs)]
    rd = np.where(angular_mask[None,None,:,:], angular, 0).sum(axis=(2,3))
    rd *= (arrays['u_axis'][1]-arrays['u_axis'][0])*(arrays['v_axis'][1]-arrays['v_axis'][0])
    rd = np.where(rd_valid, rd, np.nan)
    selected = np.take(np.take(power, rs-lo, axis=0), ds, axis=1)
    selected_valid = np.take(np.take(rd_valid, rs-lo, axis=0), ds, axis=1)
    ae = np.where(selected_valid[:,:,None,None], selected, 0).sum(axis=(0,1))
    ae = np.where(ae_valid, ae, np.nan)
    return dict(rd=rd, ae=ae, ranges=ranges[lo:hi], doppler_indices=ds,
        angle_indices=[us.tolist(),vs.tolist()], range_indices=rs.tolist())


def _figure_types():
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/f'group_targets_radar_plots_{os.getuid()}'))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    return Figure, FigureCanvasAgg


def _empty(axis, message):
    axis.set_axis_off()
    axis.text(.5,.5,message,ha='center',va='center',transform=axis.transAxes,fontsize=13,wrap=True)


def _heatmap(fig, axis, power, extent, title, xlabel, ylabel):
    values = relative_db(power)
    image = axis.imshow(values, origin='lower', aspect='auto', interpolation='nearest', extent=extent,
        vmin=-SETTINGS['dynamic_range_db'], vmax=0, cmap='magma')
    axis.set_facecolor('#e5e7eb')
    axis.set_title(title,fontsize=14)
    axis.set_xlabel(xlabel,fontsize=12);axis.set_ylabel(ylabel,fontsize=12)
    axis.tick_params(labelsize=11)
    colorbar = fig.colorbar(image,ax=axis,shrink=.83,pad=.02)
    colorbar.set_label('Relative power (dB)',fontsize=10);colorbar.ax.tick_params(labelsize=10)
    if not np.isfinite(values).any():
        axis.text(.5,.5,'No positive valid power',ha='center',va='center',transform=axis.transAxes,fontsize=12)


def draw_frame(path, record, arrays, hdf5):
    Figure, Canvas = _figure_types()
    n = len(arrays['track_ids']);rows = max(n,1)
    fig = Figure(figsize=(SETTINGS['width_inches'],SETTINGS['member_row_inches']*rows+1.1),
        dpi=SETTINGS['dpi'],facecolor='white',layout='constrained')
    Canvas(fig)
    axes = fig.subplots(rows,4,squeeze=False)
    state = 'verified' if record['semantics']['velocity_axis_verified'] else 'unverified'
    window = record['radar_processing']['window']
    fig.suptitle(f"Radar query support | {record['episode_id']} | frame {record['frame_idx']:05d} | {window}\n"
        f"Depth sigma: {record['uncertainty'].get('status','unknown')} | physical Doppler velocity axis: {state}",fontsize=16)
    fig.supxlabel('Colors are normalized per panel. Shared mixture power; no member echo assignment or depth correction.',fontsize=11)
    if not n:
        for axis in axes[0]:_empty(axis,'No visual members in this frame')
    names = arrays['feature_names'].tolist()
    nominal_index = int(np.argmin(np.abs(arrays['depth_offsets_sigma'])))
    from matplotlib import colormaps
    colors = colormaps['viridis'](np.linspace(.1,.9,len(arrays['depth_offsets_sigma'])))
    descriptions = []
    for row, i in enumerate(np.argsort(arrays['track_ids'],kind='stable')):
        member = record['members'][i];tid = int(arrays['track_ids'][i]);nominal = member['candidates'][nominal_index]
        depth = arrays['candidate_depth_m'][i];q = arrays['query_r_fD_u_v'][i]
        offset = arrays['depth_offsets_sigma'];groups = arrays['window_group_ids'][i]
        valid = arrays['candidate_valid'][i]
        ax = axes[row,0]
        maximum = arrays['features'][i,:,names.index('local_max_power')]
        value = relative_db(np.where(valid,maximum,np.nan));keep = np.isfinite(depth)&np.isfinite(value)
        ax.set_title(f'UAV{tid:03d} | depth support',fontsize=15,fontweight='bold')
        ax.plot(depth,value,color='#334155',lw=1.7,zorder=1)
        for j in np.flatnonzero(keep):
            ax.scatter(depth[j],value[j],color=colors[j],s=60,edgecolor='white',lw=.6,zorder=3)
        mu = member['depth_mean_m']
        if mu is not None and np.isfinite(mu):
            ax.axvline(mu,color='#db7600',ls='--',lw=1.5,label=f'Visual mean {mu:.2f} m')
            ax.legend(loc='lower left',fontsize=10)
        if keep.any():
            ax.set_ylim(float(value[keep].min())-3,float(value[keep].max())+3)
            ax.set_xlim(float(depth[keep].min())-.5,float(depth[keep].max())+.5)
        else:
            ax.text(.5,.35,'No positive valid support',transform=ax.transAxes,ha='center',fontsize=12)
        ax.text(.98,.97,f"{len(set(groups[groups>=0].tolist()))} distinct windows / {len(offset)} candidates\n"
            + (f"sigma={member['depth_std_m']:.2f} m" if member['depth_std_m'] is not None else 'sigma unavailable'),
            transform=ax.transAxes,ha='right',va='top',fontsize=10,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.set_xlabel('Proposed ray depth (m)',fontsize=12);ax.set_ylabel('Local max / candidate max (dB)',fontsize=11)
        ax.tick_params(labelsize=11);ax.grid(alpha=.2)

        doppler = arrays['doppler_axis'];df = doppler[1]-doppler[0]
        ax = axes[row,1]
        profiles = np.where(arrays['doppler_profile_valid'][i],arrays['doppler_profile_power'][i],np.nan)
        _heatmap(fig,ax,profiles,[doppler[0]-.5*df,doppler[-1]+.5*df,-.5,len(offset)-.5],
            'Candidate x Doppler','Doppler frequency (Hz)','Depth offset / reference sigma')
        ax.set_yticks(np.arange(len(offset)),[f'{number:+g}' for number in offset])
        mark = np.isfinite(q[:,1]) & valid & (q[:,1]>=doppler[0]-.5*df) & (q[:,1]<=doppler[-1]+.5*df)
        if mark.any():
            label = 'Visual fD (unverified)' if state=='unverified' else 'Visual fD hypothesis'
            ax.plot(q[mark,1],np.flatnonzero(mark),'cx--',lw=1,ms=5,label=label)
            ax.legend(loc='upper right',fontsize=9)
        else:
            ax.text(.02,.98,'No in-band fD hypothesis',transform=ax.transAxes,va='top',fontsize=10,
                color='white',bbox=dict(facecolor='black',alpha=.5,edgecolor='none'))

        slices = conditioned_slices(hdf5,arrays,i,nominal)
        if slices is None:
            reason='; '.join(nominal.get('reasons',[])) or 'no valid neighborhood'
            for ax in axes[row,2:]:_empty(ax,'Nominal candidate invalid\n'+reason)
        else:
            ranges=slices['ranges'];dr=arrays['range_axis'][1]-arrays['range_axis'][0]
            ax=axes[row,2]
            _heatmap(fig,ax,slices['rd'].T,[ranges[0]-.5*dr,ranges[-1]+.5*dr,doppler[0]-.5*df,doppler[-1]+.5*df],
                'Angle-conditioned RD','Radar range (m)','Doppler frequency (Hz)')
            for j in np.flatnonzero(mark):
                ax.scatter(q[j,0],q[j,1],marker='x',s=45,color=colors[j],linewidths=1.7)
            if not mark.any():
                for j in np.flatnonzero(valid):ax.axvline(q[j,0],color=colors[j],lw=1,alpha=.65)
            ax.text(.02,.03,f"Search: {len(slices['doppler_indices'])} / {len(doppler)} Doppler bins",
                transform=ax.transAxes,fontsize=10,color='white',bbox=dict(facecolor='black',alpha=.5,edgecolor='none'))
            u,v=arrays['u_axis'],arrays['v_axis'];du=u[1]-u[0];dv=v[1]-v[0]
            ax=axes[row,3]
            _heatmap(fig,ax,slices['ae'].T,[u[0]-.5*du,u[-1]+.5*du,v[0]-.5*dv,v[-1]+.5*dv],
                'Range-conditioned AE','Direction cosine u','Direction cosine v')
            theta=np.linspace(0,2*np.pi,200);ax.plot(np.cos(theta),np.sin(theta),color='#94a3b8',lw=.8)
            for j in np.flatnonzero(valid):ax.scatter(q[j,2],q[j,3],marker='x',s=55,color=colors[j],linewidths=1.8)
            ax.set_xlim(-1,1);ax.set_ylim(-1,1);ax.set_aspect('equal')
        descriptions.append(dict(track_id=tid,detection_uid=member['detection_uid'],nominal_candidate_index=nominal_index,
            nominal_candidate_valid=bool(nominal['valid']),velocity_valid=member['velocity_valid'],
            nominal_doppler_search_mode=nominal['doppler_search_mode'],window_group_ids=groups.tolist()))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        fig.savefig(temporary,format='png',dpi=SETTINGS['dpi'],facecolor='white')
        temporary.replace(path)
    finally:
        fig.clear();temporary.unlink(missing_ok=True)
    return descriptions


def drawing_implementation_sha():
    functions=(relative_db,conditioned_slices,_figure_types,_empty,_heatmap,draw_frame)
    signature=digest({function.__name__:inspect.getsource(function) for function in functions})
    return LEGACY_IMPLEMENTATION_SHA if signature==LEGACY_DRAWING_SHA else signature


def plot_reusable(path,binding):
    try:
        receipt=json.loads(path.with_suffix('.json').read_text());checksum=receipt.pop('content_sha256')
        if digest(receipt)!=checksum:return False
        saved=dict(receipt['binding'])
        # A process launched before this edit may still record the whole-file SHA.
        # Accept it only while the actual drawing functions retain the old identity.
        if binding['implementation_sha256']==LEGACY_IMPLEMENTATION_SHA and saved.get('implementation_sha256')==sha_file(__file__):
            saved['implementation_sha256']=LEGACY_IMPLEMENTATION_SHA
        return saved==binding and sha_file(path)==receipt['png_sha256']
    except (OSError,ValueError,KeyError,TypeError):return False


def render_job(job):
    path=Path(job['query']);record,arrays=load_query(path)
    source=Path(record['radar_source']['file']);source_sha=sha_file(source)
    if source_sha!=record['radar_source']['sha256']:raise ValueError('Radar source changed since query: '+str(source))
    binding=dict(schema=PLOT_SCHEMA,query_npz_sha256=record['npz_sha256'],query_json_sha256=sha_file(path.with_suffix('.json')),
        radar_hdf5_sha256=source_sha,implementation_sha256=drawing_implementation_sha(),settings=SETTINGS)
    output=Path(job['png'])
    if plot_reusable(output,binding):return dict(reused=1,members=len(record['members']))
    if job['check_only']:return dict(missing_or_stale=1)
    with h5py.File(source,'r',rdcc_nbytes=8*1024*1024) as hdf5:
        if hdf5['joint_power'].shape!=(128,40,16,16):raise ValueError('Radar volume shape changed')
        for name in ('range_axis','doppler_axis','u_axis','v_axis'):
            if not np.array_equal(hdf5[name][:],arrays[name]):raise ValueError('Radar/query physical axes differ')
        members=draw_frame(output,record,arrays,hdf5)
    gc.collect()
    receipt=dict(schema=PLOT_SCHEMA,binding=binding,png_sha256=sha_file(output),
        episode_id=record['episode_id'],frame_idx=record['frame_idx'],physical_time_s=record['physical_time_s'],
        query_source=str(path),members=members,GT_used=False,data_normalized=False,display_normalized=True,
        notes='RD and AE are conditional reductions of the same joint power; markers are visual hypotheses, not assigned radar targets.')
    receipt['content_sha256']=digest(receipt);atomic_json(output.with_suffix('.json'),receipt)
    return dict(written=1,members=len(members))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default=str(PROJECT/'results/joint_processing/radar_queries'))
    p.add_argument('--plot-output',help='Separate picture directory; numerical query files are read-only')
    p.add_argument('--window',choices=('rectangular',),default='rectangular')
    p.add_argument('--episode',action='append',type=episode_name)
    p.add_argument('--frame',action='append',type=int)
    p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int)
    p.add_argument('--check-only',action='store_true');p.add_argument('--plot-workers',type=int,default=4)
    p.add_argument('--plot-episodes',type=int,default=DEFAULT_SAMPLE_EPISODES,help='Default evenly spaced episode sample size')
    p.add_argument('--plot-frames',type=int,default=DEFAULT_SAMPLE_FRAMES,help='Default evenly spaced frames per episode')
    p.add_argument('--all-visualizations',action='store_true',help='Explicitly disable sampling within the selected scope')
    # Query-stage options are accepted for the shared shell entry; existing files remain the plot inputs.
    for key in ('config','visual-root','radar-rectangular','workers','sigma-calibration-file'):p.add_argument('--'+key)
    return p


def evenly_spaced(values,limit):
    """Deterministic ordered sample, including both ends when limit >= 2."""
    values=list(values)
    if limit<1:raise ValueError('Sample size must be positive')
    if len(values)<=limit:return values
    if limit==1:return [values[(len(values)-1)//2]]
    return [values[(len(values)-1)*i//(limit-1)] for i in range(limit)]


def visualization_plan(args):
    if args.plot_workers<1 or args.start<1 or args.plot_episodes<1 or args.plot_frames<1 or (args.count is not None and args.count<1):
        raise ValueError('Positive plot-workers/start/count/plot-episodes/plot-frames required')
    root=Path(args.output).resolve();destination=Path(args.plot_output).resolve() if args.plot_output else root/'visualizations'
    if destination==root or root.is_relative_to(destination):
        raise ValueError('Plot output must not replace the numerical query root or its parent')
    windows=['rectangular']
    registered={}
    if (root/'summary.json').is_file():
        summary=json.loads((root/'summary.json').read_text())
        for relative in summary.get('artifacts',[]):
            match=re.fullmatch(r'(rectangular)/(episode_\d{6})/frame_(\d{5,})\.npz',relative)
            if match:
                window,episode,fid=match.groups()
                registered.setdefault((window,episode),set()).add(int(fid))
    available=sorted({p.name for window in windows for p in (root/window).glob('episode_*') if p.is_dir()}
        | {episode for window,episode in registered if window in windows})
    episodes=args.episode or [e for e in available if int(e.split('_')[1])>=args.start]
    if args.count is not None:episodes=episodes[:args.count]
    if not episodes or len(set(episodes))!=len(episodes) or not set(episodes)<=set(available):
        raise ValueError('Selected query episodes missing or duplicated')
    episode_pool=len(episodes)
    if args.episode is None and not args.all_visualizations:episodes=evenly_spaced(episodes,args.plot_episodes)
    jobs=[];selected_by_window={}
    for window in windows:
        for episode in episodes:
            folder=root/window/episode
            paths=[p for p in folder.glob('frame_*') if re.fullmatch(r'frame_\d+\.(npz|json)',p.name)]
            ids={int(path.stem.split('_')[1]):path.with_suffix('.npz') for path in paths}
            for fid in registered.get((window,episode),()):ids.setdefault(fid,folder/f'frame_{fid:05d}.npz')
            selected=sorted(ids) if args.frame is None else args.frame
            if args.frame is None and not args.all_visualizations:selected=evenly_spaced(selected,args.plot_frames)
            if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(ids):
                raise ValueError('Selected query frames missing or duplicated in '+window+'/'+episode)
            for fid in selected:
                path=ids[fid]
                if not path.is_file() or not path.with_suffix('.json').is_file():
                    raise ValueError('Query frame/receipt is missing; run the numerical query stage first: '+str(path))
                jobs.append(dict(query=str(path),png=str(destination/window/episode/path.with_suffix('.png').name),check_only=args.check_only))
            selected_by_window.setdefault(window,{})[episode]=selected
    scope=dict(episodes=episodes,windows=windows,frame_filter=args.frame,selected_images=len(jobs),
        episode_pool_size=episode_pool,all_visualizations=args.all_visualizations,
        episode_selection='explicit' if args.episode is not None else 'all' if args.all_visualizations else 'evenly_spaced',
        frame_selection='explicit' if args.frame is not None else 'all' if args.all_visualizations else 'evenly_spaced',
        sample_limits=dict(episodes=args.plot_episodes,frames_per_episode=args.plot_frames),
        selected_frames=selected_by_window)
    return jobs,scope


def main(argv=None):
    args=parser().parse_args(argv)
    jobs,scope=visualization_plan(args)
    root=Path(args.output).resolve();destination=Path(args.plot_output).resolve() if args.plot_output else root/'visualizations'
    print(f"[visualization] Selected {len(scope['episodes'])}/{scope['episode_pool_size']} episodes, "
        f"{len(jobs)} frame/window images; episode selection={scope['episode_selection']}, frame selection={scope['frame_selection']}.",flush=True)
    lock=None;started=False
    try:
        if not args.check_only:destination.mkdir(parents=True,exist_ok=True)
        lock_path=root/'.queries.lock'
        # Shared lock excludes numerical writers; a separate lock excludes duplicate plot writers.
        if lock_path.exists():
            lock=lock_path.open('rb');fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        writer=None
        try:
            if not args.check_only:
                writer=(destination/'.visualization.lock').open('a+b');fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not args.check_only:
                atomic_json(destination/'summary.json',dict(schema=PLOT_SCHEMA,status='running',scope=scope));started=True
            stats=Counter()
            with tqdm(total=len(jobs),desc='Radar query visualization',unit='image') as progress:
                if args.plot_workers==1:
                    results=map(render_job,jobs)
                    for result in results:
                        stats.update(result);progress.update();progress.set_postfix(reused=stats['reused'],missing=stats['missing_or_stale'])
                else:
                    with ProcessPoolExecutor(max_workers=min(args.plot_workers,len(jobs)),mp_context=multiprocessing.get_context('spawn')) as pool:
                        futures=[pool.submit(render_job,job) for job in jobs]
                        for future in as_completed(futures):
                            stats.update(future.result());progress.update();progress.set_postfix(reused=stats['reused'],missing=stats['missing_or_stale'])
            status='incomplete' if stats['missing_or_stale'] else 'complete'
            if not args.check_only:
                atomic_json(destination/'summary.json',dict(schema=PLOT_SCHEMA,status=status,scope=scope,statistics=dict(stats),settings=SETTINGS))
            print(json.dumps(dict(output=str(destination),status=status,**stats)),flush=True)
            return 1 if stats['missing_or_stale'] else 0
        except BaseException as error:
            if started:atomic_json(destination/'summary.json',dict(schema=PLOT_SCHEMA,status='failed',scope=scope,error=str(error)))
            raise
        finally:
            if writer is not None:writer.close()
    except BlockingIOError:
        raise ValueError('Query or visualization output is occupied; retry after the existing writer exits') from None
    finally:
        if lock is not None:lock.close()


if __name__=='__main__':
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError) as error:
        print('[visualization] Error: '+str(error),file=sys.stderr);raise SystemExit(2)
