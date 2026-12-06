"""Small deterministic sample of shared evidence, never a full frame sweep."""
import json
from pathlib import Path
import numpy as np
from ..scripts.common import atomic_json,sha_file


def evenly_spaced(values,limit):
    values=sorted(values)
    return [values[i] for i in np.unique(np.linspace(0,len(values)-1,min(limit,len(values)),dtype=int))] if values else []


def plot_frame(path,destination):
    p=Path(path);destination=Path(destination);receipt=destination.with_suffix('.json')
    if receipt.resolve()==p.with_suffix('.json').resolve():raise ValueError('Plot receipt must be separate from numerical source metadata')
    binding=dict(npz_sha256=sha_file(p),metadata_sha256=sha_file(p.with_suffix('.json')),plotting_sha256=sha_file(__file__))
    try:
        previous=json.loads(receipt.read_text())
        if previous['binding']==binding and sha_file(destination)==previous['image_sha256']:return destination
    except (OSError,ValueError,KeyError,TypeError):pass
    import os,tempfile
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/f'group_targets_shared_plots_{os.getuid()}'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    record=json.loads(p.with_suffix('.json').read_text())
    with np.load(p,allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
    tokens=arrays['evidence_tokens'];e=len(tokens);ids=arrays['candidate_track_ids']
    fig,axes=plt.subplots(1,2,figsize=(15,6),constrained_layout=True)
    if e:
        power=10*np.log10(np.maximum(tokens[:,8],1e-30)/max(float(tokens[:,8].max()),1e-30))
        image=axes[0].scatter(tokens[:,0],tokens[:,1],c=power,cmap='viridis',vmin=-45,vmax=0,
            s=35+30*np.log1p(arrays['evidence_member_degree']),edgecolors='black',linewidths=.5)
        fig.colorbar(image,ax=axes[0],label='Region peak power relative to retained maximum (dB)')
        for i in range(min(e,8)):axes[0].annotate(f'E{i}',tokens[i,:2],xytext=(4,5 if i%2==0 else -14),textcoords='offset points',fontsize=11)
        access=arrays['member_evidence_access'].astype(float)
        matrix=np.vstack([access,arrays['observer_evidence_overlap'][None,:],arrays['background_unexplained_bin_fraction'][None,:]])
        heat=axes[1].imshow(matrix,aspect='auto',interpolation='nearest',vmin=0,vmax=1,cmap='magma')
        axes[1].set_yticks(range(len(ids)+2),[*(f'UAV {i}' for i in ids),'Observer prior','Unexplained bins'],fontsize=11)
        axes[1].set_xlabel('Evidence region ID');axes[1].set_xticks(range(0,e,max(1,e//12)),[f'E{i}' for i in range(0,e,max(1,e//12))])
        fig.colorbar(heat,ax=axes[1],label='Member access / auxiliary region overlap')
    else:
        for axis in axes:axis.text(.5,.5,'No retained radar evidence',transform=axis.transAxes,ha='center')
    axes[0].set_xlabel('Radar range (m)');axes[0].set_ylabel('FFT Doppler frequency (Hz)')
    axes[0].set_title('Mixed-response regions; a region is not a UAV')
    axes[1].set_title('Many-to-many access; no one-to-one assignment')
    fig.suptitle(f"{record['episode_id']} frame {record['frame_idx']} | {record['window']} | exploratory={record['input_status']['exploratory']}",fontsize=14)
    destination.parent.mkdir(parents=True,exist_ok=True)
    try:fig.savefig(destination,dpi=120)
    finally:plt.close(fig)
    atomic_json(receipt,dict(binding=binding,image_sha256=sha_file(destination)))
    return destination


def plot_samples(output,results,config):
    episodes=evenly_spaced({Path(r['directory']).name for r in results},config['plot_episodes']);artifacts=[];selected=[]
    for result in sorted(results,key=lambda x:x['directory']):
        directory=Path(result['directory'])
        if directory.name not in episodes:continue
        rows=json.loads((directory/'frame_metrics.json').read_text())['frames']
        names=evenly_spaced([row['file'] for row in rows],config['plot_frames'])
        for name in names:
            path=Path(output)/'visualizations'/result['window']/directory.name/Path(name).with_suffix('.png')
            artifacts.append(plot_frame(directory/name,path));artifacts.append(path.with_suffix('.json'));selected.append(str(path.relative_to(output)))
    from ..scripts.common import atomic_json
    manifest=Path(output)/'visualizations/selection.json'
    atomic_json(manifest,dict(episodes=episodes,selection='evenly_spaced',max_frames_per_episode=config['plot_frames'],images=selected))
    artifacts.append(manifest)
    return artifacts
