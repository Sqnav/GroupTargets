"""Bounded continuous-query diagnostics; attention is not echo ownership."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def write_visualizations(root, metrics, max_episodes=5):
    """Plot paired metrics and the first valid frame in a few validation episodes.

    No GT is used to choose radar tokens. Full per-frame soft links remain in
    predictions; plotting is deliberately bounded to avoid all-frame I/O.
    """
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/f'gsjem_plots_{os.getuid()}'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    root=Path(root); output=root/'visualizations'; output.mkdir(parents=True,exist_ok=True)
    artifacts=[]
    names=list(metrics['models']); colors=['#7b8794','#f4a340','#7c64aa','#2878b5']
    fig,axes=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
    panels=[('position_rmse_m','Current-frame 3D RMSE (m)',1),
            ('depth_rmse_m','Projected-depth RMSE (m)',1),
            ('success_1m','All-GT success within 1 m (%)',100)]
    for ax,(key,title,scale) in zip(axes,panels):
        values=[metrics['models'][name]['overall'][key] for name in names]
        values=[np.nan if value is None else value*scale for value in values]
        bars=ax.bar(names,values,color=colors[:len(names)])
        for bar,value in zip(bars,values):
            if np.isfinite(value): ax.text(bar.get_x()+bar.get_width()/2,value,f'{value:.3f}',ha='center',va='bottom',fontsize=12)
        ax.set_title(title,fontsize=14);ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True);ax.margins(y=.18)
    fig.suptitle('Same validation frames and detection/GT matches',fontsize=16)
    path=output/'validation_comparison.png';fig.savefig(path,dpi=150);plt.close(fig);artifacts.append(str(path.relative_to(root)))

    seen=set()
    with (root/'Full/validation_predictions.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);episode=row['episode_id']
            if episode in seen or not any(row['localization_valid']):continue
            seen.add(episode)
            # Show actual continuous updates and numerical queries, independent
            # of GT. Pick a member by largest predicted correction, never error.
            history=np.asarray(row['depth_history'],float)
            sigma=np.asarray(row['sigma_history'],float)
            depths=np.asarray(row['sample_depth_history'],float)
            active=np.asarray(row['sample_valid_history'],bool)
            coverage=np.asarray(row['query_coverage_history'],float)
            bounds=np.asarray(row['search_bounds_history'],float)
            counts=np.asarray(row['sample_count_history'],int)
            expanded=np.asarray(row['search_expanded_history'],bool)
            valid=np.asarray(row['localization_valid'],bool)
            members=np.flatnonzero(valid)
            selected=int(members[np.argmax(np.abs(history[members,-1]-history[members,0]))])
            fig,axes=plt.subplots(1,3,figsize=(18,5),constrained_layout=True)
            for i in members:
                axes[0].plot(np.arange(history.shape[1]),history[i]-history[i,0],marker='o',label=f"UAV {row['track_ids'][i]}")
            axes[0].axhline(0,color='gray',lw=.8);axes[0].set(xlabel='Continuous update round',ylabel='Depth change from visual mean (m)',title='Direct depth regression')
            axes[0].legend(fontsize=9,ncol=2);axes[0].grid(alpha=.2)
            for t in range(depths.shape[1]):
                keep=active[selected,t]
                axes[1].plot(bounds[selected,t],[t,t],color='lightgray',linewidth=7,zorder=1)
                axes[1].scatter(depths[selected,t,keep],np.full(int(keep.sum()),t),c=coverage[selected,t,keep],vmin=0,vmax=1,cmap='viridis',zorder=2)
                axes[1].errorbar(history[selected,t],t,xerr=sigma[selected,t],fmt='rx',capsize=3,zorder=3)
            axes[1].set(xlabel='Ray depth (m)',ylabel='Sampling round',title=f"UAV {row['track_ids'][selected]}: queries / estimate ± sigma")
            axes[1].set_yticks(range(depths.shape[1]));axes[1].grid(alpha=.2)
            im=axes[2].imshow(counts,aspect='auto',cmap='Blues',vmin=0,vmax=max(1,int(counts.max())))
            for i in range(counts.shape[0]):
                for t in range(counts.shape[1]):axes[2].text(t,i,str(counts[i,t])+(' ↑' if expanded[i,t] else ''),ha='center',va='center',fontsize=10)
            axes[2].set_yticks(range(len(row['track_ids'])),[f'UAV {i}' for i in row['track_ids']])
            axes[2].set_xticks(range(counts.shape[1]),range(counts.shape[1]));axes[2].set(xlabel='Sampling round',title='Numerical sample counts (↑ expanded)')
            fig.colorbar(im,ax=axes[2],fraction=.035)
            fig.suptitle(f'{episode} / frame {row["frame_idx"]:05d} — numerical samples are not depth classes',fontsize=14)
            path=output/f"{episode}_frame_{row['frame_idx']:05d}_sampling.png"
            fig.savefig(path,dpi=140);plt.close(fig);artifacts.append(str(path.relative_to(root)))
            links=np.asarray(row['member_evidence_attention'],float)
            if links.ndim!=2 or not links.shape[0] or not links.shape[1]:continue
            observer=np.asarray(row['observer_evidence_attention'],float)
            # Most attended evidence across all members/observer, never a GT peak.
            score=np.maximum(links.max(axis=0),observer)
            chosen=np.argsort(-score,kind='stable')[:16]
            labels=[f"E{row['evidence_indices'][i]}" for i in chosen]
            member_labels=[f'UAV {tid}' for tid in row['track_ids']]
            source=np.asarray(row['evidence_source_attention'],float)
            peer=np.asarray(row['member_attention'],float)
            fig,axes=plt.subplots(1,3,figsize=(20,6),constrained_layout=True)
            plots=[(np.vstack((links[:,chosen],observer[chosen])),labels,member_labels+['Observer'],
                    'Member / observer attention to evidence'),
                   (source[chosen].T,labels,member_labels+['Observer','Unknown'],
                    'Evidence attention to joint sources'),
                   (peer,member_labels,member_labels,'Cross-member relation attention')]
            for ax,(array,xlabels,ylabels,title) in zip(axes,plots):
                im=ax.imshow(array,aspect='auto',vmin=0,vmax=1,cmap='viridis')
                ax.set_xticks(range(len(xlabels)),xlabels,rotation=65,ha='right',fontsize=10)
                ax.set_yticks(range(len(ylabels)),ylabels,fontsize=11);ax.set_title(title,fontsize=13)
                fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
            fig.suptitle(f"{episode} / frame {row['frame_idx']:05d} — soft computational links, not echo ownership",fontsize=15)
            path=output/f"{episode}_frame_{row['frame_idx']:05d}_associations.png"
            fig.savefig(path,dpi=140);plt.close(fig);artifacts.append(str(path.relative_to(root)))
            if len(seen)>=max_episodes:break
    return artifacts


def main(argv=None):
    import argparse
    from ..scripts.common import sha_file
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True);parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args(argv);root=Path(args.root)
    try:
        metrics=json.loads((root/'metrics.json').read_text())
        marker=json.loads((root/'complete.json').read_text())
        paths=[p for p in marker['artifacts_sha256'] if p.startswith('visualizations/')]
        if args.check_only:
            return 0 if paths and all(sha_file(root/p)==marker['artifacts_sha256'][p] for p in paths) else 1
        # This entry regenerates only already declared images. Training remains
        # responsible for publishing a complete model/output receipt.
        made=write_visualizations(root,metrics)
        if set(made)!=set(paths) or any(sha_file(root/p)!=marker['artifacts_sha256'][p] for p in made):
            print('Plots regenerated; rerun the normal entry to refresh output verification.')
        print('[visualizations] '+str(root/'visualizations'))
        return 0
    except (OSError,ValueError,KeyError) as error:
        print('[visualizations] Continuous GS-JEM results are not complete: '+str(error));return 1


if __name__=='__main__':raise SystemExit(main())
