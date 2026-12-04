"""Plot epoch-averaged train/validation losses without loading model weights."""
from ..layout import baseline_path
import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def plot_history(output):
    output=Path(output)
    rows=[json.loads(line) for line in (output/'history.jsonl').read_text().splitlines() if line.strip()]
    if not rows:raise ValueError('Training history is empty')
    # A repeated epoch after interrupted logging uses its last complete record.
    rows=sorted({int(row['epoch']):row for row in rows}.values(),key=lambda row:row['epoch'])
    epochs=np.array([row['epoch'] for row in rows])
    metrics_path=output/'metrics.json'
    best_epoch=json.loads(metrics_path.read_text())['best_epoch'] if metrics_path.exists() else None
    if not os.environ.get('MPLCONFIGDIR'):
        cache=Path(tempfile.gettempdir())/f'group_targets_matplotlib_{os.getuid()}'
        cache.mkdir(parents=True,exist_ok=True)
        os.environ['MPLCONFIGDIR']=str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    panels=[('Total loss','train_loss','loss'),('Huber loss','train_huber','huber'),
            ('Gaussian NLL (unweighted)','train_gaussian_nll','gaussian_nll')]
    with plt.rc_context({'font.size':11,'axes.spines.top':False,'axes.spines.right':False}):
        fig,axes=plt.subplots(1,3,figsize=(16.5,5))
        try:
            for ax,(title,train_key,val_key) in zip(axes,panels):
                training=np.array([row.get(train_key,np.nan) for row in rows],dtype=float)
                validation=np.array([row['validation'].get(val_key,np.nan) for row in rows],dtype=float)
                ax.plot(epochs,training,color='#2675b8',lw=2,label='Train (epoch average)')
                ax.plot(epochs,validation,color='#db6635',lw=2,label='Validation')
                if best_epoch in epochs:
                    ax.axvline(best_epoch,color='#606773',ls='--',lw=1,alpha=.75)
                    index=int(np.where(epochs==best_epoch)[0][0])
                    ax.scatter([best_epoch],[validation[index]],color='#db6635',s=35,zorder=3)
                ax.set(title=title,xlabel='Epoch',ylabel='Loss')
                ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
                ax.grid(alpha=.18)
                ax.legend(loc='lower left' if val_key=='gaussian_nll' else 'upper right',fontsize=9,frameon=False)
            fig.suptitle('Visual ray-depth training: loss curves',fontsize=16,y=.98)
            note='Train: sample-weighted across all GPUs. Validation: full matched-target split.'
            if best_epoch is not None:note+=f' Dashed line: best depth MAE at epoch {best_epoch}.'
            fig.text(.5,.025,note,ha='center',fontsize=9,color='#515765')
            fig.tight_layout(rect=(0,.06,1,.93))
            path=output/'loss_curves.png';temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
            try:
                fig.savefig(temporary,format='png',dpi=180,facecolor='white')
                temporary.replace(path)
            finally:temporary.unlink(missing_ok=True)
        finally:plt.close(fig)
    return path


def main():
    parser=argparse.ArgumentParser(description='Render existing epoch loss history; no training or GPU required')
    parser.add_argument('--output',type=Path,default=baseline_path())
    args=parser.parse_args()
    with (args.output/'.training.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Training is running; its final step will save the loss plot automatically')
        print(plot_history(args.output))


if __name__=='__main__':main()
