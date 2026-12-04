"""One terminal progress bar for all extraction workers, plus loss summaries."""
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import torch
import torch.distributed as dist
from tqdm import tqdm
from ..layout import source_sha256

# Exact source pairs audited as display/entry-routing-only changes. Never accept arbitrary
# code drift: future edits still invalidate the cache/checkpoint normally.
SOURCE_COMPATIBILITY = {'features.py': {'c7230652f54f72c412495214e7f88b52a0246a0185b5e84068ad3398e251d4f5': '0e7823ea606b8ac29e6e1b32a414c941068146c539b1e879c059c945b2902689'}, 'train.py': {'5c519a345105e310b320725465680dd8dd1c73a6aba3ce87392fe29ec0afdd38': 'ceb5cc4ccc0d30117bd8f86c560a1ea6d4c60818f9415c6f15f2a172c6f836c7', 'b79eacfe98ab6ca62b19932e9bec27504a76a2e8170152d62762eaa18d37f1fe': 'ceb5cc4ccc0d30117bd8f86c560a1ea6d4c60818f9415c6f15f2a172c6f836c7'}}

# Phase pipeline helper extraction leaves numerical outputs and manifest fields unchanged.
SOURCE_COMPATIBILITY['pipeline.py'] = {'c85d31fd8caebd58c671ba1e9654f7472b9b38d5af064849f892cd2faedd1b7d': '970cd0be81bc5495cf973269c4ac55a1b26034ea6162fd0b18781326b9155e5c'}

SOURCE_COMPATIBILITY['pipeline.py']['1a75bad2193754a5de762e4d43712f9b924f4428fb3945bcbe18785cb388cdce'] = '970cd0be81bc5495cf973269c4ac55a1b26034ea6162fd0b18781326b9155e5c'

# Audited extraction move: AST identical, shared cache retains float32 row order.
SHARED_EXTRACTION_COMPATIBILITY = dict(features_sha='7f7a030ef2941703859c3cb0eb037b4197f89120f22a0de88f8504382296bd9d', shared_sha='c3a5a1a86631d1fd393369a2c105fdf0462af38b15197b935b9ff088ea362400', previous_raw_sha='c7230652f54f72c412495214e7f88b52a0246a0185b5e84068ad3398e251d4f5')


def shared_extraction_unchanged():
    shared=Path(__file__).parents[2]/'uav_vision/scripts/shared_observations.py'
    return source_sha256(shared)==SHARED_EXTRACTION_COMPATIBILITY['shared_sha']


def phase_source_sha(path):
    path=Path(path);current=source_sha256(path)
    if path.name=='features.py' and current==SHARED_EXTRACTION_COMPATIBILITY['features_sha'] and shared_extraction_unchanged():
        return SHARED_EXTRACTION_COMPATIBILITY['previous_raw_sha']
    if path.name=='features.py':return compatible_source_sha(path)
    return compatible_source_sha(path) if path.name=='pipeline.py' else current

def compatible_source_sha(path):
    path=Path(path)
    current=source_sha256(path)
    if path.name=='features.py' and current==SHARED_EXTRACTION_COMPATIBILITY['features_sha']:
        if shared_extraction_unchanged():current=SHARED_EXTRACTION_COMPATIBILITY['previous_raw_sha']
        else:
            shared=Path(__file__).parents[2]/'uav_vision/scripts/shared_observations.py'
            return hashlib.sha256(path.read_bytes()+shared.read_bytes()).hexdigest()
    return SOURCE_COMPATIBILITY.get(path.name,{}).get(current,current)


def write_json(path,value):
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value)+'\n')
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


class ExtractionProgress:
    """Each worker writes a throttled counter; only rank 0 renders their sum.

    No per-frame distributed collective: fast GPUs never wait for slow GPUs.
    Completion includes cache verification and final episode writes.
    """
    def __init__(self,output,rank,world,total_frames,total_episodes):
        self.directory=Path(output)/'.progress'
        self.directory.mkdir(parents=True,exist_ok=True)
        self.rank,self.world=rank,world
        self.total_frames,self.total_episodes=total_frames,total_episodes
        self.counts=dict(frames=0,episodes=0,reused_frames=0)
        self.last_write=0.
        self.stop=threading.Event()
        self.thread=None;self.bar=None

    def __enter__(self):
        # The launcher's job lock prevents concurrent runs sharing these files.
        if self.rank==0:
            for rank in range(self.world):write_json(self.directory/f'rank_{rank}.json',self.counts)
        if self.world>1:dist.barrier()
        if self.rank==0:
            self.bar=tqdm(total=self.total_frames,desc='Frozen ROI total',unit='frame',dynamic_ncols=True)
            self.thread=threading.Thread(target=self.monitor,daemon=True)
            self.thread.start()
        return self

    def advance(self,frames=0,episodes=0,reused_frames=0):
        for key,value in dict(frames=frames,episodes=episodes,reused_frames=reused_frames).items():self.counts[key]+=value
        if episodes or time.monotonic()-self.last_write>=.5:self.flush()

    def flush(self):
        write_json(self.directory/f'rank_{self.rank}.json',self.counts)
        self.last_write=time.monotonic()

    def totals(self):
        counts=dict(frames=0,episodes=0,reused_frames=0)
        for rank in range(self.world):
            row=json.loads((self.directory/f'rank_{rank}.json').read_text())
            for key in counts:counts[key]+=row[key]
        return counts

    def refresh(self):
        counts=self.totals()
        self.bar.set_postfix(episodes=f'{counts["episodes"]}/{self.total_episodes}',
            reused=counts['reused_frames'],refresh=False)
        self.bar.update(counts['frames']-self.bar.n)

    def monitor(self):
        while not self.stop.wait(.25):self.refresh()

    def __exit__(self,kind,error,traceback):
        try:
            self.flush()
            if kind is None and self.world>1:dist.barrier()
        finally:
            if self.rank==0:
                self.stop.set()
                if self.thread:self.thread.join()
                self.refresh();self.bar.close()


def global_loss_stats(loss,huber,nll,count,world):
    """Sample-weighted metrics only; do not modify the loss used for backward."""
    values=torch.stack([loss.detach()*count,huber.detach()*count,nll.detach()*count,loss.new_tensor(count)])
    if world>1:dist.all_reduce(values)
    return values
