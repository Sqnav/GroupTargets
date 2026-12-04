"""Sequence-aware detection using only past frames."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import io
import json
import os
from pathlib import Path
import time
import traceback

import cv2
import numpy as np
from PIL import Image

from . import dinov3_inference as base
from .temporal_filter import configuration, digest, centers, warp, associate, estimate_motion, _write, group_sequences



from .shared_observations import ObservationStore, rows_for


def group_jobs(jobs):
    records=[dict(identity=dict(source_rgb=str(source)),job=(source,stem)) for source,stem in jobs]
    return [[r['job'] for r in sequence] for sequence in group_sequences(records)]


def assign_jobs(groups,count):
    assigned=[[] for _ in range(count)];loads=[0]*count
    for group in sorted(groups,key=len,reverse=True):
        rank=min(range(count),key=lambda i:(loads[i],i))
        assigned[rank].extend(group);loads[rank]+=len(group)
    return assigned


def stream_configuration(enabled=True):
    return dict(configuration(enabled), method='rgb_motion_surplus_confirmation_v5',
        unmatched_policy='confirm_only_surplus_after_all_established_matched',
        confirmation_frames=2, confirmed_max_gap=1,
        duplicate_center_px=12., duplicate_iou=.2,
        execution_mode='integrated', association_direction='past_only',
        lookahead_frames=0, history_frames=2, maximum_buffer_frames=3,
        boundary_policy='preserve_first', stream_sha256=base.sha256(__file__),
        tracking=dict(enabled=False, identity_owner='association'))


def duplicate_indices(rows, support, config):
    """Suppress only a nearby lower-score duplicate of a supported detection."""
    rejected = []
    for i, candidate in enumerate(rows):
        if support[i]:
            continue
        a = np.asarray(candidate['bbox_xyxy'], dtype=float)
        for j, confirmed in enumerate(rows):
            if not support[j] or confirmed['detection_score'] <= candidate['detection_score']:
                continue
            b = np.asarray(confirmed['bbox_xyxy'], dtype=float)
            distance = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2)
            intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
            union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
            if distance <= config['duplicate_center_px'] and intersection / union >= config['duplicate_iou']:
                rejected.append(i)
                break
    return rejected


def surplus_pending(confirmed, previous_confirmed, matched_previous):
    """Require complete established-target coverage before withholding extras."""
    established = {i for i, accepted in enumerate(previous_confirmed) if accepted}
    if not established or not established.issubset(matched_previous):
        return []
    if len(confirmed) <= len(established):
        return []
    return [i for i, accepted in enumerate(confirmed) if not accepted]


class TemporalStream:
    """Finalize each detection using at most two earlier frames."""
    def __init__(self, count, config):
        self.count = count
        self.config = config
        self.history = []
        self.next_input = 0

    def push(self, node):
        index = self.next_input
        self.next_input += 1
        node['index'] = index
        raw_rows = node['raw_rows']
        support = [[] for _ in raw_rows]
        velocity = np.zeros((len(raw_rows), 2))
        matched_previous = set()
        confirmed = [False] * len(raw_rows)
        streak = [1] * len(raw_rows)
        matrix, reliable = np.eye(3), True
        enabled = self.config['enabled']
        if enabled and self.history:
            previous = self.history[-1]
            matrix, reliable = estimate_motion(previous['gray'], node['gray'], node['scale'], self.config)
            if reliable:
                left, _ = centers(previous['raw_rows'])
                right, _ = centers(raw_rows)
                for i, j in associate(previous['raw_rows'], raw_rows, matrix, self.config, previous['velocity']):
                    matched_previous.add(i)
                    support[j].append(previous['frame_id'])
                    velocity[j] = right[j] - warp(left[i:i+1], matrix)[0]
                    streak[j] = previous['streak'][i] + 1
                    confirmed[j] = previous['confirmed'][i] or streak[j] >= self.config['confirmation_frames']

                if len(self.history) == 2 and previous['reliable']:
                    older = self.history[0]
                    left_ids = [i for i in range(len(older['raw_rows'])) if i not in previous['matched_previous']]
                    right_ids = [j for j, neighbors in enumerate(support) if not neighbors]
                    for i, j in associate([older['raw_rows'][k] for k in left_ids],
                            [raw_rows[k] for k in right_ids], matrix @ previous['motion'],
                            self.config, older['velocity'][left_ids], steps=2):
                        support[right_ids[j]].append(older['frame_id'])
                        # A gap can recover an established target, but cannot
                        # confirm a candidate that appeared only intermittently.
                        confirmed[right_ids[j]] = older['confirmed'][left_ids[i]]

        preserve = not enabled or not self.history or not reliable
        if not self.history or not enabled:
            confirmed = [True] * len(raw_rows)
        pending = [] if preserve else surplus_pending(
            confirmed, self.history[-1]['confirmed'], matched_previous)
        duplicates = [] if preserve else duplicate_indices(raw_rows, support, self.config)
        removed = sorted(set(pending + duplicates))
        for i in duplicates:
            confirmed[i] = False
            streak[i] = 0
        # Association failures cannot demote otherwise retained detections.
        for i in range(len(raw_rows)):
            if i not in pending and i not in duplicates:
                confirmed[i] = True
        rejected = set(removed)
        rows = [row for i, row in enumerate(raw_rows) if i not in rejected]
        policy = 'disabled' if not enabled else 'first_frame' if not self.history else (
            'uncertain_motion' if not reliable else 'surplus_confirmation')
        raw_checksum = digest(raw_rows)
        metadata = dict(configuration=self.config, input_detections_sha256=raw_checksum,
            input_count=len(raw_rows), kept_count=len(rows), policy=policy,
            neighbor_frame_indices=support, removed_indices=removed,
            tentative_indices=[i for i, accepted in enumerate(confirmed) if not accepted],
            confirmed_indices=[i for i, accepted in enumerate(confirmed) if accepted],
            consecutive_observations=streak, tracking_detections_sha256=digest(rows))
        metadata['input_key'] = digest(dict(decision=metadata, inputs=[
            (frame['identity'], frame['raw_checksum']) for frame in self.history
        ] + [(node['identity'], raw_checksum)]))
        history_frame = {key: node[key] for key in ('identity', 'gray', 'raw_rows', 'frame_id')}
        history_frame.update(motion=matrix, reliable=reliable, velocity=velocity,
            matched_previous=matched_previous, raw_checksum=raw_checksum,
            confirmed=confirmed, streak=streak)
        self.history.append(history_frame)
        self.history = self.history[-2:]
        return [(node, rows, metadata)]

    def finish(self):
        if self.next_input != self.count:
            raise ValueError('Incomplete online sequence')
        return []


def prepare(job,binding,legacy):
    source,stem=map(Path,job);picture=stem.with_suffix('.png');receipt=stem.with_suffix('.json')
    if any(p.is_symlink() for p in (picture,receipt,*receipt.parents)):
        raise ValueError('Unexpected detection output symbolic link')
    raw=source.read_bytes();identity=dict(binding,source_rgb=str(source),source_rgb_sha256=hashlib.sha256(raw).hexdigest())
    old=json.loads(receipt.read_text()) if receipt.exists() else None
    rows=None;valid=False
    if old is not None and old.get('identity')==identity:
        if 'single_frame_detections' in old:
            candidate=old['single_frame_detections']
            if digest(candidate)==old.get('single_frame_detections_sha256'):rows=candidate
        elif not old.get('temporal_filter'):
            if digest(old['detections'])==old.get('detections_sha256'):rows=old['detections']
        elif str(receipt) in legacy and legacy[str(receipt)]['identity']==identity:
            rows=legacy[str(receipt)]['detections']
        valid=(old.get('detected_count')==len(old['detections']) and
            digest(old['detections'])==old.get('detections_sha256') and picture.is_file() and
            base.sha256(picture)==old.get('image_sha256'))
    with Image.open(io.BytesIO(raw)) as image:rgb=np.asarray(image.convert('RGB'))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);scale=min(1.,640/gray.shape[1])
    if scale!=1:gray=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    frame_id=int(source.stem.split('_')[-1]) if source.stem.startswith('frame_') and source.stem[6:].isdigit() else 0
    return dict(identity=identity,rgb=rgb,gray=gray,scale=scale,raw_rows=rows,
        picture=picture,receipt=receipt,old=old,valid=valid,frame_id=frame_id)


def save_final(node,rows,metadata,settings):
    old=node['old'];checksum=digest(rows)
    if (node['valid'] and old.get('temporal_filter',{}).get('input_key')==metadata['input_key'] and
            old.get('detections_sha256')==checksum and
            old.get('single_frame_detections_sha256')==metadata['input_detections_sha256']):
        return 'reused'
    picture=node['picture'];receipt=node['receipt'];picture.parent.mkdir(parents=True,exist_ok=True)
    if node['valid'] and old.get('detections_sha256')==checksum:image_hash=old['image_sha256']
    else:
        temporary=picture.with_name(picture.name+f'.{os.getpid()}.tmp')
        if temporary.is_symlink():raise ValueError('Unexpected temporary detection image link')
        try:
            with base.draw(node['rgb'],rows) as image:
                image.save(temporary,format='PNG',compress_level=settings['png_compress_level'])
            temporary.replace(picture)
        finally:temporary.unlink(missing_ok=True)
        image_hash=base.sha256(picture)
    _write(receipt,dict(identity=node['identity'],detected_count=len(rows),detections=rows,
        detections_sha256=checksum,image_sha256=image_hash,execution=settings,
        single_frame_detections=node['raw_rows'],single_frame_detections_sha256=digest(node['raw_rows']),
        temporal_filter=metadata, render_contract='detection_without_identity_v1', tracking=dict(enabled=False, identity_owner='association')))
    return 'written'


def worker(jobs,weights,device,confidence,binding,queue):
    config=stream_configuration(os.environ.get('CGT_DINO_TEMPORAL_ENABLED','1')=='1')
    settings=dict(adapter='online_sequence_detection_v1',adapter_sha256=base.sha256(__file__),
        io_workers=int(os.environ.get('CGT_DINO_IO_WORKERS','4')),
        prefetch=int(os.environ.get('CGT_DINO_PREFETCH','4')),
        png_compress_level=int(os.environ.get('CGT_DINO_PNG_LEVEL','1')),
        inference_batch_size=1,physical_gpus=os.environ.get('CGT_SELECTED_GPUS'),gpu_uuids=os.environ.get('CGT_SELECTED_GPU_UUIDS'))
    stats=dict(configuration=config,frames=0,input_detections=0,kept_detections=0,
        rewritten_frames=0,reused_frames=0,sequences=0,workers=1,elapsed_seconds=0.)
    detector=None;pending=set();legacy={}
    try:
        cv2.setNumThreads(1)
        if jobs:
            # Import only a legacy cache that is explicitly bound to this detector.
            common=Path(os.path.commonpath([str(Path(stem).parent) for _,stem in jobs]))
            for parent in (common,*common.parents):
                summary=parent/'summary.json'
                if not summary.is_file():continue
                previous=json.loads(summary.read_text())
                if previous.get('identity')==binding and previous.get('single_frame_cache'):
                    from .temporal_filter import read_inputs
                    legacy={str(parent/key):value for key,value in read_inputs(parent,previous).items()}
                break
        with ThreadPoolExecutor(max_workers=2) as readers,ThreadPoolExecutor(max_workers=settings['io_workers']) as writers:
            def commit(ready):
                for node,rows,metadata in ready:
                    stats['frames']+=1;stats['input_detections']+=len(node['raw_rows']);stats['kept_detections']+=len(rows)
                    pending.add(writers.submit(save_final,node,rows,metadata,settings))
                done={f for f in pending if f.done()}
                if len(pending)>=2*settings['io_workers']:done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    kind=future.result();pending.remove(future)
                    stats['reused_frames' if kind=='reused' else 'rewritten_frames']+=1;queue.put((kind,None))

            for group in group_jobs(jobs):
                stats['sequences']+=1;stream=TemporalStream(len(group),config);iterator=iter(group);loads=[]
                for _ in range(settings['prefetch']):
                    job=next(iterator,None)
                    if job is not None:loads.append(readers.submit(prepare,job,binding,legacy))
                while loads:
                    node=loads.pop(0).result();job=next(iterator,None)
                    if job is not None:loads.append(readers.submit(prepare,job,binding,legacy))
                    if detector is None:
                        detector=ObservationStore(weights,device,confidence)
                        if detector.binding['weights_sha256']!=binding['weights_sha256']:
                            raise ValueError('Checkpoint changed during sequence detection')
                    observation=detector.get(node['identity']['source_rgb'],node['rgb'])
                    if observation['identity']['source_rgb_sha256']!=node['identity']['source_rgb_sha256']:
                        raise ValueError('RGB changed during detection')
                    node['raw_rows']=rows_for(observation)
                    started=time.monotonic();ready=stream.push(node);stats['elapsed_seconds']+=time.monotonic()-started
                    commit(ready)
                started=time.monotonic();ready=stream.finish();stats['elapsed_seconds']+=time.monotonic()-started;commit(ready)
            for future in pending:
                kind=future.result();stats['reused_frames' if kind=='reused' else 'rewritten_frames']+=1;queue.put((kind,None))
        stats['removed_detections']=stats['input_detections']-stats['kept_detections']
        queue.put(('temporal_stats',stats));queue.put(('done',None))
    except BaseException:
        queue.put(('error',traceback.format_exc()));raise
