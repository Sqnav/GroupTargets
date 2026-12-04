"""RGB-only temporal support filtering with recoverable single-frame inputs."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

from .dinov3_detector import sha256
from .dinov3_inference import draw


def _write(path,value):
    path=Path(path);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    if path.is_symlink() or temporary.is_symlink():raise ValueError('Unexpected temporal metadata symbolic link')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def configuration(enabled=True):
    return dict(method='rgb_motion_temporal_support_v1',enabled=enabled,window=3,max_gap=1,
        min_radius_px=16.,radius_box_diagonals=1.,max_size_ratio=2.5,
        motion_width=640,min_motion_inliers=10,min_motion_fraction=.4,
        boundary_policy='preserve',uncertain_motion_policy='preserve',
        labels_used=False,source_sha256=sha256(__file__))


def centers(rows):
    boxes=np.asarray([r['bbox_xyxy'] for r in rows],dtype=float).reshape(-1,4)
    return (boxes[:,:2]+boxes[:,2:])/2,boxes[:,2:]-boxes[:,:2]


def warp(points,matrix):
    return points@matrix[:2,:2].T+matrix[:2,2]


def estimate_motion(first,second,scale,config):
    """RANSAC camera-motion approximation from forward/backward RGB features."""
    identity=np.eye(3)
    if first.shape!=second.shape:return identity,False
    points=cv2.goodFeaturesToTrack(first,maxCorners=300,qualityLevel=.01,minDistance=8)
    if points is None or len(points)<config['min_motion_inliers']:return identity,False
    params=dict(winSize=(25,25),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    forward,valid,_=cv2.calcOpticalFlowPyrLK(first,second,points,None,**params)
    if forward is None:return identity,False
    backward,back_valid,_=cv2.calcOpticalFlowPyrLK(second,first,forward,None,**params)
    if backward is None:return identity,False
    good=(valid.ravel()>0)&(back_valid.ravel()>0)&(np.linalg.norm((backward-points)[:,0],axis=1)<1.5)
    if int(good.sum())<config['min_motion_inliers']:return identity,False
    cv2.setRNGSeed(0)
    matrix,inliers=cv2.estimateAffinePartial2D(points[good,0],forward[good,0],
        method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=1000,confidence=.99)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():return identity,False
    size_scale=np.sqrt(abs(np.linalg.det(matrix[:,:2])))
    reliable=(int(inliers.sum())>=config['min_motion_inliers'] and float(inliers.mean())>=config['min_motion_fraction']
        and .65<=size_scale<=1.55)
    if not reliable:return identity,False
    result=np.eye(3);result[:2]=matrix;result[:2,2]/=scale
    return result,True


def associate(first,second,matrix,config,velocity=None,steps=1):
    """One-to-one motion/size gated assignment, in original image pixels."""
    if not first or not second:return []
    left,left_size=centers(first);right,right_size=centers(second)
    predicted=warp(left,matrix)
    if velocity is not None:predicted+=(np.asarray(velocity)@matrix[:2,:2].T)*steps
    scale=np.sqrt(abs(np.linalg.det(matrix[:2,:2])))
    predicted_size=left_size*scale
    ratio=np.maximum(predicted_size[:,None]/right_size[None],right_size[None]/predicted_size[:,None])
    radius=np.maximum(config['min_radius_px'],config['radius_box_diagonals']*
        np.maximum(np.linalg.norm(predicted_size,axis=1)[:,None],np.linalg.norm(right_size,axis=1)[None]))
    distance=np.linalg.norm(predicted[:,None]-right[None],axis=2)
    allowed=(ratio.max(axis=2)<=config['max_size_ratio'])&(distance<=radius)
    cost=distance/radius+.25*np.abs(np.log(predicted_size[:,None]/right_size[None])).sum(axis=2)
    a,b=linear_sum_assignment(np.where(allowed,cost,1.e6))
    return [(int(i),int(j)) for i,j in zip(a,b) if allowed[i,j]]


def support_masks(detections,motions,reliable,config):
    """Main 3-frame support plus one-frame dropout bridging; preserve endpoints."""
    count=len(detections);support=[[set() for _ in rows] for rows in detections]
    velocities=[np.zeros((len(rows),2)) for rows in detections]
    forward=[set() for _ in detections];backward=[set() for _ in detections]
    for t,matrix in enumerate(motions):
        if not reliable[t]:continue
        first,_=centers(detections[t]);second,_=centers(detections[t+1])
        for i,j in associate(detections[t],detections[t+1],matrix,config,velocities[t]):
            support[t][i].add(t+1);support[t+1][j].add(t)
            forward[t].add(i);backward[t+1].add(j)
            velocities[t+1][j]=second[j]-warp(first[i:i+1],matrix)[0]
    for t in range(count-2):
        if not reliable[t] or not reliable[t+1]:continue
        left=[i for i in range(len(detections[t])) if i not in forward[t]]
        right=[j for j in range(len(detections[t+2])) if j not in backward[t+2]]
        matrix=motions[t+1]@motions[t]
        for i,j in associate([detections[t][i] for i in left],[detections[t+2][j] for j in right],
                matrix,config,velocities[t][left],steps=2):
            support[t][left[i]].add(t+2);support[t+2][right[j]].add(t)
    masks=[];reasons=[]
    for t,rows in enumerate(detections):
        boundary=t==0 or t==count-1
        uncertain=any(not reliable[k] for k in (t-1,t) if 0<=k<len(reliable))
        preserve=not config['enabled'] or boundary or uncertain
        masks.append([preserve or bool(neighbors) for neighbors in support[t]])
        reasons.append('disabled' if not config['enabled'] else 'boundary' if boundary else
            'uncertain_motion' if uncertain else 'neighbor_support')
    return masks,support,reasons


def safe_path(output,relative):
    relative=Path(relative)
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid temporal cache path')
    path=output/relative
    if any(p.is_symlink() for p in (path,*path.parents)) or not path.resolve().is_relative_to(output):
        raise ValueError('Unexpected temporal output symbolic link')
    return path


def stat_identity(source):
    info=source.stat()
    return [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]


def read_inputs(output,state):
    descriptor=state.get('single_frame_cache')
    if not descriptor:return {}
    name=descriptor['file']
    if not re.fullmatch(r'single_frame_predictions_[0-9a-f]{16}\.jsonl',name):
        raise ValueError('Invalid single-frame cache name')
    path=safe_path(output,name)
    if sha256(path)!=descriptor['sha256']:raise ValueError('Single-frame prediction cache changed')
    cached={}
    with path.open() as stream:
        for line in stream:
            row=json.loads(line);safe_path(output,row['receipt'])
            if row['receipt'] in cached:raise ValueError('Duplicate single-frame cache entry')
            if any(row['identity'].get(k)!=v for k,v in state['identity'].items()):
                raise ValueError('Mixed detector settings in single-frame cache')
            if row['detected_count']!=len(row['detections']) or digest(row['detections'])!=row['detections_sha256']:
                raise ValueError('Single-frame prediction checksum differs')
            cached[row['receipt']]=row
    if len(cached)!=descriptor['frames']:raise ValueError('Incomplete single-frame cache')
    return cached


def prepare_inputs(output,state):
    from .detection_report import prediction_records
    cached=read_inputs(output,state)
    resuming=state.get('processing_stage') in ('temporal','report') and bool(cached)
    records=[]
    if resuming:
        records=list(cached.values())
    else:
        for saved,entry in tqdm(prediction_records(output,state),total=state['frames'],desc='Prepare temporal',unit='frame'):
            old=cached.get(entry['receipt'])
            if old and old['identity']==saved['identity']:record=dict(old)
            else:
                embedded=saved.get('single_frame_detections')
                if embedded is not None:
                    rows=embedded
                    if digest(rows)!=saved.get('single_frame_detections_sha256'):raise ValueError('Embedded single-frame predictions changed')
                elif saved.get('temporal_filter'):
                    raise ValueError('Single-frame cache missing for filtered predictions; full raw inference is required')
                else:rows=saved['detections']
                if embedded is None and (saved['detected_count']!=len(rows) or digest(rows)!=saved['detections_sha256']):
                    raise ValueError('Invalid raw predictions for temporal filtering')
                record=dict(receipt=entry['receipt'],identity=saved['identity'],detections=rows,
                    detected_count=len(rows),detections_sha256=digest(rows))
            source=Path(record['identity']['source_rgb']);current_stat=stat_identity(source)
            if record.get('source_stat')!=current_stat:
                if sha256(source)!=record['identity']['source_rgb_sha256']:
                    raise ValueError('RGB changed; rerun detection before temporal processing: '+str(source))
            record['source_stat']=current_stat;records.append(record)
    if len(records)!=state['frames']:raise ValueError('Incomplete temporal input coverage')
    for record in records:
        source=Path(record['identity']['source_rgb'])
        if stat_identity(source)!=record['source_stat'] and sha256(source)!=record['identity']['source_rgb_sha256']:
            raise ValueError('RGB changed during temporal processing: '+str(source))
    temporary=safe_path(output,'single_frame_predictions.tmp')
    try:
        with temporary.open('w') as stream:
            for record in records:stream.write(json.dumps(record,sort_keys=True)+'\n')
        checksum=sha256(temporary);name=f'single_frame_predictions_{checksum[:16]}.jsonl'
        target=safe_path(output,name)
        if target.exists() and sha256(target)!=checksum:raise ValueError('Conflicting single-frame cache')
        if not target.exists():temporary.replace(target)
        previous=state.get('single_frame_cache')
        state['single_frame_cache']=dict(file=name,sha256=checksum,frames=len(records))
        state.update(status='postprocessing',processing_stage='temporal',detection_outputs_complete=True)
        _write(output/'summary.json',state)
        if previous and previous['file']!=name:safe_path(output,previous['file']).unlink(missing_ok=True)
    finally:temporary.unlink(missing_ok=True)
    return records


def group_sequences(records):
    groups={};singles=[]
    for record in records:
        source=Path(record['identity']['source_rgb']);match=re.fullmatch(r'frame_(\d+)',source.stem)
        if match:groups.setdefault(str(source.parent),[]).append((int(match[1]),record))
        else:singles.append([record])
    result=singles
    for rows in groups.values():
        rows.sort(key=lambda item:item[0]);part=[];last=None
        for number,record in rows:
            if last is not None and number!=last+1:
                result.append(part);part=[]
            part.append(record);last=number
        if part:result.append(part)
    return result


def sequence_key(records,config):
    return digest(dict(configuration=config,inputs=[dict(receipt=r['receipt'],identity=r['identity'],
        detections_sha256=r['detections_sha256']) for r in records]))


def process_sequence(output,records,config):
    key=sequence_key(records,config);existing=[];all_cached=True
    for record in records:
        receipt=safe_path(output,record['receipt']);picture=receipt.with_suffix('.png')
        saved=json.loads(receipt.read_text()) if receipt.exists() else None
        valid=(saved is not None and saved['identity']==record['identity'] and
            saved.get('detected_count')==len(saved['detections']) and digest(saved['detections'])==saved.get('detections_sha256')
            and picture.is_file() and sha256(picture)==saved.get('image_sha256'))
        existing.append((saved,valid))
        all_cached&=bool(valid and saved.get('temporal_filter',{}).get('input_key')==key)
    raw_count=sum(len(r['detections']) for r in records)
    if all_cached:
        return dict(frames=len(records),input_detections=raw_count,
            kept_detections=sum(len(s['detections']) for s,_ in existing),rewritten_frames=0,reused_frames=len(records))
    grays=[];scale=None
    for record in records:
        source=Path(record['identity']['source_rgb']);raw=source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=record['identity']['source_rgb_sha256']:
            raise ValueError('RGB changed before temporal association: '+str(source))
        image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        if image is None:raise ValueError('Cannot decode temporal RGB: '+str(source))
        factor=min(1.,config['motion_width']/image.shape[1])
        if scale is not None and factor!=scale:raise ValueError('Temporal sequence image resolution changed')
        scale=factor
        grays.append(cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA) if factor!=1 else image)
    motions=[];reliable=[]
    for first,second in zip(grays,grays[1:]):
        matrix,valid=estimate_motion(first,second,scale,config) if config['enabled'] else (np.eye(3),True)
        motions.append(matrix);reliable.append(valid)
    masks,support,reasons=support_masks([r['detections'] for r in records],motions,reliable,config)
    result=dict(frames=len(records),input_detections=raw_count,kept_detections=0,rewritten_frames=0,reused_frames=0)
    for t,(record,(saved,valid),mask) in enumerate(zip(records,existing,masks)):
        receipt=safe_path(output,record['receipt']);picture=receipt.with_suffix('.png')
        rows=[row for row,keep in zip(record['detections'],mask) if keep];checksum=digest(rows)
        metadata=dict(input_key=key,configuration=config,input_detections_sha256=record['detections_sha256'],
            input_count=len(mask),kept_count=len(rows),policy=reasons[t],
            neighbor_frame_indices=[[int(Path(records[k]['identity']['source_rgb']).stem.split('_')[-1])
                for k in sorted(frames)] for frames in support[t]],
            removed_indices=[i for i,keep in enumerate(mask) if not keep])
        result['kept_detections']+=len(rows)
        if valid and saved['detections_sha256']==checksum:
            updated=dict(saved,temporal_filter=metadata);result['reused_frames']+=1
        else:
            source=Path(record['identity']['source_rgb']);raw=source.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=record['identity']['source_rgb_sha256']:raise ValueError('RGB changed while rendering temporal output')
            with Image.open(io.BytesIO(raw)) as original:rgb=np.asarray(original.convert('RGB'))
            temporary=picture.with_name(picture.name+'.temporal.tmp')
            safe_path(output,str(temporary.relative_to(output)))
            try:
                with draw(rgb,rows) as image:image.save(temporary,format='PNG',compress_level=1)
                temporary.replace(picture)
            finally:temporary.unlink(missing_ok=True)
            updated=dict(identity=record['identity'],detected_count=len(rows),detections=rows,
                detections_sha256=checksum,image_sha256=sha256(picture),
                execution=dict((saved or {}).get('execution',{}),temporal_renderer='rgb_motion_temporal_support_v1'),
                temporal_filter=metadata)
            result['rewritten_frames']+=1
        _write(receipt,updated)
    return result


def apply_temporal(output,state,*,enabled=True,workers=8):
    output=Path(output).resolve();started=time.monotonic();config=configuration(enabled)
    records=prepare_inputs(output,state);groups=group_sequences(records)
    cv2.setNumThreads(1)
    totals=dict(frames=0,input_detections=0,kept_detections=0,rewritten_frames=0,reused_frames=0)
    with ThreadPoolExecutor(max_workers=workers) as executor,tqdm(total=len(records),desc='Temporal filter',unit='frame') as progress:
        iterator=iter(groups);pending=set()
        try:
            for _ in range(workers*2):
                group=next(iterator,None)
                if group is not None:pending.add(executor.submit(process_sequence,output,group,config))
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    result=future.result();pending.remove(future)
                    for key in totals:totals[key]+=result[key]
                    progress.update(result['frames'])
                    group=next(iterator,None)
                    if group is not None:pending.add(executor.submit(process_sequence,output,group,config))
        except BaseException:
            for future in pending:future.cancel()
            raise
    temporary=safe_path(output,'detections.jsonl.tmp')
    try:
        with temporary.open('w') as stream:
            for record in records:
                saved=json.loads(safe_path(output,record['receipt']).read_text())
                stream.write(json.dumps(saved,ensure_ascii=False)+'\n')
        temporary.replace(output/'detections.jsonl')
    finally:temporary.unlink(missing_ok=True)
    state.pop('frame_index_sha256',None)
    state.update(status='complete',processing_stage='report',temporal_filter=dict(configuration=config,**totals,
        removed_detections=totals['input_detections']-totals['kept_detections'],
        sequences=len(groups),workers=workers,elapsed_seconds=time.monotonic()-started))
    _write(output/'summary.json',dict(state,status='postprocessing'))
    return state['temporal_filter']
