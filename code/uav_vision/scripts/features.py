"""Frozen detector extraction and versioned episode caches; GT never enters the detector."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from uav_vision.scripts.dinov3_detector import sha256
from uav_vision.scripts.dinov3_inference import exclusion_metadata
from ..layout import source_sha256
from .progress import ExtractionProgress,compatible_source_sha
from .partitions import read_splits
from .geometry import camera_geometry, match_boxes, projected_depth, GEOMETRY_DIM


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        torch.save(value,temporary);temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


# Shared implementation; preserve the public name used by extraction callers.
from uav_vision.scripts.shared_observations import FrozenROIExtractor as FrozenExtractor, ObservationStore


class CachedExtractor:
    def __init__(self,config,device):
        self.store=ObservationStore(config['detector_weights'],device,config['confidence'],baseline=config['output'])

    def from_source(self,source,rgb):
        observation=self.store.get(source,rgb)
        return observation['boxes'],observation['scores'],observation['roi']


def inventory(config):
    root=Path(config['data_root']).resolve()
    protocol=json.loads((root/'protocol.json').read_text())
    dataset=json.loads((root/'dataset.json').read_text())
    if dataset['protocol_sha256'] != sha256(root/'protocol.json'):raise ValueError('Dataset protocol changed')
    splits=json.loads((root/'splits.json').read_text())
    if splits != protocol['splits']:raise ValueError('Split/protocol mismatch')
    splits=read_splits(root,protocol,config)
    names=[n for part in splits.values() for n in part]
    if len(names)!=len(set(names)) or set(names)!=set(protocol['episodes']):
        raise ValueError('Splits overlap or do not cover the published episodes')
    for name in names:
        if Path(name).name != name or not name.startswith('episode_'):raise ValueError('Unsafe episode name')
    limit=config.get('max_episodes_per_split')
    if limit:splits={role:names[:limit] for role,names in splits.items()}
    binding=dict(schema='visual_ray_depth_features_v1',
        detector_sha256=sha256(config['detector_weights']),confidence=config['confidence'],
        match_iou=config['match_iou'],protocol_sha256=dataset['protocol_sha256'],splits=splits,
        implementation={name:compatible_source_sha(Path(__file__).with_name(name)) for name in ('features.py','geometry.py')},
        detector_implementation=source_sha256(Path(__file__).parents[2]/'uav_vision/scripts/dinov3_detector.py'),
        exclusion=exclusion_metadata(),ray='unit bbox-center ray, camera optical center, world NED',
        depth_target='dot(gt_position - camera_optical_center, unit_world_ray)',roi='final regressed boxes / frozen box_head / 1024')
    return root,protocol,splits,binding


def validate_episode(root,name,protocol):
    folder=root/name;published=protocol['episodes'][name]
    for filename in ('metadata.json','frames.jsonl'):
        checksum=published['files'][filename]
        if sha256(folder/filename)!=checksum:raise ValueError(f'Changed label source: {name}/{filename}')
    for row in published['rgb']:
        relative=Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe RGB path')
        info=(folder/relative).stat()
        if [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]!=[row[k] for k in ('device','inode','size','mtime_ns')]:
            raise ValueError(f'Published RGB changed: {name}/{relative}')
    metadata=json.loads((folder/'metadata.json').read_text())
    frames=[json.loads(line) for line in (folder/'frames.jsonl').read_text().splitlines() if line.strip()]
    if metadata.get('status')!='complete' or len(frames)!=published['frames'] or len(frames)!=metadata['frame_count']:
        raise ValueError(f'Incomplete episode: {name}')
    return metadata,frames


def extract_episode(root,name,metadata,frames,extractor,config,progress=None):
    arrays={k:[] for k in ('roi','geometry','origins','directions','rho','positions','matched')}
    records=[];total_gt=0;matched_count=0
    for frame in frames:
        source=root/name/frame['rgb_path']
        if not source.resolve().is_relative_to((root/name).resolve()):raise ValueError('RGB path escapes episode')
        with Image.open(source) as image:
            if list(image.size)!=metadata['resolution']:raise ValueError('Image/intrinsics resolution mismatch')
            rgb=np.asarray(image.convert('RGB'))
            boxes,scores,roi=(extractor.from_source(source,rgb) if hasattr(extractor,'from_source') else extractor(rgb))
        geometry,origins,directions=camera_geometry(boxes,frame,metadata)
        group=frame['group'];gt=np.asarray(group['positions_ned'],dtype=float).reshape(-1,3)
        if len(gt)!=len(group['bboxes_xywh']) or len(gt)!=len(group['ids']):raise ValueError('GT identity/box mismatch')
        pairs=match_boxes(boxes,group['bboxes_xywh'],config['match_iou'])
        matched=np.zeros(len(boxes),bool);positions=np.zeros((len(boxes),3));rho=np.zeros(len(boxes))
        target_ids=[None]*len(boxes)
        for i,j in pairs:
            matched[i]=True;positions[i]=gt[j];target_ids[i]=group['ids'][j]
            rho[i]=projected_depth(gt[j],origins[i],directions[i])
            if not np.isfinite(rho[i]) or rho[i]<=0:raise ValueError('Nonpositive/nonfinite GT ray depth')
        total_gt+=len(gt);matched_count+=len(pairs)
        for i in range(len(boxes)):
            records.append(dict(episode=name,frame_index=frame['frame_idx'],detection_id=i,
                bbox_xyxy=boxes[i].tolist(),score=float(scores[i]),target_id=target_ids[i]))
        for key,value in dict(roi=roi,geometry=geometry,origins=origins,directions=directions,
                rho=rho,positions=positions,matched=matched).items():arrays[key].append(value)
        if progress is not None:progress.advance(frames=1)
    dims=dict(roi=(1024,),geometry=(GEOMETRY_DIM,),origins=(3,),directions=(3,),rho=(),positions=(3,),matched=())
    result={key:torch.from_numpy(np.concatenate(values) if values else np.empty((0,*dims[key]))) for key,values in arrays.items()}
    result={key:value.bool() if key=='matched' else value.float() for key,value in result.items()}
    result.update(records=records,counts=dict(frames=len(frames),gt=total_gt,detected=len(records),matched=matched_count,
        false_positives=len(records)-matched_count,missed=total_gt-matched_count))
    return result


def prepare_cache(config,rank,world,device):
    root,protocol,splits,binding=inventory(config)
    fingerprint=digest(binding)
    cache=Path(config['output'])/'features'/fingerprint[:16]
    cache.mkdir(parents=True,exist_ok=True)
    if rank==0:atomic_json(cache/'manifest.json',dict(binding=binding,fingerprint=fingerprint))
    jobs=[(role,name) for role,names in splits.items() for name in names]
    extractor=None
    total_frames=sum(protocol['episodes'][name]['frames'] for _,name in jobs)
    with ExtractionProgress(config['output'],rank,world,total_frames,len(jobs)) as progress:
        for role,name in jobs[rank::world]:
            metadata,frames=validate_episode(root,name,protocol)
            path=cache/f'{name}.pt';receipt=path.with_suffix('.json')
            if path.exists() and receipt.exists():
                old=json.loads(receipt.read_text())
                if old.get('fingerprint')==fingerprint and old.get('sha256')==sha256(path):
                    progress.advance(frames=len(frames),episodes=1,reused_frames=len(frames))
                    continue
            if extractor is None:extractor=CachedExtractor(config,device)
            result=extract_episode(root,name,metadata,frames,extractor,config,progress=progress)
            atomic_torch(path,result)
            atomic_json(receipt,dict(fingerprint=fingerprint,sha256=sha256(path),split=role,counts=result['counts']))
            progress.advance(episodes=1)
    del extractor
    if device.type=='cuda':torch.cuda.empty_cache()
    return cache,splits,fingerprint


def load_split(cache,names):
    chunks=[torch.load(cache/f'{name}.pt',map_location='cpu',weights_only=False) for name in names]
    if not chunks:raise ValueError('Empty episode split')
    data={key:torch.cat([chunk[key] for chunk in chunks]) for key in ('roi','geometry','origins','directions','rho','positions','matched')}
    data['records']=[row for chunk in chunks for row in chunk['records']]
    data['counts']={key:sum(chunk['counts'][key] for chunk in chunks) for key in chunks[0]['counts']}
    return data
