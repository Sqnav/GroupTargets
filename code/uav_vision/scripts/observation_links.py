"""Join 2-D tracks and 3-D tracks through verified single-frame observations.

An additive sidecar keeps completed Phase 1.5 outputs immutable. Missing and
filtered 2-D observations remain explicit nulls, never guessed track identities.
"""
import json
import fcntl
import hashlib
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from uav_vision.scripts.shared_observations import ObservationStore,digest
from uav_vision.scripts.dinov3_detector import sha256
from ..layout import detection_input,source_sha256,result_path,ID_MAPPING_ROOT
from .features import atomic_json


def same_detection(left,right):
    return (np.allclose(left['bbox_xyxy'],right['bbox_xyxy'],rtol=0,atol=1e-5) and
        abs(float(left.get('detection_score',left.get('detection_confidence')))-float(right['detection_score']))<=1e-6)


def link_frame(frame,observation,receipt=None):
    """Exact geometry/score joins only; no GT or nearest-neighbour identity guessing."""
    from uav_vision.scripts.shared_observations import rows_for
    canonical=rows_for(observation);identity=observation['identity'];state='detection_result_unavailable'
    raw=[];kept=[]
    if receipt is not None:
        old=receipt['identity'];binding=identity['binding']
        compatible=(Path(old['source_rgb']).resolve()==Path(identity['source_rgb']) and
            old['source_rgb_sha256']==identity['source_rgb_sha256'] and old['weights_sha256']==binding['weights_sha256'] and
            old['confidence']==binding['confidence'] and old.get('duplicate_filter')==binding['exclusion'])
        if compatible:
            raw=receipt.get('single_frame_detections',[]);kept=receipt['detections']
            if digest(raw)!=receipt.get('single_frame_detections_sha256') or digest(kept)!=receipt['detections_sha256']:
                raise ValueError('Detection receipt checksum mismatch')
            state='single_frame_mismatch'
        else:state='detection_provenance_mismatch'
    links=[]
    for item in frame['observations']:
        matches=[row for row in canonical if same_detection(item,row)]
        if len(matches)!=1:raise ValueError('Localization observation does not uniquely match shared boxes/scores')
        row=matches[0];raw_matches=[r for r in raw if same_detection(row,r)]
        kept_matches=[r for r in kept if same_detection(row,r)]
        status=state;track=None
        if len(raw_matches)==1:
            status='filtered_by_detection_temporal_rules'
            if len(kept_matches)==1:
                track=kept_matches[0].get('track_uid')
                status='linked' if track is not None else 'detection_has_no_track_id'
            elif len(kept_matches)>1:status='ambiguous_2d_detection'
        links.append(dict(episode_id=frame['episode_id'],frame_idx=frame['frame_idx'],
            detection_uid=row['detection_uid'],detection_id=item['detection_id'],
            roi_feature_ref=row['roi_feature_ref'],track_2d_uid=track,
            track_3d_id=item['track_id'],track_3d_uid=f'{frame["episode_id"]}/3d/{item["track_id"]}',
            association_status=status))
    return links


def _export_links(baseline,phase_output,detection_output=None,root=None,links_root=None):
    baseline=result_path(baseline);phase_output=result_path(phase_output)
    if not (phase_output/'complete.json').is_file():raise ValueError('Finish Phase 1.5 before exporting identity links')
    run=json.loads((baseline/'run_config.json').read_text());config=run['config']
    store=ObservationStore(config['detector_weights'],confidence=config['confidence'],baseline=baseline,root=root)
    detection_output=result_path(detection_output) if detection_output else detection_input()
    folder=(Path(links_root) if links_root is not None else ID_MAPPING_ROOT)/phase_output.name
    folder.mkdir(parents=True,exist_ok=True)
    temporary=folder/f'.links.{os.getpid()}.tmp';counts={};sources={}
    paths=sorted(list((phase_output/'dev').glob('*/frames.jsonl'))+list((phase_output/'train_oof').glob('*/frames.jsonl')))
    try:
        with temporary.open('w') as output:
            for path in tqdm(paths,desc='Shared observation identity links',unit='episode',dynamic_ncols=True):
                name=path.parent.name;sources[str(path)]=sha256(path)
                source_frames={f['frame_idx']:f['rgb_path'] for f in
                    (json.loads(line) for line in (Path(config['data_root'])/name/'frames.jsonl').read_text().splitlines() if line.strip())}
                for line in path.read_text().splitlines():
                    frame=json.loads(line);fid=frame['frame_idx']
                    observation=store.get(Path(config['data_root'])/name/source_frames[fid],allow_compute=False)
                    if observation is None:raise ValueError('No validated ROI cache; run visual feature extraction first')
                    receipt_path=detection_output/name/f'frame_{fid:05d}.json';receipt=None;receipt_sha=None
                    if receipt_path.is_file():
                        raw=receipt_path.read_bytes();receipt_sha=hashlib.sha256(raw).hexdigest();receipt=json.loads(raw)
                    for row in link_frame(frame,observation,receipt):
                        row.update(phase_frame_ref=str(path),phase_run=phase_output.name,
                            detection_receipt=str(receipt_path),detection_receipt_sha256=receipt_sha,
                            track_3d_uid=f'{phase_output.name}/{row["track_3d_uid"]}')
                        counts[row['association_status']]=counts.get(row['association_status'],0)+1
                        output.write(json.dumps(row,sort_keys=True)+'\n')
        checksum=sha256(temporary);target=None
        for meta in sorted(folder.glob('mapping_*.json')):
            if json.loads(meta.read_text()).get('sha256')==checksum:
                target=meta.with_suffix('.jsonl');break
        if target is None:
            numbers=[int(p.stem[8:]) for p in folder.glob('mapping_*.jsonl') if p.stem[8:].isdigit()]
            target=folder/f'mapping_{max(numbers,default=0)+1:06d}.jsonl'
        if target.exists():
            if sha256(target)!=checksum:raise ValueError('Identity sidecar changed')
            temporary.unlink()
        else:temporary.replace(target)
        metadata=dict(schema='visual_identity_links_v1',file=str(target),sha256=checksum,counts=counts,
            phase_complete_sha256=sha256(phase_output/'complete.json'),phase_frame_sha256=sources,
            shared_binding=store.binding,implementation_sha256=source_sha256(__file__),GT_used=False)
        atomic_json(target.with_suffix('.json'),metadata)
        atomic_json(folder/'latest.json',dict(file=str(target),sha256=checksum,counts=counts))
        print(f'Identity links: {target}; {counts}',flush=True)
        return metadata
    finally:temporary.unlink(missing_ok=True)


def export_links(baseline,phase_output,detection_output=None,root=None,links_root=None):
    from .result_integrity import phase_read_lock
    with phase_read_lock(phase_output) as source:
        return _export_links_checked(baseline,source,detection_output,root,links_root)


def _export_links_checked(baseline,phase_output,detection_output=None,root=None,links_root=None):
    """Read detection's ROI cache; write association's independently owned ID links.

    ``root`` overrides the observation cache owner; ``links_root`` overrides the
    ID-mapping directory. Neither consumer duplicates the cached ROI arrays.
    """
    from .phase15.pipeline import verify_complete
    phase_output=result_path(phase_output)
    completed=json.loads((phase_output/'complete.json').read_text())
    if not verify_complete(phase_output,completed['run_fingerprint']):raise ValueError('Incomplete Phase 1.5')
    detection_output=result_path(detection_output) if detection_output else detection_input()
    if not detection_output.is_dir():return _export_links(baseline,phase_output,detection_output,root,links_root)
    with (detection_output/'.detection.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Detection is active; identity links will refresh on the next workflow launch.',flush=True)
            return dict(status='pending_detection_completion')
        return _export_links(baseline,phase_output,detection_output,root,links_root)
