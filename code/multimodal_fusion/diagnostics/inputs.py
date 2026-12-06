"""D1 is immutable. Detection-to-GT matching is confined to this D2 reader."""
import json
from pathlib import Path
import numpy as np
from .vision_geometry import match_boxes
from ..scripts.common import digest,sha_file
from ..scripts.v2g import checked_index,verify_artifact


def read_query(path):
    path=Path(path);record=json.loads(path.with_suffix('.json').read_text());checksum=record.pop('content_sha256')
    if record.get('schema')!='visual_ray_radar_queries_v1' or digest(record)!=checksum or sha_file(path)!=record['npz_sha256']:
        raise ValueError('Changed D1 query: '+str(path))
    with np.load(path,allow_pickle=False) as f:arrays={key:f[key] for key in f.files}
    n=len(arrays['track_ids']);k=len(arrays['depth_offsets_sigma'])
    if len(record['members'])!=n or arrays['features'].shape!=(n,k,24):raise ValueError('Invalid D1 member/feature shape')
    for i,row in enumerate(record['members']):
        if row['track_id']!=int(arrays['track_ids'][i]) or row['detection_uid']!=str(arrays['detection_uids'][i]) or len(row['candidates'])!=k:
            raise ValueError('D1 array/metadata identity mismatch')
    return record,arrays


def episode_inputs(data_root,visual_root,name,protocol):
    root=Path(data_root)/name;declared=protocol['episodes'][name]['files'];sources={}
    for relative in ('frames.jsonl','metadata.json'):
        path=root/relative;actual=sha_file(path)
        if actual!=declared[relative]:raise ValueError('Published GT changed: '+str(path))
        sources['data/'+relative]=actual
    raw=list(map(json.loads,(root/'frames.jsonl').read_text().splitlines()))
    truth={r['frame_idx']:r for r in raw}
    if len(truth)!=len(raw):raise ValueError('Duplicate GT frame')
    metadata=json.loads((root/'metadata.json').read_text())
    echoes={r['frame_idx']:r for r in map(json.loads,(root/'echoes/frames.jsonl').read_text().splitlines())}
    # Certification is a source-consistency check, never an operational position input.
    from ..observer.query import validate_optical_center_reference
    echo_metadata=json.loads((root/'echoes/metadata.json').read_text())
    reference_contract=validate_optical_center_reference(echo_metadata,truth,echoes)
    sources['echoes/frames.jsonl']=sha_file(root/'echoes/frames.jsonl')
    sources['echoes/metadata.json']=sha_file(root/'echoes/metadata.json')
    detection=Path(visual_root)/'detection/prediction_results/current';index=checked_index(detection)
    for relative in (f'predictions/{name}/.episode_complete.json',f'predictions/{name}/frames.jsonl','manifest.json'):
        verify_artifact(detection,relative,index)
    path=detection/'predictions'/name/'frames.jsonl'
    rows={r['frame_idx']:r for r in map(json.loads,path.read_text().splitlines())}
    manifest=json.loads((detection/'manifest.json').read_text())
    sources['detections']=sha_file(path);sources['detection_manifest']=sha_file(detection/'manifest.json')
    return dict(truth=truth,echoes=echoes,metadata=metadata,detections=rows,reference_contract=reference_contract,
        detection_phase_sha=manifest.get('binding',manifest)['phase_complete_sha256'],sources=sources)


def label_frame(record,arrays,inputs,radar_summary,config):
    name=record['episode_id'];fid=record['frame_idx'];truth=inputs['truth'][fid];echo=inputs['echoes'][fid]
    if inputs['detection_phase_sha']!=record['binding']['visual_profile']['frozen_predictions_sha256']:
        raise ValueError('D1 and detection labels come from different visual versions')
    for key,source in (('frames_sha256','echoes/frames.jsonl'),('metadata_sha256','echoes/metadata.json')):
        if radar_summary['sources'][name][key]!=inputs['sources'][source]:raise ValueError('D1 radar metadata provenance changed')
    if echo['iq_sha256']!=record['radar_processing']['source_iq_sha256']:raise ValueError('D1 and echo labels refer to different IQ')
    time=float(record['physical_time_s'])
    if not np.isclose(time,fid*inputs['metadata']['frame_interval_s'],atol=1e-8,rtol=0) or not np.isclose(time,echo['physical_time_s'],atol=1e-8,rtol=0):
        raise ValueError('D2 physical time mismatch')
    group=truth['group'];det=inputs['detections'][fid]
    by_uid={r['detection_uid']:r for r in det['detections']}
    uids=arrays['detection_uids'].tolist()
    if len(by_uid)!=len(det['detections']) or set(uids)!=set(by_uid):raise ValueError('D1/detection UID mismatch')
    pairs=match_boxes([by_uid[uid]['bbox_xyxy'] for uid in uids],group['bboxes_xywh'],config['match_iou'])
    coord=record['coordinate_transform'];origin=np.asarray(coord['origin_ned']);basis=np.asarray(coord['basis_columns_in_ned'])
    positions=(np.asarray(group['positions_ned'],float).reshape(-1,3)-origin)@basis
    n=len(uids);gt=np.full((n,3),np.nan);gt_ids=[None]*n
    for i,j in pairs:gt[i]=positions[j];gt_ids[i]=group['ids'][j]
    # Observer stays outside the GT group and outside the detection assignment.
    observer=echo.get('observer_reference')
    if observer is not None and observer.get('included_in_group'):raise ValueError('Observer must not be a group member')
    if observer is not None and observer.get('object_id') in group['ids']:raise ValueError('Observer ID appears in group GT')
    return gt,gt_ids,dict(gt_count=len(group['ids']),matched=len(pairs),unmatched_detections=n-len(pairs),missed_gt=len(group['ids'])-len(pairs)),observer
