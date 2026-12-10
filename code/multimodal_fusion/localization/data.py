"""Version-bound frozen sensor features; labels are a separate offline payload."""
from collections import OrderedDict
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from ..scripts.common import digest,sha_file
from ..scripts.v2g import checked_index,verify_artifact,profile
from ..shared_evidence.run import read_artifact
from ..diagnostics.vision_geometry import match_boxes,SOURCE

_spec=importlib.util.spec_from_file_location('_fusion_camera_geometry',SOURCE)
_geometry=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_geometry)


def _read(path):return json.loads(Path(path).read_text())


def group_features(member):
    """20 physical features; invalid values remain NaN until model masking."""
    lomo=member.get('lomo_state') or {};valid=bool(lomo.get('valid'))
    center=np.asarray(lomo.get('center') if valid else [np.nan]*3,float)
    covariance=np.asarray(lomo.get('spatial_covariance') if valid else np.full((3,3),np.nan),float)
    if center.shape!=(3,) or covariance.shape!=(3,3):raise ValueError('Invalid LOMO dimensions')
    velocity=lomo.get('velocity') if lomo.get('velocity_valid') else None
    own=member.get('velocity') if member.get('velocity_valid') else None
    return np.r_[center-np.asarray(member['ray_origin']),covariance[np.triu_indices(3)],
        velocity if velocity is not None else [np.nan]*3,lomo.get('peer_count',0),valid,bool(lomo.get('velocity_valid')),
        own if own is not None else [np.nan]*3,bool(member.get('velocity_valid')),member.get('association_confidence',0)].astype('f4')


def frame_tensors(record,query,evidence,detections,roi_features,capture,metadata,match_iou=.5):
    """Inference input creation reads only capture.camera; GT is joined afterwards."""
    members=record['members'];n=len(members)
    uids=query['detection_uids'].tolist();by_uid={d['detection_uid']:d for d in detections}
    if len(by_uid)!=len(detections) or set(uids)!=set(by_uid):raise ValueError('D1/detection UID mismatch')
    ordered=[by_uid[uid] for uid in uids];boxes=np.asarray([d['bbox_xyxy'] for d in ordered],float).reshape(n,4)
    geometry,origins,directions=_geometry.camera_geometry(boxes,{'camera':capture['camera']},metadata)
    coord=record['coordinate_transform'];basis=np.asarray(coord['basis_columns_in_ned']);origin=np.asarray(coord['origin_ned'])
    if not np.allclose((origins-origin)@basis,query['ray_origin'],atol=1e-5,rtol=0) or not np.allclose(directions@basis,query['ray_direction'],atol=1e-5,rtol=0):
        raise ValueError('Camera/detection geometry differs from frozen D1 rays')
    if evidence['candidate_detection_uids'].tolist()!=uids or not np.array_equal(evidence['candidate_track_ids'],query['track_ids']):
        raise ValueError('D1/Phase E member identity mismatch')
    roi=np.asarray([roi_features[uid] for uid in uids],np.float32).reshape(n,1024)
    inputs=dict(roi=roi,geometry=geometry,mu=query['depth_mean_m'],sigma=query['depth_std_m'],
        ray_origin=query['ray_origin'],ray_direction=query['ray_direction'],
        member_valid=np.array([m['localization_valid'] for m in members],bool),
        detection_confidence=np.asarray([d['detection_confidence'] for d in ordered],np.float32),
        group_features=np.asarray([group_features(m) for m in members],np.float32).reshape(n,20),
        relation_context=query['relation_context'],candidate_depth=query['candidate_depth_m'],
        candidate_features=query['features'].copy(),candidate_valid=query['candidate_valid'],
        evidence_tokens=evidence['evidence_tokens'],evidence_valid=evidence['evidence_token_valid'],
        edge_features=evidence['candidate_evidence_edges'].copy(),edge_valid=evidence['candidate_evidence_edge_valid'],
        auxiliary_tokens=evidence['auxiliary_node_tokens'],auxiliary_valid=evidence['auxiliary_node_valid'],
        observer_overlap=evidence['observer_evidence_overlap'],member_evidence_access=evidence['member_evidence_access'],
        doppler_verified=np.asarray(bool(record['semantics']['velocity_axis_verified'])))
    # Unverified hypothesized offsets are not speed observations; measured FFT
    # profiles/spread remain usable descriptors. Invalid slots stay explicit NaN.
    inputs['candidate_features']=np.where(query['feature_valid'],inputs['candidate_features'],np.nan)
    if not inputs['doppler_verified']:
        inputs['candidate_features'][...,[9,17,20,21]]=np.nan
        inputs['edge_features'][...,1]=np.nan
    inputs={k:torch.as_tensor(np.asarray(v),dtype=torch.bool if np.asarray(v).dtype.kind=='b' else torch.float32) for k,v in inputs.items()}
    # Only the supervision payload below reads group GT. It is never merged
    # into inputs, so the network can run without this offline payload.
    group=capture['group'];positions=(np.asarray(group['positions_ned'],float).reshape(-1,3)-origin)@basis
    pairs=match_boxes(boxes,group['bboxes_xywh'],match_iou)
    gt=np.full((n,3),np.nan);target=np.full(n,np.nan);matched=np.zeros(n,bool);gt_ids=[None]*n
    for i,j in pairs:
        gt[i]=positions[j];target[i]=(gt[i]-query['ray_origin'][i])@query['ray_direction'][i]
        matched[i]=bool(np.isfinite(target[i]) and target[i]>0 and inputs['member_valid'][i]);gt_ids[i]=group['ids'][j]
    labels=dict(gt_position=torch.as_tensor(gt,dtype=torch.float32),target_depth=torch.as_tensor(target,dtype=torch.float32),matched=torch.as_tensor(matched))
    count=len(group['ids']);visible=int(group.get('visible_count',sum(float(v)>0 for v in group.get('target_visible_pixels',[]))))
    meta=dict(episode_id=record['episode_id'],frame_idx=record['frame_idx'],physical_time_s=record['physical_time_s'],
        coordinate_frame='base_local',track_ids=query['track_ids'].tolist(),track_uids=[m['track_uid'] for m in members],
        detection_uids=uids,gt_ids=gt_ids,gt_count=count,group_size=count,visible_fraction=visible/max(count,1),
        detection_count=n,window=record['radar_processing']['window'])
    return dict(inputs=inputs,labels=labels,metadata=meta)


class FusionDataset(Dataset):
    """Lazy frame dataset, one chosen window; CPU memory bounded by frame cache.

    Current operational TRAIN predictions are in-sample frozen depth outputs,
    not OOF. The detector was also trained on TRAIN; this is recorded explicitly.
    """
    def __init__(self,query_root,shared_root,visual_root,data_root,splits_path,split='train',window='rectangular',episodes=None,cache_size=32):
        self.query_root=Path(query_root);self.shared_root=Path(shared_root);self.visual_root=Path(visual_root);self.data_root=Path(data_root)
        self.window=window;self.split=split;self.cache_size=max(0,int(cache_size));self._frames=OrderedDict();self._episodes=OrderedDict()
        if split not in ('train','validation') or window not in ('rectangular',):raise ValueError('Choose train/validation and one radar window')
        splits=_read(splits_path)
        if set(splits['splits'])!={'train','validation'}:raise ValueError('Exactly TRAIN and validation are required; no TEST dataset is added')
        if set(splits['splits']['train'])&set(splits['splits']['validation']):raise ValueError('Episode splits overlap')
        self.protocol=_read(self.data_root/'protocol.json')
        if splits['capture_protocol_sha256']!=sha_file(self.data_root/'protocol.json'):raise ValueError('Split protocol mismatch')
        names=splits['splits'][split] if episodes is None else list(episodes)
        if not names or len(set(names))!=len(names) or not set(names)<=set(splits['splits'][split]):raise ValueError('Invalid selected episode split')
        query_summary=_read(self.query_root/'summary.json');shared_summary=_read(self.shared_root/'summary.json')
        if query_summary.get('status')!='complete' or shared_summary.get('status')!='complete':raise ValueError('Complete D1 and Phase E before joint localization')
        if shared_summary['binding']['query_summary_sha256']!=sha_file(self.query_root/'summary.json'):
            raise ValueError('Phase E and D1 source versions differ')
        if shared_summary['binding']['split_manifest_sha256']!=sha_file(splits_path):raise ValueError('Phase E uses another split')
        if query_summary['visual_profile']!=profile(self.visual_root):raise ValueError('D1 frozen visual source is stale')
        loc=_read(self.visual_root/'localization/prediction_results/current/manifest.json')
        frozen=_read(Path(loc.get('binding',loc)['phase_output'])/'manifest.json');self.detector_sha=frozen['detector_sha']
        detection=self.visual_root/'detection/prediction_results/current';index=checked_index(detection)
        verify_artifact(detection,'manifest.json',index);det_manifest=_read(detection/'manifest.json')
        if det_manifest.get('binding',det_manifest)['phase_complete_sha256']!=query_summary['visual_profile']['frozen_predictions_sha256']:
            raise ValueError('Detector and frozen localization version mismatch')
        available=set(query_summary['artifacts']);self.samples=[];sources={};self.expected={}
        for name in names:
            episode_root=self.data_root/name
            for filename in ('frames.jsonl','metadata.json'):
                path=episode_root/filename;actual=sha_file(path)
                if actual!=self.protocol['episodes'][name]['files'][filename]:raise ValueError('Published capture source changed: '+str(path))
                sources[str(path)]=actual
            det_relative=f'predictions/{name}/frames.jsonl';verify_artifact(detection,det_relative,index)
            det_path=detection/det_relative;sources[str(det_path)]=sha_file(det_path)
            rows=list(map(json.loads,det_path.read_text().splitlines()))
            complete_path=self.shared_root/window/name/'complete.json';complete=_read(complete_path)
            if complete.get('status')!='complete':raise ValueError('Incomplete shared episode '+name)
            sources[str(complete_path)]=sha_file(complete_path)
            for row in rows:
                fid=row['frame_idx'];rel=f'{window}/{name}/frame_{fid:05d}.npz'
                if rel not in available:raise ValueError('Missing D1 frame '+rel)
                q=self.query_root/rel;e=self.shared_root/rel
                for p in (q,q.with_suffix('.json'),e,e.with_suffix('.json')):
                    actual=sha_file(p);sources[str(p)]=actual
                    if p.parent==e.parent and complete['artifacts_sha256'].get(p.name)!=actual:raise ValueError('Phase E artifact SHA changed: '+str(p))
                d1=_read(q.with_suffix('.json'));shared=_read(e.with_suffix('.json'))
                if shared['binding']['query']['sha256']!=sources[str(q)] or shared['binding']['query_receipt']['sha256']!=sources[str(q.with_suffix('.json'))]:
                    raise ValueError('Phase E frame is bound to another D1 frame')
                if d1['binding']['visual_profile']!=query_summary['visual_profile'] or d1['binding']['config_sha256']!=digest(query_summary['config']):
                    raise ValueError('Mixed D1 versions in dataset')
                for detection_row in row['detections']:
                    ref=Path(detection_row['roi_feature_ref']['file']).resolve()
                    if not ref.is_relative_to((self.visual_root/'detection/frame_features_cache').resolve()):raise ValueError('ROI reference outside shared detector cache')
                    receipt=ref.with_suffix('.json')
                    if str(receipt) not in sources:
                        sources[str(receipt)]=sha_file(receipt);roi_receipt=_read(receipt)
                        actual=sha_file(ref)
                        if actual!=roi_receipt['sha256']:raise ValueError('ROI cache SHA mismatch')
                        sources[str(ref)]=actual
                self.samples.append((name,fid,q,e))
        self.expected=sources
        self.binding=dict(schema='joint_localization_dataset_v1',split=split,window=window,episodes=names,
            source_sha256=digest(sources),sources=sources,query_summary_sha256=sha_file(self.query_root/'summary.json'),
            shared_summary_sha256=sha_file(self.shared_root/'summary.json'),split_manifest_sha256=sha_file(splits_path),
            protocol_sha256=sha_file(self.data_root/'protocol.json'),implementation_sha256=sha_file(__file__),
            geometry_implementation_sha256=sha_file(SOURCE),reader_implementation_sha256=sha_file(Path(__file__).parents[1]/'shared_evidence/run.py'),
            frozen_visual_profile=query_summary['visual_profile'],normalization='raw physical units; model predeclared transforms only',
            TRAIN_predictions='frozen in-sample operational predictions; not depth-head OOF',detector_OOF=False,GT_in_model_inputs=False)

    def __len__(self):return len(self.samples)

    def _checked(self,path):
        if sha_file(path)!=self.expected[str(path)]:raise ValueError('Training source changed: '+str(path))

    def _episode(self,name):
        if name in self._episodes:
            self._episodes.move_to_end(name);return self._episodes[name]
        root=self.data_root/name;det=self.visual_root/'detection/prediction_results/current/predictions'/name/'frames.jsonl'
        for p in (root/'frames.jsonl',root/'metadata.json',det):self._checked(p)
        result=(_read(root/'metadata.json'),{r['frame_idx']:r for r in map(json.loads,(root/'frames.jsonl').read_text().splitlines())},
            {r['frame_idx']:r for r in map(json.loads,det.read_text().splitlines())})
        self._episodes[name]=result
        while len(self._episodes)>2:self._episodes.popitem(last=False)
        return result

    def __getitem__(self,index):
        if index in self._frames:
            self._frames.move_to_end(index);return self._frames[index]
        name,fid,q,e=self.samples[index]
        for path in (q,q.with_suffix('.json'),e,e.with_suffix('.json')):self._checked(path)
        record,arrays=read_artifact(q,'visual_ray_radar_queries_v1');_,evidence=read_artifact(e,'multi_member_shared_radar_evidence_v1')
        metadata,capture,detection=self._episode(name);rows=detection[fid]['detections'];roi={};opened={}
        for row in rows:
            ref=row['roi_feature_ref'];p=Path(ref['file']).resolve()
            if p not in opened:
                self._checked(p);self._checked(p.with_suffix('.json'));receipt=_read(p.with_suffix('.json'))
                with np.load(p,allow_pickle=False) as values:opened[p]={k:values[k] for k in values.files}
                if receipt['identity']['binding']['weights_sha256']!=self.detector_sha:
                    raise ValueError('ROI comes from another detector checkpoint')
            r=int(ref['row']);data=opened[p]
            if ref['key']!='roi' or r<0 or r>=len(data['roi']) or not np.allclose(data['boxes'][r],row['bbox_xyxy'],atol=1e-5,rtol=0):raise ValueError('ROI UID/row/box correspondence mismatch')
            roi[row['detection_uid']]=data['roi'][r]
        result=frame_tensors(record,arrays,evidence,rows,roi,capture[fid],metadata)
        if self.cache_size:
            self._frames[index]=result
            while len(self._frames)>self.cache_size:self._frames.popitem(last=False)
        return result


def collate_frames(samples):
    if not samples:raise ValueError('Cannot collate empty batch')
    b=len(samples);n=max(1,max(len(s['inputs']['mu']) for s in samples));e=max(1,max(len(s['inputs']['evidence_tokens']) for s in samples))
    members={'roi','geometry','mu','sigma','ray_origin','ray_direction','member_valid','detection_confidence','group_features','relation_context','candidate_depth','candidate_features','candidate_valid'}
    evidence={'evidence_tokens','evidence_valid','observer_overlap'};edge={'edge_features','edge_valid'}
    inputs={}
    for key,first in samples[0]['inputs'].items():
        shape=(n,*first.shape[1:]) if key in members else (e,*first.shape[1:]) if key in evidence else (n,first.shape[1],e,*first.shape[3:]) if key in edge else (n,e) if key=='member_evidence_access' else first.shape
        out=torch.full((b,*shape),False if first.dtype==torch.bool else float('nan'),dtype=first.dtype)
        for i,s in enumerate(samples):
            value=s['inputs'][key];slices=(i,)+tuple(slice(0,x) for x in value.shape);out[slices]=value
        inputs[key]=out
    labels={}
    for key,first in samples[0]['labels'].items():
        out=torch.full((b,n,*first.shape[1:]),False if first.dtype==torch.bool else float('nan'),dtype=first.dtype)
        for i,s in enumerate(samples):out[i,:len(s['labels'][key])]=s['labels'][key]
        labels[key]=out
    return dict(inputs=inputs,labels=labels,metadata=[s['metadata'] for s in samples])
