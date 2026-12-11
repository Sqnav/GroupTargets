"""Candidate-free frozen visual observations and native continuous radar fields.

D1 candidate queries and Phase E candidate/evidence edges are not read here.
GT appears only in the separate supervision function, never in field generation.
"""
from collections import OrderedDict
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from ..diagnostics.vision_geometry import rotation_wxyz, SOURCE, match_boxes
from ..localization.data import group_features, _geometry
from ..localization.tensor_cache import prepare_tensor_cache
from ..observer.query import navigation_state, validate_optical_center_reference
from ..scripts.common import digest, sha_file
from ..scripts.v2g import profile, read_episode, checked_index, verify_artifact
from .contracts import SCHEMA, OBSERVER_DIM, OBSERVER_FEATURE_NAMES, RELATION_FEATURE_NAMES, PAIR_FIELDS, MEMBER_FIELDS
from .field import read_field


def _read(path):return json.loads(Path(path).read_text())


def _tensor(value):
    array=np.asarray(value)
    return torch.as_tensor(array,dtype=torch.bool if array.dtype.kind=='b' else torch.float32)


def file_identity(path):
    stat=Path(path).stat()
    return dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino,device=stat.st_dev)


def observer_inputs(frames, fid, metadata, record):
    """Only camera navigation and declared physical time enter this function.

    The local basis can be left handed. A 3x3 camera-to-base mapping is retained
    instead of falsely encoding this reflection as a rotation quaternion.
    Covariances are NaN + false, never zero-variance or a bin-width surrogate.
    """
    interval = float(metadata['frame_interval_s'])
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError('Observer requires a positive physical frame interval')
    nav = navigation_state(frames, fid, interval, record['coordinate_transform'])
    stamp = float(record['physical_time_s'])
    delta = float(nav['physical_time_s']) - stamp
    if not np.isfinite(stamp) or abs(delta) > 1e-8:
        raise ValueError('Observer navigation and IQ physical times differ')
    basis = np.asarray(record['coordinate_transform']['basis_columns_in_ned'], float)
    if basis.shape != (3,3) or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError('Observer base transform must be orthonormal')
    camera_to_base = basis.T @ rotation_wxyz(nav['orientation_wxyz'])
    velocity = nav['velocity_base_local'] if nav['velocity_valid'] else np.full(3, np.nan)
    state = np.r_[nav['position_base_local'], velocity, camera_to_base.reshape(-1),
                  np.full(12, np.nan), delta,
                  nav['velocity_interval_s'] if nav['velocity_valid'] else np.nan,
                  stamp, 0.].astype('f4')
    if state.shape != (OBSERVER_DIM,):
        raise ValueError('Observer feature contract changed')
    return dict(observer_state=state, observer_feature_valid=np.isfinite(state),
                observer_valid=np.asarray(True)), dict(
        feature_names=OBSERVER_FEATURE_NAMES,
        coordinate_frame='base_local',
        position_reference=nav['position_reference'],
        navigation_source=nav['navigation_source'],
        physical_time_source='frame_idx * capture_metadata.frame_interval_s; CPI-start navigation',
        orientation='camera-to-base orthonormal mapping; may include base-frame reflection',
        navigation_covariance_available=False, support_certified=False,
        observer_in_group=False, navigation_geometry_is_independent_target_evidence=False)



def observation_inputs(frame, coordinate, detections, roi_features, capture_frames, metadata, graph):
    """Build observations without accessing target GT, echo truth, or candidates."""
    members=frame['members'];n=len(members);uids=[m['detection_uid'] for m in members]
    if len(set(uids))!=n:raise ValueError('Duplicate visual detection UID')
    by_uid={d['detection_uid']:d for d in detections}
    if len(by_uid)!=len(detections) or set(by_uid)!=set(uids):raise ValueError('Frozen detection/localization UID mismatch')
    ordered=[by_uid[uid] for uid in uids]
    boxes=np.asarray([d['bbox_xyxy'] for d in ordered],float).reshape(n,4)
    fid=frame['frame_idx']
    geometry,origins,directions=_geometry.camera_geometry(boxes,{'camera':capture_frames[fid]['camera']},metadata)
    basis=np.asarray(coordinate['basis_columns_in_ned']);origin=np.asarray(coordinate['origin_ned'])
    rays=np.asarray([m['ray_direction'] for m in members],float).reshape(n,3)
    ray_origins=np.asarray([m['ray_origin'] for m in members],float).reshape(n,3)
    if not np.allclose((origins-origin)@basis,ray_origins,atol=1e-5,rtol=0) or not np.allclose(directions@basis,rays,atol=1e-5,rtol=0):
        raise ValueError('Frozen visual rays differ from camera/detection geometry')
    if not np.isclose(frame['physical_time_s'],fid*float(metadata['frame_interval_s']),atol=1e-8,rtol=0):
        raise ValueError('Visual observation physical time differs from captured frame time')
    ids=[m['track_id'] for m in members]
    if graph['track_ids'].tolist()!=ids:raise ValueError('DMRG track order mismatch')
    if frame['relation_feature_names']!=RELATION_FEATURE_NAMES:raise ValueError('DMRG feature definitions changed')
    edges=np.asarray(graph['edge_features'],np.float32).copy();valid=np.asarray(graph['edge_valid'],bool).copy()
    velocity_valid=np.asarray(graph['edge_velocity_valid'],bool)&valid
    appearance_valid=np.asarray(graph['edge_appearance_valid'],bool)&valid
    if edges.shape!=(n,n,14) or any(a.shape!=(n,n) for a in (valid,velocity_valid,appearance_valid)):
        raise ValueError('DMRG dimensions differ from the observed members')
    if np.diagonal(valid).any():raise ValueError('DMRG self edges are not allowed')
    edges[~valid]=np.nan
    edges[...,7:10]=np.where(velocity_valid[...,None],edges[...,7:10],np.nan)
    edges[...,3]=np.where(appearance_valid,edges[...,3],np.nan)
    observer,provenance=observer_inputs(capture_frames,fid,metadata,
        dict(coordinate_transform=coordinate,physical_time_s=frame['physical_time_s']))
    inputs=dict(roi=np.asarray([roi_features[uid] for uid in uids],np.float32).reshape(n,1024),geometry=geometry,
        mu=np.asarray([m['depth_mean_m'] for m in members],np.float32),
        sigma=np.asarray([m['depth_std_m'] for m in members],np.float32),
        ray_origin=ray_origins,ray_direction=rays,
        member_valid=np.asarray([m['localization_valid'] for m in members],bool),
        detection_confidence=np.asarray([d['detection_confidence'] for d in ordered],np.float32),
        member_velocity=np.asarray([m['velocity'] if m['velocity_valid'] else [np.nan]*3 for m in members],np.float32).reshape(n,3),
        member_velocity_valid=np.asarray([m['velocity_valid'] for m in members],bool),
        group_features=np.asarray([group_features(m) for m in members],np.float32).reshape(n,20),
        relation_context=np.asarray([m['relation_context'] for m in members],np.float32).reshape(n,14),
        relation_edges=edges,relation_edge_valid=valid,relation_velocity_valid=velocity_valid,
        relation_appearance_valid=appearance_valid,
        lomo_center_measurement_covariance=np.full((n,3,3),np.nan,np.float32),
        lomo_center_covariance_valid=np.zeros(n,bool),**observer)
    return {k:_tensor(v) for k,v in inputs.items()},boxes,provenance


def supervision(inputs, boxes, capture, coordinate, match_iou=.5, precise_rays=None):
    """The only target-GT boundary: IoU-matched projected ray depth labels."""
    group=capture['group'];basis=np.asarray(coordinate['basis_columns_in_ned']);origin=np.asarray(coordinate['origin_ned'])
    positions=(np.asarray(group['positions_ned'],float).reshape(-1,3)-origin)@basis
    n=len(inputs['mu']);gt=np.full((n,3),np.nan);target=np.full(n,np.nan);matched=np.zeros(n,bool);ids=[None]*n
    ray_origin,ray_direction=(precise_rays if precise_rays is not None else
        (inputs['ray_origin'].numpy().astype(float),inputs['ray_direction'].numpy().astype(float)))
    for i,j in match_boxes(boxes,group['bboxes_xywh'],match_iou):
        gt[i]=positions[j]
        target[i]=(gt[i]-ray_origin[i])@ray_direction[i]
        matched[i]=bool(np.isfinite(target[i]) and target[i]>0 and inputs['member_valid'][i]);ids[i]=group['ids'][j]
    count=len(group['ids']);visible=int(group.get('visible_count',sum(float(v)>0 for v in group.get('target_visible_pixels',[]))))
    labels=dict(gt_position=_tensor(gt),target_depth=_tensor(target),matched=_tensor(matched))
    metadata=dict(gt_ids=ids,gt_count=count,group_size=count,visible_fraction=visible/max(count,1))
    return labels,metadata


def calibration_binding(path,current,visual_profile,splits,protocol_sha):
    if visual_profile['uncertainty'].get('status')=='calibrated':
        if path:raise ValueError('Frozen visual sigma is already calibrated; do not apply a second scale')
        return 1.,dict(status='already calibrated upstream',scale=1.)
    if not path:raise ValueError('Continuous GS-JEM requires a TRAIN-only sigma calibration certificate')
    path=Path(path).resolve();certificate=_read(path);payload=dict(certificate);signature=payload.pop('content_sha256',None)
    if digest(payload)!=signature or payload.get('status')!='calibrated' or payload.get('validation_used_for_fit') is not False:
        raise ValueError('Invalid TRAIN OOF sigma calibration certificate')
    for key in ('checkpoint_sha','detector_sha'):
        if payload.get(key)!=current.get(key):raise ValueError('Sigma certificate belongs to another frozen '+key)
    if payload.get('protocol_sha256')!=protocol_sha or payload.get('split_manifest_digest')!=digest(splits):
        raise ValueError('Sigma certificate dataset/split differs')
    fit=set(payload.get('fit_episode_ids',[]))
    if not fit or not fit<=set(splits['splits']['train']) or fit&set(splits['splits']['validation']):
        raise ValueError('Sigma calibration may only use TRAIN episodes')
    scale=float(payload['scale'])
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid sigma scale')
    for source,expected in payload.get('sources',{}).items():
        if sha_file(source)!=expected:raise ValueError('Calibration source changed: '+source)
    return scale,dict(file=str(path),sha256=sha_file(path),scale=scale,certificate_content_sha256=signature,
                      source='TRAIN depth-head OOF; detector is not OOF')


class GSJEMDataset(Dataset):
    """Read native radar + frozen visual products; never read D1 or Phase E.

    TRAIN predictions are operational in-sample frozen outputs, not full OOF.
    Full field tensors may be packed once by prepare_tensor_cache and mmap-backed
    during training; a frame-only LRU bounds uncached use.
    """
    def __init__(self,visual_root,data_root,splits_path,radar_root,sigma_calibration_file,
                 split='train',window='rectangular',episodes=None,cache_size=2,include_radar=True,evidence_nodes=64):
        self.visual_root=Path(visual_root).resolve();self.data_root=Path(data_root).resolve();self.radar_root=Path(radar_root).resolve()
        self.split=split;self.window=window;self.cache_size=max(0,int(cache_size));self.include_radar=bool(include_radar)
        self.evidence_nodes=int(evidence_nodes);self._frames=OrderedDict();self._episodes=OrderedDict();self.expected={};self.hdf_identities={}
        if split not in ('train','validation') or window!='rectangular':raise ValueError('Expected TRAIN/Validation and rectangular radar')
        splits=_read(splits_path)
        if set(splits['splits'])!={'train','validation'} or set(splits['splits']['train'])&set(splits['splits']['validation']):
            raise ValueError('Expected disjoint TRAIN/Validation episodes and no TEST')
        self.protocol=_read(self.data_root/'protocol.json');protocol_sha=sha_file(self.data_root/'protocol.json')
        if splits['capture_protocol_sha256']!=protocol_sha:raise ValueError('Split capture protocol mismatch')
        names=list(splits['splits'][split] if episodes is None else episodes)
        if not names or len(set(names))!=len(names) or not set(names)<=set(splits['splits'][split]):raise ValueError('Invalid selected episode split')
        visual_profile=profile(self.visual_root)
        loc=_read(self.visual_root/'localization/prediction_results/current/manifest.json')
        frozen=_read(Path(loc.get('binding',loc)['phase_output'])/'manifest.json');self.detector_sha=frozen['detector_sha']
        if frozen.get('protocol_sha256')!=protocol_sha:raise ValueError('Frozen visual model uses another capture protocol')
        self.sigma_scale,sigma_binding=calibration_binding(sigma_calibration_file,frozen,visual_profile,splits,protocol_sha)
        radar_summary=_read(self.radar_root/'summary.json')
        if radar_summary.get('status')!='complete' or radar_summary.get('schema')!='radar_joint_power_v2':
            raise ValueError('Native rectangular radar spectra are incomplete')
        detection=self.visual_root/'detection/prediction_results/current';det_index=checked_index(detection)
        verify_artifact(detection,'manifest.json',det_index);det_manifest=_read(detection/'manifest.json')
        if det_manifest.get('binding',det_manifest)['phase_complete_sha256']!=visual_profile['frozen_predictions_sha256']:
            raise ValueError('Frozen detector and localization versions differ')
        self.samples=[];self._receipts={};self._echo_identity={};optical_certificates={}
        for name in names:
            if re.fullmatch('episode_[0-9]{6}',name) is None:raise ValueError('Invalid episode name')
            root=self.data_root/name
            for filename in ('frames.jsonl','metadata.json','echoes/metadata.json','echoes/frames.jsonl'):
                p=root/filename;actual=sha_file(p)
                if actual!=self.protocol['episodes'][name]['files'][filename]:raise ValueError('Published capture source changed: '+str(p))
                self.expected[str(p)]=actual
            source=radar_summary['sources'][name]
            if source['metadata_sha256']!=self.expected[str(root/'echoes/metadata.json')] or source['frames_sha256']!=self.expected[str(root/'echoes/frames.jsonl')]:
                raise ValueError('Radar spectra came from a different episode IQ generation')
            # Verify the actual RF point used by IQ synthesis before navigation
            # at the camera optical center is used as an observer input. Only
            # these explicitly selected fields enter this source audit; target
            # truth and separate body navigation do not enter the model.
            echo_rows=list(map(json.loads,(root/'echoes/frames.jsonl').read_text().splitlines()))
            camera_rows=[dict(frame_idx=r['frame_idx'],camera=r['camera'])
                         for r in map(json.loads,(root/'frames.jsonl').read_text().splitlines())]
            observer_rows=[dict(frame_idx=r['frame_idx'],observer_reference=r.get('observer_reference',{})) for r in echo_rows]
            certificate=validate_optical_center_reference(_read(root/'echoes/metadata.json'),camera_rows,observer_rows)
            optical_certificates[name]={key:value for key,value in certificate.items() if key!='reference_body_positions_ned_m'}
            # Only physical timestamps and IQ provenance survive this boundary.
            echo={r['frame_idx']:{k:r[k] for k in ('physical_time_s','iq_sha256')} for r in echo_rows}
            self._echo_identity[name]=echo
            for module in ('localization','association','group_state'):
                directory=self.visual_root/module/'prediction_results/current'
                index=checked_index(directory);rel=f'predictions/{name}/.episode_complete.json';verify_artifact(directory,rel,index)
                receipt_path=directory/rel;self.expected[str(receipt_path)]=sha_file(receipt_path);receipt=_read(receipt_path)
                for filename,signature in receipt['files'].items():
                    if Path(filename).name!=filename:raise ValueError('Unsafe V2G episode receipt path')
                    self.expected[str(receipt_path.parent/filename)]=signature
            det_path=detection/f'predictions/{name}/frames.jsonl';verify_artifact(detection,str(det_path.relative_to(detection)),det_index)
            self.expected[str(det_path)]=sha_file(det_path)
            rows=list(map(json.loads,det_path.read_text().splitlines()));ids=[r['frame_idx'] for r in rows]
            if len(set(ids))!=len(ids) or set(ids)!=set(echo):raise ValueError('Capture/radar/detection frame coverage differs')
            for row in rows:
                fid=row['frame_idx'];p=self.radar_root/name/f'frame_{fid:05d}.h5';receipt_path=p.with_suffix('.json');receipt=_read(receipt_path)
                if receipt.get('schema')!='radar_joint_power_v2' or receipt.get('frame_idx')!=fid or receipt.get('window')!=window:
                    raise ValueError('Native radar frame/window identity mismatch')
                if receipt.get('source_iq_sha256')!=echo[fid]['iq_sha256']:raise ValueError('Radar spectrum and mixed IQ source SHA differ')
                if re.fullmatch('[0-9a-f]{64}',str(receipt.get('h5_sha256',''))) is None:raise ValueError('Missing HDF5 source checksum')
                self.expected[str(receipt_path)]=sha_file(receipt_path);self.expected[str(p)]=receipt['h5_sha256']
                self.hdf_identities[str(p)]=file_identity(p);self._receipts[(name,fid)]=receipt
                for d in row['detections']:
                    ref=Path(d['roi_feature_ref']['file']).resolve()
                    if not ref.is_relative_to((self.visual_root/'detection/frame_features_cache').resolve()):raise ValueError('ROI path is outside frozen cache')
                    if str(ref) not in self.expected:
                        receipt=_read(ref.with_suffix('.json'));actual=sha_file(ref)
                        if actual!=receipt['sha256']:raise ValueError('ROI cache SHA mismatch')
                        self.expected[str(ref)]=actual;self.expected[str(ref.with_suffix('.json'))]=sha_file(ref.with_suffix('.json'))
                self.samples.append((name,fid))
        module=Path(__file__).resolve().parents[1]
        paths=[Path(__file__),Path(__file__).with_name('contracts.py'),Path(__file__).with_name('field.py'),SOURCE,
            module/'observer/query.py',module/'scripts/v2g.py',module/'scripts/common.py',module/'scripts/geometry.py',
            module/'scripts/radar.py',module/'localization/data.py',module/'diagnostics/vision_geometry.py']
        self.binding=dict(schema=SCHEMA,split=split,window=window,episodes=names,
            sources=self.expected,source_sha256=digest(self.expected),
            source_file_identity_sha256=digest({p:file_identity(p) for p in self.expected}),
            radar_file_identity_sha256=digest(self.hdf_identities),radar_root=str(self.radar_root),
            source_verification='published SHA + file identity binding; native field SHA verified on extraction, cache SHA on reuse',
            split_manifest_sha256=sha_file(splits_path),protocol_sha256=protocol_sha,frozen_visual_profile=visual_profile,
            sigma_calibration=sigma_binding,implementation_sha256=digest({str(p):sha_file(p) for p in paths}),
            observer_feature_names=OBSERVER_FEATURE_NAMES,observer_in_group=False,navigation_covariance_available=False,
            observer_optical_reference_certification_sha256=digest(optical_certificates),
            observer_RF_reference='verified reported camera optical center; source audit only, body navigation never substituted',
            lomo_measurement_covariance_available=False,GT_in_model_inputs=False,
            TRAIN_predictions='frozen in-sample operational predictions; not depth-head OOF',detector_OOF=False,
            candidate_dependency=False,phase_e_dependency=False,full_native_doppler_bins=40,include_radar=self.include_radar,
            evidence_nodes=self.evidence_nodes,normalization='log1p(linear power / frame-global positive-valid median); no member-conditioned normalization')

    def __len__(self):return len(self.samples)

    def _checked(self,path):
        path=Path(path)
        if sha_file(path)!=self.expected[str(path)]:raise ValueError('Frozen source changed: '+str(path))

    def _episode(self,name):
        if name in self._episodes:self._episodes.move_to_end(name);return self._episodes[name]
        root=self.data_root/name;det=self.visual_root/'detection/prediction_results/current/predictions'/name/'frames.jsonl'
        for p in (root/'metadata.json',root/'frames.jsonl',det):self._checked(p)
        for module in ('localization','association','group_state'):
            folder=self.visual_root/module/'prediction_results/current/predictions'/name
            for filename in ('frames.jsonl','.episode_complete.json','coordinate_frame.json'):
                p=folder/filename
                if str(p) in self.expected:self._checked(p)
        records,coordinate,_=read_episode(self.visual_root,name)
        if coordinate.get('extrinsics_sha256')!=self.expected[str(root/'echoes/metadata.json')]:raise ValueError('Visual/radar base metadata differ')
        for r in records:
            echo=self._echo_identity[name].get(r['frame_idx'])
            if echo is None or not np.isclose(echo['physical_time_s'],r['physical_time_s'],atol=1e-8,rtol=0):raise ValueError('Visual/radar physical time mismatch')
        result=(_read(root/'metadata.json'),{r['frame_idx']:r for r in map(json.loads,(root/'frames.jsonl').read_text().splitlines())},
            {r['frame_idx']:r for r in map(json.loads,det.read_text().splitlines())},{r['frame_idx']:r for r in records},coordinate)
        self._episodes[name]=result
        while len(self._episodes)>2:self._episodes.popitem(last=False)
        return result

    def __getitem__(self,index):
        if index in self._frames:self._frames.move_to_end(index);return self._frames[index]
        name,fid=self.samples[index];metadata,capture,det,records,coordinate=self._episode(name)
        raw=records[fid];frame=dict(raw,members=[dict(m,depth_std_m=m['depth_std_m']*self.sigma_scale if m['depth_std_m'] is not None else None) for m in raw['members']])
        roi={};opened={}
        for row in det[fid]['detections']:
            ref=row['roi_feature_ref'];path=Path(ref['file']).resolve()
            if str(path) not in opened:
                self._checked(path);self._checked(path.with_suffix('.json'));receipt=_read(path.with_suffix('.json'))
                if receipt['identity']['binding']['weights_sha256']!=self.detector_sha:raise ValueError('ROI detector checkpoint differs')
                with np.load(path,allow_pickle=False) as arrays:opened[str(path)]={key:arrays[key] for key in arrays.files}
            values=opened[str(path)];i=int(ref['row'])
            if ref['key']!='roi' or i<0 or i>=len(values['roi']) or not np.allclose(values['boxes'][i],row['bbox_xyxy'],atol=1e-5,rtol=0):
                raise ValueError('ROI detection UID/box/row correspondence differs')
            roi[row['detection_uid']]=values['roi'][i]
        self._checked(raw['graph_file'])
        with np.load(raw['graph_file'],allow_pickle=False) as arrays:graph={k:arrays[k] for k in arrays.files}
        inputs,boxes,observer=observation_inputs(frame,coordinate,det[fid]['detections'],roi,capture,metadata,graph)
        precise_rays=tuple(np.asarray([m[key] for m in frame['members']],float).reshape(-1,3) for key in ('ray_origin','ray_direction'))
        labels,truth_meta=supervision(inputs,boxes,capture[fid],coordinate,precise_rays=precise_rays)
        radar_path=self.radar_root/name/f'frame_{fid:05d}.h5'
        if file_identity(radar_path)!=self.hdf_identities[str(radar_path)]:raise ValueError('Radar source changed after dataset inventory')
        self._checked(radar_path.with_suffix('.json'))
        if self.include_radar:inputs.update({k:_tensor(v) for k,v in read_field(radar_path,coordinate,self.evidence_nodes,self._receipts[(name,fid)]).items()})
        meta=dict(episode_id=name,frame_idx=fid,physical_time_s=frame['physical_time_s'],coordinate_frame='base_local',
            track_ids=[m['track_id'] for m in frame['members']],track_uids=[m['track_uid'] for m in frame['members']],
            detection_uids=[m['detection_uid'] for m in frame['members']],detection_count=len(frame['members']),window=self.window,
            gsjem_observer=observer,radar_file=str(radar_path),radar_receipt_sha256=self.expected[str(radar_path.with_suffix('.json'))],
            radar_h5_sha256=self.expected[str(radar_path)],radar_source_iq_sha256=self._echo_identity[name][fid]['iq_sha256'],**truth_meta)
        result=dict(inputs=inputs,labels=labels,metadata=meta)
        if self.cache_size:
            self._frames[index]=result
            while len(self._frames)>self.cache_size:self._frames.popitem(last=False)
        return result


def collate_frames(samples):
    """Pad member and pair axes; radar field axes stay on the native FFT grid."""
    if not samples:raise ValueError('Cannot collate an empty batch')
    n=max(1,max(len(s['inputs']['mu']) for s in samples));b=len(samples);inputs={}
    for key,first in samples[0]['inputs'].items():
        if any(key not in s['inputs'] for s in samples):raise ValueError('Mixed continuous input contracts')
        shape=(n,n,*first.shape[2:]) if key in PAIR_FIELDS else (n,*first.shape[1:]) if key in MEMBER_FIELDS else first.shape
        out=torch.full((b,*shape),False if first.dtype==torch.bool else float('nan'),dtype=first.dtype)
        for i,sample in enumerate(samples):
            value=sample['inputs'][key];out[(i,)+tuple(slice(0,x) for x in value.shape)]=value
        inputs[key]=out
    labels={}
    for key,first in samples[0]['labels'].items():
        out=torch.full((b,n,*first.shape[1:]),False if first.dtype==torch.bool else float('nan'),dtype=first.dtype)
        for i,sample in enumerate(samples):out[i,:len(sample['labels'][key])]=sample['labels'][key]
        labels[key]=out
    return dict(inputs=inputs,labels=labels,metadata=[s['metadata'] for s in samples])


prepare_cache=prepare_tensor_cache
