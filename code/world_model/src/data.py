"""GT-free Phase F observations for causal G1 state estimation."""
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
from world_model.scripts.source_compatibility import source_sha
from multimodal_fusion.scripts.common import digest,sha_file
from multimodal_fusion.scripts.v2g import checked_index,verify_artifact


def observation_covariance(direction,depth_std_m,transverse_std_m=.5):
    direction=np.asarray(direction,float);sigma=float(depth_std_m)
    if direction.shape!=(3,) or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction),1.,atol=1e-5):
        raise ValueError('Position covariance requires a finite unit ray')
    if not np.isfinite(sigma) or sigma<=0 or not np.isfinite(transverse_std_m) or transverse_std_m<=0:
        raise ValueError('Position uncertainty scales must be positive')
    longitudinal=np.outer(direction,direction)
    return sigma*sigma*longitudinal+transverse_std_m**2*(np.eye(3)-longitudinal)


class WorldSources:
    def __init__(self,localization_root,query_root,splits_path,variant='B2',transverse_std_m=.5):
        if variant not in ('B1','B2'):raise ValueError('G1 observations must use trained B1 or B2')
        if not np.isfinite(transverse_std_m) or transverse_std_m<=0:raise ValueError('transverse_std_m must be positive')
        self.root=Path(localization_root).resolve();self.query_root=Path(query_root).resolve();self.variant=variant;self.transverse_std_m=transverse_std_m
        self._detection_cache=OrderedDict();self._indices={};self._source_files={};self._frame_checksums={}
        self._prediction_stat={}
        complete_path=self.root/'complete.json';complete=json.loads(complete_path.read_text())
        if complete.get('status')!='complete':raise ValueError('Complete Phase F before running G1')
        f_binding=complete['binding']
        if f_binding.get('GT_in_forward') is not False:raise ValueError('Phase F must declare GT-free forward inputs')
        splits_path=Path(splits_path).resolve();splits=json.loads(splits_path.read_text())
        if set(splits['splits'])!={'train','validation'}:raise ValueError('G1 retains TRAIN/validation only; no TEST is added')
        self.split_of={}
        for split,names in splits['splits'].items():
            for name in names:
                if name in self.split_of:raise ValueError('Episode splits overlap')
                self.split_of[name]=split
        if f_binding['split_manifest_sha256']!=sha_file(splits_path):raise ValueError('Phase F split version differs')
        q_summary_path=self.query_root/'summary.json';q_summary=json.loads(q_summary_path.read_text())
        if q_summary.get('status')!='complete':raise ValueError('D1 queries are incomplete')
        self.window=f_binding['window'];self.q_profile=q_summary['visual_profile'];self.q_config=q_summary['config']
        self.q_implementation=q_summary['implementation_sha256']
        self._source_files.update({str(complete_path):sha_file(complete_path),str(q_summary_path):sha_file(q_summary_path),str(splits_path):sha_file(splits_path)})
        artifacts=complete['artifacts_sha256'];model_path=self.root/variant/'best.pt'
        if sha_file(model_path)!=artifacts.get(f'{variant}/best.pt'):raise ValueError('Phase F model checkpoint SHA changed')
        self.checkpoint_sha256=sha_file(model_path);self._source_files[str(model_path)]=self.checkpoint_sha256
        all_registered=set(q_summary['artifacts']);expected_scope=set()
        for split in ('train','validation'):
            dataset=f_binding['datasets'][split]
            if dataset['query_summary_sha256']!=sha_file(q_summary_path):raise ValueError('Phase F and D1 source versions differ')
            names=set(dataset['episodes']);expected_scope|=names
            if not names<=set(splits['splits'][split]):raise ValueError('Phase F episode assigned to another split')
            path=self.root/variant/f'{split}_predictions.jsonl'
            if sha_file(path)!=artifacts.get(f'{variant}/{path.name}'):raise ValueError('Phase F prediction SHA changed: '+str(path))
            self._source_files[str(path)]=sha_file(path)
            stat=path.stat();self._prediction_stat[str(path)]=(stat.st_ino,stat.st_size,stat.st_mtime_ns)
            with path.open('rb') as stream:
                while True:
                    offset=stream.tell();raw=stream.readline()
                    if not raw:break
                    row=json.loads(raw);name=row['episode_id'];fid=row['frame_idx']
                    if name not in names:raise ValueError('Prediction row outside its declared split')
                    if row.get('coordinate_frame')!='base_local' or row.get('model')!=variant or row.get('checkpoint_sha256')!=self.checkpoint_sha256:
                        raise ValueError('Phase F prediction identity/checkpoint/coordinate mismatch')
                    self._indices.setdefault(name,[]).append((int(fid),float(row['physical_time_s']),path,offset))
                    relative=f'{self.window}/{name}/frame_{fid:05d}.npz'
                    if relative not in all_registered:raise ValueError('Missing corresponding D1 frame')
                    query=self.query_root/Path(relative).with_suffix('.json');actual=sha_file(query)
                    self._frame_checksums[(name,int(fid))]=actual;self._source_files[str(query)]=actual
        if set(self._indices)!=expected_scope:raise ValueError('Phase F prediction export has incomplete episode coverage')
        for name,rows in self._indices.items():
            ids=[r[0] for r in rows];times=np.asarray([r[1] for r in rows])
            if len(set(ids))!=len(ids) or ids!=sorted(ids) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
                raise ValueError('Prediction frames must be unique and chronological in physical time')
            registered={int(Path(p).stem.split('_')[-1]) for p in all_registered if p.startswith(f'{self.window}/{name}/')}
            if set(ids)!=registered:raise ValueError('Phase F prediction export is missing physical frames for '+name)
        self.episodes=sorted(self._indices)
        # Inspect all inference-only joins before recording the source binding.
        for name in self.episodes:
            for _ in self.iter_episode_frames(name):pass
        self.binding=dict(schema='causal_world_model_observations_v1',variant=variant,window=self.window,
            checkpoint_sha256=self.checkpoint_sha256,phase_f_complete_sha256=sha_file(complete_path),
            split_manifest_sha256=sha_file(splits_path),sources_sha256=digest(self._source_files),sources=self._source_files,
            episodes=self.episodes,split_counts={s:sum(self.split_of[e]==s for e in self.episodes) for s in ('train','validation')},
            covariance_model='sigma_depth^2 ddT + transverse_std_m^2 (I-ddT)',transverse_std_m=transverse_std_m,
            uncertainty_status='heuristic transverse scale and uncalibrated post-fusion sigma; not certified coverage',
            TRAIN_scope='in-sample Phase F operational predictions; no held-out training-score claim',GT_in_observations=False,
            implementation_sha256=source_sha(__file__))

    def _detections(self,name,record):
        source=Path(record['binding']['visual_episode_sources']['localization']['file'])
        visual_root=source.parents[5];root=visual_root/'detection/prediction_results/current'
        key=(str(root),name)
        if key in self._detection_cache:
            self._detection_cache.move_to_end(key);return self._detection_cache[key]
        index=checked_index(root);verify_artifact(root,'manifest.json',index)
        manifest=json.loads((root/'manifest.json').read_text())
        if manifest.get('binding',manifest)['phase_complete_sha256']!=self.q_profile['frozen_predictions_sha256']:
            raise ValueError('Phase F/D1 and detection confidence versions differ')
        relative=f'predictions/{name}/frames.jsonl';verify_artifact(root,relative,index);path=root/relative
        for file in (path,root/'complete.json',root/'manifest.json'):self._source_files[str(file)]=sha_file(file)
        frames={r['frame_idx']:r for r in map(json.loads,path.read_text().splitlines())}
        self._detection_cache[key]=frames
        while len(self._detection_cache)>2:self._detection_cache.popitem(last=False)
        return frames

    def iter_episode_frames(self,name):
        if name not in self._indices:raise ValueError('Unknown episode '+name)
        for path in {row[2] for row in self._indices[name]}:
            stat=path.stat()
            if (stat.st_ino,stat.st_size,stat.st_mtime_ns)!=self._prediction_stat[str(path)]:raise ValueError('Phase F predictions changed during G1')
        for fid,time,path,offset in self._indices[name]:
            with path.open('rb') as stream:stream.seek(offset);row=json.loads(stream.readline())
            query=self.query_root/self.window/name/f'frame_{fid:05d}.json'
            if sha_file(query)!=self._frame_checksums[(name,fid)]:raise ValueError('D1 source changed during G1')
            record=json.loads(query.read_text());signature=record.pop('content_sha256')
            if digest(record)!=signature or record['coordinate_frame']!='base_local':raise ValueError('D1 frame receipt mismatch')
            binding=record['binding']
            if binding['visual_profile']!=self.q_profile or binding['config_sha256']!=digest(self.q_config) or binding['implementation_sha256']!=self.q_implementation:
                raise ValueError('D1 contains mixed source/configuration versions')
            if record['episode_id']!=name or record['frame_idx']!=fid or not np.isclose(record['physical_time_s'],time,atol=1e-8,rtol=0):raise ValueError('Phase F/D1 time mismatch')
            by_uid={m['detection_uid']:m for m in record['members']};uids=row['detection_uids'];n=len(uids)
            if len(by_uid)!=len(record['members']) or len(set(uids))!=n or set(uids)!=set(by_uid):raise ValueError('Phase F/D1 detection UID mismatch')
            detection=self._detections(name,record)[fid];det={d['detection_uid']:d for d in detection['detections']}
            if len(det)!=len(detection['detections']) or set(det)!=set(uids):raise ValueError('Observation/detection confidence UID mismatch')
            for key in ('position_3d','depth_mean_m','depth_std_m','localization_valid','track_ids','track_uids'):
                if len(row[key])!=n:raise ValueError('Misaligned Phase F member arrays')
            members=[]
            for i,uid in enumerate(uids):
                reference=by_uid[uid];valid=bool(row['localization_valid'][i]);p=np.asarray(row['position_3d'][i],float)
                direction=np.asarray(reference['ray_direction'],float);origin=np.asarray(reference['ray_origin'],float)
                if row['track_ids'][i]!=reference['track_id'] or row['track_uids'][i]!=reference['track_uid']:raise ValueError('Phase F/D1 track identity mismatch')
                covariance=np.full((3,3),np.nan)
                if valid:
                    if p.shape!=(3,) or not np.isfinite(p).all() or not np.allclose(p,origin+float(row['depth_mean_m'][i])*direction,atol=2e-4,rtol=0):
                        raise ValueError('Phase F position does not follow its frozen visual ray')
                    covariance=observation_covariance(direction,row['depth_std_m'][i],self.transverse_std_m)
                confidence=float(det[uid]['detection_confidence'])
                if not np.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('Invalid detection confidence')
                members.append(dict(track_uid=reference['track_uid'],track_id=reference['track_id'],detection_uid=uid,
                    position_3d=p.tolist(),position_covariance=covariance.tolist(),confidence=confidence,
                    confidence_source='frozen detector confidence joined by detection UID',localization_valid=valid,
                    relation_context=reference['relation_context'],relation_context_valid=bool(reference['relation_context_valid']),
                    ray_origin=origin.tolist(),ray_direction=direction.tolist(),depth_std_m=row['depth_std_m'][i]))
            yield dict(episode_id=name,frame_idx=fid,physical_time_s=time,coordinate_frame='base_local',members=members,
                coordinate_transform=record['coordinate_transform'],split=self.split_of[name],model=self.variant,
                uncertainty_status='post-fusion sigma uncalibrated; transverse error floor is an engineering assumption')

    def validate_unchanged(self):
        for file,expected in self._source_files.items():
            if sha_file(file)!=expected:raise ValueError('G1 observation source changed: '+file)
        return True


def load_sources(localization_root,query_root,splits_path,variant='B2',transverse_std_m=.5):
    return WorldSources(localization_root,query_root,splits_path,variant,transverse_std_m)
