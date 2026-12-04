"""Post-hoc localization errors and single-identity tracking pictures (CPU only).

GT is used exclusively here for evaluation, never for prediction or association.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import colorsys
import fcntl
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from tqdm import tqdm
from .features import atomic_json,digest
from .dinov3_detector import sha256
from .geometry import match_boxes
from .frozen_inference import episode_paths,is_all_episodes


class IdentityAudit:
    """Observable identity contradictions; initial/new targets are not failures."""
    def __init__(self):self.track_truth={};self.truth_track={};self.previous_frame=None

    def update(self,fid,observations,truth,pairs):
        failures={};evaluated=0;switches=fragments=0
        for i,j in pairs:
            row=observations[i];tid=row['track_id'];gt=str(truth['ids'][j]);reasons=[]
            if tid in self.track_truth:
                evaluated+=1
                if self.track_truth[tid]!=gt:reasons.append('id_switch');switches+=1
            previous=self.truth_track.get(gt)
            if previous and previous[0]==self.previous_frame and previous[1]!=tid:
                reasons.append('track_fragmentation');fragments+=1
            if reasons:failures[i]=reasons
            self.track_truth[tid]=gt;self.truth_track[gt]=(fid,tid)
        self.previous_frame=fid
        return failures,dict(identity_comparisons=evaluated,id_switches=switches,track_fragmentations=fragments)


def color(identity):
    return tuple(round(c*255) for c in colorsys.hsv_to_rgb((identity*.61803398875)%1,.7,1))


LABEL_FONT_SIZE=24
FONT_PATH=Path('/usr/share/fonts/urw-base35/NimbusSans-Bold.otf')


@lru_cache(maxsize=1)
def label_font():
    return ImageFont.truetype(str(FONT_PATH),LABEL_FONT_SIZE) if FONT_PATH.is_file() else ImageFont.load_default(size=LABEL_FONT_SIZE)


def box(pen,xyxy,text,tint):
    """Large high-contrast labels; move crowded labels and draw a leader line."""
    font=label_font();padding=5
    bounds=pen.textbbox((0,0),text,font=font)
    width=bounds[2]-bounds[0]+2*padding;height=bounds[3]-bounds[1]+2*padding
    image_width,image_height=pen._image.size
    x0,y0,x1,y1=map(float,xyxy)
    occupied=getattr(pen,'_label_regions',[])
    targets=getattr(pen,'_target_regions',[])
    def overlaps(a,b):return a[0]<b[2]+3 and a[2]>b[0]-3 and a[1]<b[3]+3 and a[3]>b[1]-3
    candidates=[]
    for step in range(12):
        for y in (y0-height-5-step*(height+4),y1+5+step*(height+4)):
            x=min(max(0,x0),max(0,image_width-width));y=min(max(0,y),max(0,image_height-height))
            candidates.append((x,y,x+width,y+height))
    region=next((r for r in candidates if not any(overlaps(r,q) for q in occupied+targets)),candidates[0])
    occupied.append(region);pen._label_regions=occupied
    x,y,_,_=region
    if abs(y-(y0-height-5))>6:
        pen.line(((x0+x1)/2,(y0+y1)/2,min(max((x0+x1)/2,x),x+width),min(max((y0+y1)/2,y),y+height)),fill=tint,width=2)
    pen.rectangle(tuple(xyxy),outline=tint,width=3)
    pen.rounded_rectangle(region,radius=4,fill=(12,12,12),outline=tint,width=1)
    pen.text((x+padding-bounds[0],y+padding-bounds[1]),text,font=font,fill=tint)


def save_image(image,path):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.png.tmp')
    image.save(tmp,format='PNG',compress_level=1);tmp.replace(path)


def binding_for(phase_output,results_root,config):
    return dict(schema='member_visualizations_v1',phase_sha256=sha256(Path(phase_output)/'complete.json'),
        modules_sha256=sha256(Path(results_root)/'.workflow/current/complete.json'),
        implementation=sha256(__file__),label_font_size=LABEL_FONT_SIZE,font_sha256=sha256(FONT_PATH) if FONT_PATH.is_file() else 'Pillow-default',match_iou=config['match_iou'],
        protocol_sha256=sha256(Path(config['data_root'])/'protocol.json'),GT_used_for_inference=False,
        error_policy='GT-matched identity switch or consecutive-visible track fragmentation; first observations are not failures')


def visualization_status(phase_output,results_root,config):
    root=Path(results_root);expected=binding_for(phase_output,root,config)
    if not (root/'association/association_errors/manifest.json').is_file():return dict(status='pending',reason='缺少关联异常图片清单')
    for module in ('association','localization'):
        folder=root/module/'visualizations';marker=folder/'manifest.json'
        if not marker.is_file():return dict(status='pending',reason='缺少定位/关联逐帧可视化')
        saved=json.loads(marker.read_text())
        if saved.get('binding')!=expected:return dict(status='pending',reason='可视化输入或实现已变化')
        for rel,checksum in saved['artifacts'].items():
            path=root/module/rel
            if not path.is_file() or sha256(path)!=checksum:return dict(status='pending',reason='可视化缺失或校验失败')
    return dict(status='complete')


def render_members(phase_output,results_root,config,workers=16):
    from .result_integrity import phase_read_lock
    folder=Path(results_root)/'.workflow';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.member_visualizations.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with phase_read_lock(phase_output) as source:
            return _render_members(source,results_root,config,workers)


def _render_members(phase_output,results_root,config,workers):
    phase_output=Path(phase_output);root=Path(results_root);data_root=Path(config['data_root'])
    binding=binding_for(phase_output,root,config);protocol=json.loads((data_root/'protocol.json').read_text())
    paths=episode_paths(phase_output);flat=is_all_episodes(phase_output)
    if flat and {p.parent.name for p in paths}!=set(protocol['episodes']):raise ValueError('All-episode prediction coverage is incomplete')
    totals=Counter();artifacts={m:{} for m in ('association','localization')};expected_errors=set()
    def episode(path):
        name=path.parent.name;split=path.parent.parent.name
        if not flat and name in protocol['splits'].get('test',[]):raise ValueError('TEST is excluded from this visualization stage')
        raw=data_root/name/'frames.jsonl';meta=data_root/name/'metadata.json'
        declared=protocol['episodes'][name]
        for file in (raw,meta):
            if sha256(file)!=declared['files'][file.name]:raise ValueError('Published labels changed')
        truth={r['frame_idx']:r for r in map(json.loads,raw.read_text().splitlines())}
        source_rgb={r['path']:r for r in declared['rgb']}
        coord=json.loads((path.parent/'coordinate_frame.json').read_text())
        origin=np.asarray(coord['origin_ned']);basis=np.asarray(coord['basis_columns_in_ned'])
        audit=IdentityAudit();counts=Counter();files={m:{} for m in artifacts};error_paths=set()
        for frame in map(json.loads,path.read_text().splitlines()):
            fid=frame['frame_idx'];gt_available='group' in truth[fid]
            gt=truth[fid].get('group',dict(ids=[],bboxes_xywh=[],positions_ned=[]));observations=frame['observations']
            pairs=match_boxes([o['bbox_xyxy'] for o in observations],gt['bboxes_xywh'],config['match_iou'])
            failures,stats=audit.update(fid,observations,gt,pairs);counts.update(stats)
            by_detection=dict(pairs);matched_gt=set(by_detection.values());errors={}
            for i,j in pairs:
                if observations[i]['localization_valid']:
                    position=(np.asarray(gt['positions_ned'][j])-origin)@basis
                    errors[i]=float(np.linalg.norm(np.asarray(observations[i]['position_3d'])-position))
            source=data_root/name/truth[fid]['rgb_path'];info=source_rgb[truth[fid]['rgb_path']]
            st=source.stat()
            if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=[info[k] for k in ('device','inode','size','mtime_ns')]:raise ValueError('Published RGB changed')
            source_sha=sha256(source)
            key=digest(dict(binding=binding,frame=frame,labels=truth[fid],source_sha=source_sha,failures=failures))
            pictures={m:root/m/'visualizations'/Path(name if flat else split+'/'+name)/f'frame_{fid:05d}.png' for m in artifacts}
            receipts={m:p.with_suffix('.json') for m,p in pictures.items()};reused={}
            for m,picture in pictures.items():
                saved=json.loads(receipts[m].read_text()) if receipts[m].is_file() else {}
                reused[m]=saved.get('key')==key and picture.is_file() and sha256(picture)==saved.get('image_sha256')
            if not all(reused.values()):
                with Image.open(source) as source_image:
                    for m,picture in pictures.items():
                        if reused[m]:continue
                        image=source_image.convert('RGB');pen=ImageDraw.Draw(image);rows=[]
                        pen._target_regions=[o['bbox_xyxy'] for o in observations]
                        for i,obs in enumerate(observations):
                            tid=obs['track_id'];reason=failures.get(i,[])
                            if m=='association':
                                status='new' if obs['previous_observation_time_s'] is None else 'matched'
                                if status=='matched' and obs['association_confidence']<.1:status='low_confidence'
                                label=f'UAV{tid:03d} '+('/'.join(reason) if reason else status)
                                box(pen,obs['bbox_xyxy'],label,(255,50,50) if reason else color(tid))
                                rows.append(dict(detection_id=obs['detection_id'],track_id=tid,status=status,failures=reason))
                            else:
                                label=f'3D error {errors[i]:.2f} m' if i in errors else ('invalid localization' if i in by_detection else 'unmatched detection' if gt_available else 'GT unavailable')
                                box(pen,obs['bbox_xyxy'],label,(30,255,80) if i in errors else (255,80,50))
                                rows.append(dict(detection_id=obs['detection_id'],position_error_m=errors.get(i),matched_gt=i in by_detection))
                        if m=='localization':
                            for j,xywh in enumerate(gt['bboxes_xywh']):
                                if j not in matched_gt:
                                    x,y,w,h=xywh;box(pen,[x,y,x+w,y+h],'GT missed',(70,150,255))
                        save_image(image,picture);image.close()
                        atomic_json(receipts[m],dict(key=key,image_sha256=sha256(picture),episode_id=name,frame_idx=fid,
                            scope='all_episodes' if flat else split,GT_used_for_inference=False,observations=rows))
            for m,picture in pictures.items():
                for file in (picture,receipts[m]):files[m][str(file.relative_to(root/m))]=sha256(file)
            error=root/'association/association_errors'/Path(name if flat else split+'/'+name)/f'frame_{fid:05d}.png'
            if failures:
                error.parent.mkdir(parents=True,exist_ok=True)
                if not error.is_file() or sha256(error)!=sha256(pictures['association']):shutil.copyfile(pictures['association'],error)
                files['association'][str(error.relative_to(root/'association'))]=sha256(error);error_paths.add(error)
            elif error.exists():error.unlink()
            counts.update(frames=1,observations=len(observations),matched_gt=len(pairs),
                error_frames=int(bool(failures)),failed_observations=len(failures),
                localization_evaluated=len(errors),unmatched_detections=len(observations)-len(pairs),missed_gt=len(gt['ids'])-len(pairs))
        return counts,files,error_paths
    total=sum(protocol['episodes'][p.parent.name]['frames'] for p in paths)
    with ThreadPoolExecutor(max_workers=workers) as pool,tqdm(total=total,desc='Localization + association images',unit='frame') as progress:
        for counts,files,error_paths in pool.map(episode,paths):
            totals.update(counts);expected_errors.update(error_paths)
            for m in artifacts:artifacts[m].update(files[m])
            progress.update(counts['frames'])
    # Remove stale images and empty episode folders after a successful refresh.
    for m in artifacts:
        for folder in (root/m/'visualizations',root/m/'association_errors'):
            if not folder.exists():continue
            for p in folder.rglob('*'):
                if p.is_file() and p.suffix in ('.png','.json') and p.name!='manifest.json' and str(p.relative_to(root/m)) not in artifacts[m]:p.unlink()
            for p in sorted(folder.rglob('*'),key=lambda p:len(p.parts),reverse=True):
                if p.is_dir() and not any(p.iterdir()):p.rmdir()
        atomic_json(root/m/'visualizations/manifest.json',dict(binding=binding,counts=dict(totals),artifacts=artifacts[m],
            note=('All published episodes using one frozen depth head; includes training data, so these operational diagnostics are not held-out scores. ' if flat else '')+'GT identity errors are post-hoc diagnostics, not full MOT/IDF1 metrics. Unmatched detections and low confidence are reported separately.'))
    atomic_json(root/'association/association_errors/manifest.json',dict(binding=binding,error_frames=totals['error_frames'],
        files=sorted(str(p.relative_to(root/'association/association_errors')) for p in expected_errors)))
    print('[association] '+json.dumps(dict(totals),ensure_ascii=False),flush=True)
    return dict(totals)
