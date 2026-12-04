"""Shared, label-free single-frame boxes and final-box ROI observations."""
import hashlib
import inspect
import json
import os
import fcntl
from pathlib import Path
import numpy as np
import torch
from torchvision.models.detection.transform import resize_boxes
from ..layout import baseline_path, source_sha256, DETECTION_RESULTS, result_path
from .dinov3_detector import DINOv3Detector, sha256
from .dinov3_inference import exclusive_indices, center_distance_indices, exclusion_metadata

PROJECT=Path(__file__).resolve().parents[3]
LEGACY_EXTRACTOR_SHA='651107d21bc5ac8a838dfa5eed81adcc7e4d81071e5367a28ed7e305e48209d3'
DEFAULT_ROOT=DETECTION_RESULTS

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

class FrozenROIExtractor:
    def __init__(self,weights,device,confidence):
        detector=DINOv3Detector(weights,device,confidence)
        self.model=detector.model.requires_grad_(False).eval()
        self.device=torch.device(device)
        self.confidence=confidence

    @torch.inference_mode()
    def __call__(self,rgb):
        model=self.model
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError('The complete detector must remain frozen and in eval mode')
        image=torch.from_numpy(np.array(rgb,copy=True)).permute(2,0,1).float().to(self.device)/255
        original=[tuple(image.shape[-2:])]
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
            images,_=model.transform([image])
            features=model.backbone(images.tensors)
            proposals,_=model.rpn(images,features)
            predictions,_=model.roi_heads(features,proposals,images.image_sizes)
            prediction=model.transform.postprocess(predictions,images.image_sizes,original)[0]
            selected=prediction['scores'] >= self.confidence
            boxes=prediction['boxes'][selected].float()
            scores=prediction['scores'][selected].float()
            b,s=boxes.cpu().numpy(),scores.cpu().numpy()
            keep=exclusive_indices(b,s)
            keep=keep[center_distance_indices(b[keep],s[keep])]
            boxes=boxes[torch.as_tensor(keep,device=self.device)]
            scores=scores[torch.as_tensor(keep,device=self.device)]
            if not len(boxes):return np.empty((0,4),np.float32),np.empty(0,np.float32),np.empty((0,1024),np.float32)
            # Re-pool the final regressed boxes, not the original RPN proposals.
            transformed=resize_boxes(boxes,original[0],images.image_sizes[0])
            pooled=model.roi_heads.box_roi_pool(features,[transformed],images.image_sizes)
            roi=model.roi_heads.box_head(pooled)
        if roi.shape != (len(boxes),1024):raise ValueError('Expected native 1024-D ROI box-head features')
        return boxes.cpu().numpy(),scores.cpu().numpy(),roi.float().cpu().numpy()


def rows_for(observation):
    return [dict(detection_id=i,detection_uid=f'{observation["key"]}:{i}',
        bbox_xyxy=box.tolist(),center_px=((box[:2]+box[2:])/2).tolist(),
        detection_score=float(score),roi_feature_ref=dict(file=observation['file'],key='roi',row=i))
        for i,(box,score) in enumerate(zip(observation['boxes'],observation['scores']))]


class ObservationStore:
    """Detection-owned atomic cache, reused by detection and localization.

    A cache hit never constructs the detector. Files use episode/frame names;
    immutable revisions retain older configurations without overwriting them.
    Legacy import strips labels and preserves the exact box/ROI row order.
    Separate consumers apply their temporal rules after this common boundary.
    """
    def __init__(self,weights,device='cpu',confidence=.8,root=None,baseline=None):
        self.weights=Path(weights);self.device=device;self.confidence=float(confidence)
        self.root=Path(root) if root else DEFAULT_ROOT
        self.baseline=result_path(baseline) if baseline else baseline_path()
        self.binding=dict(schema='shared_rgb_roi_v1',weights_sha256=sha256(weights),confidence=self.confidence,
            exclusion=exclusion_metadata(),implementation=source_sha256(__file__),
            detector_implementation=source_sha256(Path(__file__).with_name('dinov3_detector.py')))
        self.extractor=None;self._legacy_name=None;self._legacy=None

    def _legacy_frame(self,source):
        # Only import the published final-box 1024-D format, with matching provenance.
        try:extractor_sha=hashlib.sha256(inspect.getsource(FrozenROIExtractor).rstrip().encode()).hexdigest()
        except (TypeError,OSError):return None
        if extractor_sha!=LEGACY_EXTRACTOR_SHA:return None
        source=Path(source).resolve();episode=source.parent.parent.name
        if self._legacy_name!=episode:
            self._legacy_name=episode;self._legacy=None
            run_path=self.baseline/'run_config.json'
            if not run_path.is_file():return None
            run=json.loads(run_path.read_text());cache=self.baseline/'features'/run['feature_fingerprint'][:16]
            manifest=json.loads((cache/'manifest.json').read_text());binding=manifest['binding']
            if digest(binding)!=run['feature_fingerprint']:raise ValueError('Legacy feature manifest corrupted')
            if (binding.get('schema')!='visual_ray_depth_features_v1' or
                binding['detector_sha256']!=self.binding['weights_sha256'] or
                binding['confidence']!=self.confidence or binding['exclusion']!=self.binding['exclusion'] or
                binding['detector_implementation']!=self.binding['detector_implementation']):return None
            root=Path(run['config']['data_root']).resolve()
            if not source.is_relative_to(root/episode):return None
            protocol_path=root/'protocol.json'
            if sha256(protocol_path)!=binding['protocol_sha256']:raise ValueError('Legacy RGB protocol changed')
            protocol=json.loads(protocol_path.read_text())
            if episode not in protocol['episodes']:return None
            # Validate RGB identities only; GT is not an input to this cache.
            published=protocol['episodes'][episode]
            for row in published['rgb']:
                info=(root/episode/row['path']).stat()
                if [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]!=[row[k] for k in ('device','inode','size','mtime_ns')]:
                    raise ValueError('Published RGB changed')
            path=cache/f'{episode}.pt';receipt=path.with_suffix('.json')
            if not path.is_file() or not receipt.is_file():return None
            proof=json.loads(receipt.read_text())
            if proof['fingerprint']!=run['feature_fingerprint'] or proof['sha256']!=sha256(path):
                raise ValueError('Legacy feature checksum mismatch')
            saved=torch.load(path,map_location='cpu',weights_only=False)
            grouped={}
            for i,row in enumerate(saved['records']):grouped.setdefault(row['frame_index'],[]).append(i)
            self._legacy=(root,grouped,saved['records'],saved['roi'].numpy(),published)
        if self._legacy is None:return None
        root,grouped,records,roi,published=self._legacy
        if not source.is_relative_to(root/episode):return None
        if str(source.relative_to(root/episode)) not in {r['path'] for r in published['rgb']}:return None
        fid=int(source.stem.removeprefix('frame_'));indices=grouped.get(fid,[])
        return (np.asarray([records[i]['bbox_xyxy'] for i in indices],np.float32).reshape(-1,4),
            np.asarray([records[i]['score'] for i in indices],np.float32),roi[indices].astype(np.float32))

    def get(self,source,rgb=None,allow_compute=True):
        source=Path(source).resolve()
        identity=dict(binding=self.binding,source_rgb=str(source),source_rgb_sha256=sha256(source))
        key=digest(identity)
        episode=source.parent.parent.name if source.parent.name=='rgb' else source.parent.name
        folder=self.root/'frame_features_cache'/episode;folder.mkdir(parents=True,exist_ok=True)
        base=folder/f'{source.stem}.npz'
        with base.with_suffix('.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            candidates=[base,*sorted(folder.glob(source.stem+'__version_*.npz'))]
            path=None
            for candidate in candidates:
                receipt=candidate.with_suffix('.json')
                if receipt.is_file() and json.loads(receipt.read_text()).get('identity')==identity:
                    path=candidate;break
            if path is None:
                path=base
                version=2
                while path.exists() or path.with_suffix('.json').exists():
                    path=folder/f'{source.stem}__version_{version:03d}.npz';version+=1
            receipt=path.with_suffix('.json')
            if path.is_file() and receipt.is_file():
                meta=json.loads(receipt.read_text())
                if meta['identity']!=identity or meta['sha256']!=sha256(path):raise ValueError('Shared observation corrupted')
                with np.load(path,allow_pickle=False) as values:boxes,scores,roi=(values[k] for k in ('boxes','scores','roi'))
            else:
                values=self._legacy_frame(source);origin='validated_visual_depth_cache'
                if values is None:
                    if not allow_compute:return None
                    if rgb is None:
                        from PIL import Image
                        with Image.open(source) as image:rgb=np.asarray(image.convert('RGB'))
                    if self.extractor is None:self.extractor=FrozenROIExtractor(self.weights,self.device,self.confidence)
                    values=self.extractor(rgb);origin='frozen_detector'
                boxes,scores,roi=values
                self.validate(boxes,scores,roi)
                temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
                try:
                    with temporary.open('wb') as f:np.savez_compressed(f,boxes=boxes,scores=scores,roi=roi)
                    temporary.replace(path)
                    meta=dict(identity=identity,sha256=sha256(path),origin=origin)
                    temporary.write_text(json.dumps(meta,sort_keys=True)+'\n');temporary.replace(receipt)
                finally:temporary.unlink(missing_ok=True)
            self.validate(boxes,scores,roi)
        return dict(key=key,file=str(path),boxes=boxes,scores=scores,roi=roi,identity=identity)

    @staticmethod
    def validate(boxes,scores,roi):
        n=len(boxes)
        if boxes.shape!=(n,4) or scores.shape!=(n,) or roi.shape!=(n,1024):raise ValueError('Invalid shared observation shape')
        if any(not np.isfinite(x).all() for x in (boxes,scores,roi)):raise ValueError('Nonfinite shared observation')
        if np.any(boxes[:,2:]<=boxes[:,:2]) or np.any((scores<0)|(scores>1)):raise ValueError('Invalid boxes/scores')
