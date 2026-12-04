"""DINOv3 RGB inference with hard exclusion of overlapping nearby detections."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from ..layout import DETECTION_OUTPUT, source_sha256

from .dinov3_detector import DINOv3Detector as TrainedDINOv3Detector
from .dinov3_detector import DEFAULT_WEIGHTS, ROOT, sha256

NMS_IOU = 0.40
CENTER_MIN_IOU = 0.10
CENTER_X_FRACTION = 0.40
CENTER_Y_FRACTION = 0.60
CENTER_DISTANCE_PIXELS = 8.0
DEFAULT_CONFIDENCE = 0.8
DEFAULT_OUTPUT = DETECTION_OUTPUT


def exclusion_metadata():
    return dict(
        method="geometry_then_center_distance_v2",
        coordinates="original RGB pixels",
        nms_iou=NMS_IOU,
        minimum_iou_for_center_exclusion=CENTER_MIN_IOU,
        center_x_fraction_of_larger_width=CENTER_X_FRACTION,
        center_y_fraction_of_larger_height=CENTER_Y_FRACTION,
        center_distance_pixels=CENTER_DISTANCE_PIXELS,
        stages=["geometric_exclusion", "euclidean_center_distance_exclusion"],
        selection="highest score, stable input order on ties; compare retained boxes only",
        source_sha256=source_sha256(__file__),
    )


def exclusive_indices(boxes, scores):
    """Keep at most one box in each geometric conflict, in stable score order.

    Distances use box dimensions in the image plane. Each selected box retains
    its original coordinates and score. No target count or annotation is used.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if boxes.shape == (0,):
        boxes = boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.shape != (len(boxes),):
        raise ValueError("Expected XYXY boxes [N,4] and scores [N]")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Detection boxes and scores must be finite")
    sizes = boxes[:, 2:] - boxes[:, :2]
    if (sizes <= 0).any():
        raise ValueError("Detection boxes must have positive width and height")
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    areas = sizes.prod(axis=1)
    keep = []
    for index in np.argsort(-scores, kind="stable"):
        previous = np.asarray(keep, dtype=np.int64)
        intersection_size = np.maximum(
            np.minimum(boxes[index, 2:], boxes[previous, 2:])
            - np.maximum(boxes[index, :2], boxes[previous, :2]), 0,
        )
        intersection = intersection_size.prod(axis=1)
        iou = intersection / (areas[index] + areas[previous] - intersection)
        distance = np.abs(centers[index] - centers[previous])
        extent = np.maximum(sizes[index], sizes[previous])
        nearby = ((distance[:, 0] <= CENTER_X_FRACTION * extent[:, 0])
                  & (distance[:, 1] <= CENTER_Y_FRACTION * extent[:, 1]))
        conflict = (iou > NMS_IOU) | ((iou >= CENTER_MIN_IOU) & nearby)
        if not conflict.any():
            keep.append(int(index))
    return np.asarray(keep, dtype=np.int64)


def center_distance_indices(boxes, scores, radius=CENTER_DISTANCE_PIXELS):
    """Keep highest scores with centers strictly more than radius pixels apart."""
    boxes=np.asarray(boxes,dtype=np.float64)
    if boxes.shape==(0,):boxes=boxes.reshape(0,4)
    scores=np.asarray(scores,dtype=np.float64)
    if (boxes.ndim!=2 or boxes.shape[1]!=4 or scores.shape!=(len(boxes),) or not np.isfinite(boxes).all()
            or not np.isfinite(scores).all() or not np.isfinite(radius) or radius<0
            or ((boxes[:,2:]-boxes[:,:2])<=0).any()):
        raise ValueError('Expected finite XYXY boxes, scores and a nonnegative center radius')
    centers=(boxes[:,:2]+boxes[:,2:])/2
    keep=[]
    for index in np.argsort(-scores,kind='stable'):
        if not keep or not (((centers[keep]-centers[index])**2).sum(axis=1)<=radius**2).any():
            keep.append(int(index))
    return np.asarray(keep,dtype=np.int64)


class DINOv3Detector(TrainedDINOv3Detector):
    """The trained RGB detector with geometric exclusion enabled at its output."""

    def __init__(self, weights, device="cuda:0", confidence=None):
        super().__init__(weights, device, DEFAULT_CONFIDENCE if confidence is None else confidence)
        self.metadata["duplicate_filter"] = exclusion_metadata()

    def detect(self, rgb):
        detections = super().detect(rgb)
        keep = exclusive_indices(
            [detection.bbox_xyxy for detection in detections],
            [detection.score for detection in detections],
        )
        keep = keep[center_distance_indices(
            [detections[index].bbox_xyxy for index in keep],
            [detections[index].score for index in keep],
        )]
        return [detections[index] for index in keep]


def draw(rgb, detections):
    from PIL import Image, ImageDraw
    image=Image.fromarray(rgb);pen=ImageDraw.Draw(image)
    for index,d in enumerate(detections):
        x0,y0,x1,y1=d['bbox_xyxy'];cx,cy=d['center_px']
        pen.rectangle((x0,y0,x1,y1),outline=(30,255,80),width=2)
        pen.ellipse((cx-2,cy-2,cx+2,cy+2),fill=(255,220,30))
        pen.text((max(0,x0),max(0,y0-13)),f"UAV {d['detection_score']:.2f}",fill=(30,255,80),stroke_width=1,stroke_fill=(0,0,0))
    return image


def _write(path,value):
    import os
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def _worker(jobs, weights, device, confidence, binding, queue):
    import hashlib,io,os,traceback
    from PIL import Image
    detector=None
    try:
        for source,stem in jobs:
            source,stem=Path(source),Path(stem)
            raw=source.read_bytes();identity=dict(binding,source_rgb_sha256=hashlib.sha256(raw).hexdigest(),source_rgb=str(source))
            picture=Path(str(stem)+'.png');receipt=Path(str(stem)+'.json')
            if picture.is_symlink() or receipt.is_symlink():raise ValueError('Unexpected output symbolic link')
            old=json.loads(receipt.read_text()) if receipt.exists() else None
            if old is not None:
                if (old.get('identity')==identity and picture.is_file() and sha256(picture)==old.get('image_sha256')
                    and old.get('detected_count')==len(old['detections'])
                    and hashlib.sha256(json.dumps(old['detections'],sort_keys=True).encode()).hexdigest()==old.get('detections_sha256')):
                    queue.put(('reused',None));continue
            if detector is None:
                detector=DINOv3Detector(weights,device,confidence)
                if detector.metadata['weights_sha256']!=binding['weights_sha256']:
                    raise ValueError('Checkpoint changed while starting detection')
            with Image.open(io.BytesIO(raw)) as image:rgb=np.asarray(image.convert('RGB'))
            detections=detector.detect(rgb)
            rows=[dict(detection_id=i,bbox_xyxy=list(d.bbox_xyxy),center_px=d.center_px.tolist(),detection_score=float(d.score)) for i,d in enumerate(detections)]
            picture.parent.mkdir(parents=True,exist_ok=True)
            temporary=picture.with_name(picture.name+f'.{os.getpid()}.tmp')
            try:
                draw(rgb,rows).save(temporary,format='PNG')
                temporary.replace(picture)
            finally:temporary.unlink(missing_ok=True)
            _write(receipt,dict(identity=identity,detected_count=len(rows),detections=rows,
                detections_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),image_sha256=sha256(picture)))
            queue.put(('written',None))
        queue.put(('done',None))
    except BaseException:
        queue.put(('error',traceback.format_exc()))
        raise


def main(argv=None):
    import fcntl,hashlib,multiprocessing as mp,queue as queues,time
    import torch
    from tqdm import tqdm
    p=argparse.ArgumentParser(description='DINOv3 sequence detection with online temporal association'
        if os.environ.get('CGT_DINO_INTEGRATED')=='1' else 'DINOv3: detect every RGB independently, save JSON and annotated PNG')
    p.add_argument('--input',type=Path,default=ROOT.parents[1]/'data')
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--gpus',help='Comma-separated physical GPU indices, one independent model process per GPU')
    p.add_argument('--confidence',type=float,default=DEFAULT_CONFIDENCE,help='Minimum detection score (default: 0.8)')
    p.add_argument('--limit',type=int,help='Select only the first N RGB images for a smoke run')
    a=p.parse_args(argv)
    source=a.input.expanduser().resolve();output=a.output.expanduser().resolve()
    if a.limit is not None and a.limit<1:p.error('--limit must be positive')
    if not a.weights.is_file():p.error('DINOv3 checkpoint is missing')
    if not source.exists():p.error('RGB input does not exist')
    if output==source or output.is_relative_to(source) or source.is_relative_to(output):p.error('Input and output must be separate')
    if source.is_file():paths=[source];base=source.parent
    else:
        base=source
        if any(source.glob('episode_*/rgb')):paths=sorted(source.glob('episode_*/rgb/*'))
        else:paths=sorted(source.rglob('*'))
        paths=[f for f in paths if f.is_file() and f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}]
    if a.limit is not None:paths=paths[:a.limit]
    if not paths:p.error('No RGB images found')
    confidence=a.confidence
    if not 0<=confidence<=1:p.error('Confidence must be in [0,1]')
    devices=[a.device]
    if a.gpus:
        ids=a.gpus.split(',')
        if any(not i.isdigit() for i in ids) or len(set(ids))!=len(ids):p.error('--gpus must be unique GPU indices')
        devices=['cuda:'+i for i in ids]
    if any(d.startswith('cuda') for d in devices) and not torch.cuda.is_available():p.error('CUDA is unavailable; use --device cpu for a smoke run')
    devices=devices[:len(paths)]
    binding=dict(weights_sha256=sha256(a.weights),confidence=float(confidence),duplicate_filter=exclusion_metadata(),
        implementation={n:source_sha256(ROOT/'scripts'/n) for n in ('dinov3_inference.py','dinov3_detector.py','vision.py')})
    jobs=[];stems=set()
    for path in paths:
        relative=path.relative_to(base)
        if len(relative.parts)>=3 and relative.parts[-2]=='rgb':relative=Path(*relative.parts[:-2])/relative.name
        stem=output/relative.with_suffix('')
        if stem in stems:raise ValueError('Ambiguous output image name: '+str(stem))
        stems.add(stem);jobs.append((str(path),str(stem)))
    integrated=os.environ.get('CGT_DINO_INTEGRATED')=='1'
    if integrated:
        from .online_detection import group_jobs,assign_jobs
        groups=group_jobs(jobs);devices=devices[:min(len(devices),len(groups))]
        assignments=assign_jobs(groups,len(devices))
    else:assignments=[jobs[rank::len(devices)] for rank in range(len(devices))]
    output.mkdir(parents=True,exist_ok=True)
    state=dict(status='running',input=str(source),output=str(output),frames=len(jobs),completed_frames=0,reused_frames=0,
        devices=devices,identity=binding,tracking=False,labels_used=False,started_unix=time.time(),
        processing_mode='integrated_sequence_detection' if integrated else 'single_frame',temporal_association=integrated)
    with (output/'.detection.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=output/'summary.json'
        if previous.exists():
            old=json.loads(previous.read_text())
            if old.get('input')!=str(source):
                raise ValueError('Existing run uses a different input directory: '+str(output))
            if old.get('identity')!=binding:
                print('检测配置已变化，将逐帧重算并覆盖旧结果；已完成的新配置帧仍会跳过。',flush=True)
        context=mp.get_context('spawn');queue=context.Queue();children=[]
        try:
            for rank,device in enumerate(devices[:len(jobs)]):
                child=context.Process(target=_worker,args=(assignments[rank],str(a.weights),device,confidence,binding,queue))
                child.start();children.append(child)
            finished=0;last=0
            with tqdm(total=len(jobs),desc='DINOv3 + temporal' if integrated else 'DINOv3 RGB',unit='frame') as bar:
                while finished<len(children):
                    try:kind,message=queue.get(timeout=1)
                    except queues.Empty:
                        if any(c.exitcode not in (None,0) for c in children):raise RuntimeError('Detection worker exited unexpectedly')
                        if all(c.exitcode is not None for c in children):raise RuntimeError('Detection worker stopped without completion')
                        continue
                    if kind=='error':raise RuntimeError(message)
                    if kind=='temporal_stats':
                        current=state.setdefault('temporal_filter',dict(configuration=message['configuration']))
                        if current['configuration']!=message['configuration']:raise ValueError('Mixed temporal worker settings')
                        for key,value in message.items():
                            if key!='configuration':current[key]=current.get(key,0)+value
                        continue
                    if kind=='done':finished+=1;continue
                    state['completed_frames']+=1;state['reused_frames']+=kind=='reused';bar.update()
                    if time.monotonic()-last>1:_write(output/'summary.json',state);last=time.monotonic()
            for c in children:
                c.join()
                if c.exitcode:raise RuntimeError('Detection worker failed')
            with (output/'detections.jsonl.tmp').open('w') as stream:
                for _,stem in jobs:stream.write(json.dumps(json.loads(Path(str(stem)+'.json').read_text()),ensure_ascii=False)+'\n')
            (output/'detections.jsonl.tmp').replace(output/'detections.jsonl')
            state.update(status='complete',finished_unix=time.time())
        except BaseException as error:
            state.update(status='failed',error=str(error));raise
        finally:
            for c in children:
                if c.is_alive():c.terminate()
                c.join()
            queue.close();_write(output/'summary.json',state)
    print(json.dumps({k:state[k] for k in ['status','frames','reused_frames','output']},ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
