"""End-of-run detection statistics and optional post-hoc RGB box evaluation."""
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from .dinov3_detector import sha256
from ..layout import result_path,source_sha256
from .partitions import read_splits


def labels_for(source, cache, protocols):
    """Locate labels only after inference; never supply them to the detector."""
    folder=source.parent.parent if source.parent.name=='rgb' else source.parent
    if folder not in cache:
        metadata_path,frames_path=folder/'metadata.json',folder/'frames.jsonl'
        if not metadata_path.is_file() or not frames_path.is_file():
            cache[folder]=None
        else:
            raw_meta,raw_frames=metadata_path.read_bytes(),frames_path.read_bytes()
            metadata=json.loads(raw_meta)
            if metadata.get('status')!='complete':raise ValueError('Incomplete evaluation labels: '+str(folder))
            dataset=folder.parent
            if dataset not in protocols:
                protocol_path=dataset/'protocol.json'
                protocols[dataset]=json.loads(protocol_path.read_text()) if protocol_path.is_file() else None
                if protocols[dataset] is not None:
                    protocols[dataset]=dict(protocols[dataset],visual_splits=read_splits(dataset,protocols[dataset]))
            protocol=protocols[dataset];role='unknown';inventory=None
            if protocol is not None:
                expected=protocol.get('episodes',{}).get(folder.name)
                if expected is None:raise ValueError('Episode is absent from published protocol')
                for key,raw in [('metadata.json',raw_meta),('frames.jsonl',raw_frames)]:
                    if hashlib.sha256(raw).hexdigest()!=expected['files'][key]:
                        raise ValueError('Evaluation label source changed: '+str(folder/key))
                inventory={r['path']:r for r in expected['rgb']}
                roles=[r for r,names in protocol['visual_splits'].items() if folder.name in names]
                if len(roles)!=1:raise ValueError('Ambiguous evaluation split membership')
                role=roles[0]
            rows=[json.loads(line) for line in raw_frames.splitlines() if line.strip()]
            if len(rows)!=metadata['frame_count'] or [r['frame_idx'] for r in rows]!=list(range(len(rows))):
                raise ValueError('Evaluation frame coverage differs')
            indexed={}
            for row in rows:
                relative=Path(row['rgb_path'])
                if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid evaluation RGB path')
                path=(folder/relative).resolve()
                if path in indexed:raise ValueError('Duplicate evaluation RGB path')
                indexed[path]=row
            cache[folder]=dict(metadata=metadata,rows=indexed,role=role,inventory=inventory,
                label_sha256=hashlib.sha256(raw_frames).hexdigest(),metadata_sha256=hashlib.sha256(raw_meta).hexdigest())
    item=cache[folder]
    if item is None:return None
    row=item['rows'].get(source)
    if row is None:raise ValueError('Detected RGB is absent from its frame labels: '+str(source))
    if item['inventory'] is not None:
        relative=str(source.relative_to(folder));identity=item['inventory'].get(relative)
        if identity is None:raise ValueError('Evaluation RGB is absent from published inventory')
        info=source.stat()
        if [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]!=[identity[k] for k in ('device','inode','size','mtime_ns')]:
            raise ValueError('Evaluation RGB source identity changed: '+str(source))
    boxes=np.asarray(row['group']['bboxes_xywh'],dtype=float).reshape(-1,4)
    width,height=item['metadata']['resolution']
    if (not np.isfinite(boxes).all() or (boxes[:,:2]<0).any() or (boxes[:,2:]<=0).any()
            or (boxes[:,0]+boxes[:,2]>width).any() or (boxes[:,1]+boxes[:,3]>height).any()):
        raise ValueError('Invalid evaluation boxes')
    return dict(episode=folder.name,frame_idx=row['frame_idx'],width=width,height=height,
                boxes=boxes.tolist(),role=item['role'],
                target_ids=row['group'].get('ids',[str(i) for i in range(len(boxes))]))


def receipt_path(output, state, source):
    input_path=Path(state['input']).resolve()
    root=input_path.parent if input_path.is_file() else input_path
    relative=source.relative_to(root)
    if len(relative.parts)>=3 and relative.parts[-2]=='rgb':relative=Path(*relative.parts[:-2])/relative.name
    stem=Path(output)/relative.with_suffix('')
    path=Path(str(stem)+'.json')
    if path.is_symlink() or not path.resolve().is_relative_to(Path(output).resolve()):
        raise ValueError('Invalid per-frame prediction receipt')
    return path


def prediction_records(output, state):
    """Read full-frame receipts even after detections.jsonl becomes error-only."""
    output=Path(output);aggregate=output/'detections.jsonl';index=output/'frame_index.jsonl'
    use_index=bool(state.get('frame_index_sha256'))
    if not use_index:
        with aggregate.open() as stream:
            first=next((json.loads(line) for line in stream if line.strip()),None)
        use_index=first is None or first.get('schema')=='dinov3_detection_errors_v1'
    if use_index:
        if not index.is_file():raise ValueError('Full-frame index missing; rerun detection to rebuild it from existing frame receipts')
        if state.get('frame_index_sha256') and sha256(index)!=state['frame_index_sha256']:
            raise ValueError('Full-frame index checksum differs')
        with index.open() as stream:
            for line in stream:
                entry=json.loads(line);relative=Path(entry['receipt'])
                if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid frame index path')
                path=output/relative
                if path.is_symlink() or not path.resolve().is_relative_to(output.resolve()):raise ValueError('Frame index escapes output')
                raw=path.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('Per-frame prediction receipt changed: '+str(path))
                yield json.loads(raw),entry
    else:
        with aggregate.open() as stream:
            for line in stream:
                if not line.strip():continue
                result=json.loads(line)
                path=receipt_path(output,state,Path(result['identity']['source_rgb']).resolve())
                raw=path.read_bytes()
                if json.loads(raw)!=result:raise ValueError('Aggregate differs from its per-frame receipt')
                yield result,dict(receipt=str(path.relative_to(output)),sha256=hashlib.sha256(raw).hexdigest())


RELAXED_MATCHING = dict(method='iou_or_size_gated_center_v1', iou_threshold=.5,
    center_max_pixels=6., center_max_gt_diagonal_fraction=.25, max_dimension_ratio=2.5,
    assignment='preserve_standard_matches_then_maximum_cardinality_minimum_normalized_distance',
    coordinates='original RGB pixels', labels_used_for_inference=False)


def frame_errors(detections, truth, *, relaxed=False):
    """Preserve standard matches; optionally match remaining boxes by center/size."""
    import torch
    from torchvision.ops import box_iou
    ground=torch.tensor(truth['boxes'],dtype=torch.float32).reshape(-1,4)
    ground[:,2:]+=ground[:,:2]
    order=sorted(range(len(detections)),key=lambda i:-detections[i]['detection_score'])
    xywh=np.asarray([detections[i]['bbox_xyxy'] for i in order],dtype=float).reshape(-1,4)
    xywh[:,2:]-=xywh[:,:2]
    boxes=torch.tensor(xywh,dtype=torch.float32).reshape(-1,4)
    boxes[:,2:]+=boxes[:,:2]
    overlap=box_iou(boxes,ground).numpy();used=set();false_indices=[]
    for i,row in zip(order,overlap):
        candidates=[j for j in range(len(ground)) if j not in used and row[j]>=.5]
        if candidates:used.add(max(candidates,key=lambda j:row[j]))
        else:false_indices.append(i)
    center_matches=[]
    if relaxed and false_indices and len(used)<len(ground):
        from scipy.optimize import linear_sum_assignment
        remaining=[j for j in range(len(ground)) if j not in used]
        predicted=np.asarray([detections[i]['bbox_xyxy'] for i in false_indices],dtype=float)
        target=ground.numpy()[remaining].astype(float)
        psize=predicted[:,2:]-predicted[:,:2];gsize=target[:,2:]-target[:,:2]
        distance=np.linalg.norm((predicted[:,:2]+psize/2)[:,None,:]-(target[:,:2]+gsize/2)[None,:,:],axis=2)
        radius=np.minimum(RELAXED_MATCHING['center_max_pixels'],
            np.linalg.norm(gsize,axis=1)*RELAXED_MATCHING['center_max_gt_diagonal_fraction'])
        ratio=np.maximum(psize[:,None,:]/gsize[None,:,:],gsize[None,:,:]/psize[:,None,:]).max(axis=2)
        valid=(distance<=radius[None,:]) & (ratio<=RELAXED_MATCHING['max_dimension_ratio'])
        # An invalid edge costs more than all valid edges together: maximize
        # match count first, then minimize normalized center distance.
        cost=np.where(valid,distance/np.maximum(radius[None,:],1e-12),min(valid.shape)+1.)
        pi,gi=linear_sum_assignment(cost)
        rescued=set()
        for a,b in zip(pi,gi):
            if not valid[a,b]:continue
            i,j=false_indices[a],remaining[b];rescued.add(i);used.add(j)
            center_matches.append(dict(prediction_index=i,target_index=j,
                target_id=truth['target_ids'][j],distance_pixels=float(distance[a,b]),
                radius_pixels=float(radius[b]),max_dimension_ratio=float(ratio[a,b])))
        false_indices=[i for i in false_indices if i not in rescued]
    missed=[]
    for i,box in enumerate(truth['boxes']):
        if i in used:continue
        x,y,w,h=box
        missed.append(dict(target_index=i,target_id=truth['target_ids'][i],bbox_xywh=box,bbox_xyxy=[x,y,x+w,y+h]))
    return dict(fp=len(false_indices),fn=len(missed),matched_count=len(used),iou_threshold=.5,
        false_positive_detections=[dict(detections[i],prediction_index=i) for i in false_indices],
        missed_ground_truth=missed,center_matches=center_matches,
        matching=dict(RELAXED_MATCHING) if relaxed else dict(method='score_ordered_iou',iou_threshold=.5))


def create_report(output, state):
    output=Path(output);index_tmp=output/'frame_index.jsonl.tmp';errors_tmp=output/'detections.errors.tmp'
    try:
        with index_tmp.open('w') as index,errors_tmp.open('w') as errors:
            report=_create_report(output,state,index,errors)
        report['frame_index_sha256']=sha256(index_tmp)
        report['error_file_sha256']=sha256(errors_tmp)
        index_tmp.replace(output/'frame_index.jsonl')
        errors_tmp.replace(output/'detections.jsonl')
        return report
    finally:
        index_tmp.unlink(missing_ok=True);errors_tmp.unlink(missing_ok=True)


def _create_report(output, state, index_stream, error_stream):
    from .dinov3_training import match_predictions, operating_metrics
    output=Path(output);cache={};protocols={};seen=set();records=[];predictions=[];roles={};sources={}
    count=total=empty=0;scores=[];by_split={}
    threshold=state['identity']['confidence']
    error_frames=error_fp=error_fn=0;relaxed_results={}
    for result,entry in tqdm(prediction_records(output,state),total=state['frames'],desc='Detection report',unit='frame'):
        identity=result['identity'];source=Path(identity['source_rgb']).resolve()
        index_stream.write(json.dumps(entry)+'\n')
        if source in seen:raise ValueError('Duplicate frame in detection aggregate')
        seen.add(source)
        for key,value in state['identity'].items():
            if identity.get(key)!=value:raise ValueError('Mixed detector identity in final report')
        detections=result['detections'];n=len(detections)
        if n!=result['detected_count'] or hashlib.sha256(json.dumps(detections,sort_keys=True).encode()).hexdigest()!=result['detections_sha256']:
            raise ValueError('Prediction content differs from its detection receipt')
        count+=1;total+=n;empty+=n==0
        truth=labels_for(source,cache,protocols)
        role=truth['role'] if truth else 'unlabeled'
        split=by_split.setdefault(role,dict(frames=0,detections=0,zero_detection_frames=0))
        split['frames']+=1;split['detections']+=n;split['zero_detection_frames']+=n==0
        for detection in detections:
            box=np.asarray(detection['bbox_xyxy'],dtype=float)
            score=float(detection['detection_score'])
            if box.shape!=(4,) or not np.isfinite(box).all() or (box[2:]<=box[:2]).any() or not np.isfinite(score) or not threshold<=score<=1:
                raise ValueError('Invalid detection in final report')
            scores.append(score)
            if truth:
                xywh=box.copy();xywh[2:]-=xywh[:2]
                predictions.append(dict(image_id=count,category_id=1,bbox=xywh.tolist(),score=score))
        if truth:
            records.append(dict(id=count,episode_id=truth['episode'],width=truth['width'],height=truth['height'],boxes_xywh=truth['boxes']))
            roles[count]=role
            errors=frame_errors(detections,truth,relaxed=True)
            relaxed_results[count]=errors
            if errors['fp'] or errors['fn']:
                error_frames+=1;error_fp+=errors['fp'];error_fn+=errors['fn']
                error_stream.write(json.dumps(dict(schema='dinov3_detection_errors_v1',identity=identity,
                    episode=truth['episode'],frame_idx=truth['frame_idx'],split=role,errors=errors),ensure_ascii=False)+'\n')
    if count!=state['frames'] or state['completed_frames']!=count:raise ValueError('Final detection coverage is incomplete')
    elapsed=max(0.,state['finished_unix']-state['started_unix'])
    report=dict(schema='dinov3_detection_report_v1',status='complete',frames=count,reused_frames=state['reused_frames'],
        newly_processed_frames=count-state['reused_frames'],total_detections=total,zero_detection_frames=empty,
        frames_with_detections=count-empty,average_detections_per_frame=total/max(count,1),
        score_mean=float(np.mean(scores)) if scores else None,score_min=min(scores) if scores else None,score_max=max(scores) if scores else None,
        processing_elapsed_seconds=elapsed,frames_per_second=count/elapsed if elapsed else None,
        output_directory=str(output),detector=state['identity'],evaluation_frames=len(records),unlabeled_frames=count-len(records),
        metrics=None,relaxed_metrics=None,error_evaluation=dict(RELAXED_MATCHING),
        by_split=by_split,reporter_sha256=source_sha256(__file__),
        metric_code_sha256=source_sha256(Path(__file__).with_name('dinov3_training.py')),
        evaluation_scope='Post-hoc score-ordered one-to-one IoU >= 0.5 matching of confidence-filtered and geometrically deduplicated predictions; no AP or threshold tuning',
        throughput_scope='Includes processing and cached-output verification; excludes GPU-selection waiting and initial input scan',
        labels_used_for_inference=False,counts_are_frame_instances_not_unique_aircraft=True)
    def metrics(items, predictions):
        matches=match_predictions(items,predictions)
        result=operating_metrics(items,predictions,threshold,matches)
        precision,recall=result['precision'],result['recall']
        result['f1']=2*precision*recall/(precision+recall) if precision+recall else 0.
        exact=sum(int(mask.sum())==len(row['boxes_xywh']) and len(mask)==len(row['boxes_xywh']) for row in items for _,mask in [matches[row['id']]])
        result['exact_frames']=exact;result['exact_frame_fraction']=exact/max(len(items),1)
        return result
    def relaxed_metrics(items):
        rows=[relaxed_results[row['id']] for row in items]
        tp=sum(r['matched_count'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
        precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1)
        exact=sum(not(r['fp'] or r['fn']) for r in rows)
        return dict(tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,
            f1=2*tp/max(2*tp+fp+fn,1),exact_frames=exact,exact_frame_fraction=exact/max(len(rows),1),
            center_matched_count=sum(len(r['center_matches']) for r in rows),
            threshold=threshold,matching=dict(RELAXED_MATCHING))
    if records:
        report['metrics']=metrics(records,predictions)
        report['relaxed_metrics']=relaxed_metrics(records)
        for role in by_split:
            selected=[r for r in records if roles[r['id']]==role]
            ids={r['id'] for r in selected}
            if selected:
                by_split[role]['metrics']=metrics(selected,[p for p in predictions if p['image_id'] in ids])
                by_split[role]['relaxed_metrics']=relaxed_metrics(selected)
    for folder,item in cache.items():
        if item is not None:sources[str(folder)]=dict(frames_sha256=item['label_sha256'],metadata_sha256=item['metadata_sha256'])
    report['evaluation_sources']=sources
    if 'temporal_filter' in state:
        report['temporal_filter']=state['temporal_filter']
        if 'single_frame_cache' in state:report['single_frame_cache']=state['single_frame_cache']
        report['evaluation_scope']+='; RGB-only motion-compensated temporal support filtering applied as recorded'
        if state['temporal_filter']['configuration'].get('execution_mode')=='integrated':
            report['throughput_scope']+='; includes integrated temporal association and final output saving'
        else:report['throughput_scope']+='; temporal postprocessing time reported separately'
    report.update(error_frames=error_frames,error_file='detections.jsonl',error_file_scope='relaxed matching: only false-positive/missed labeled frames; no true-positive boxes',
        frame_index='frame_index.jsonl',unclassified_frames=count-len(records))
    if report['relaxed_metrics'] is not None and (error_fp!=report['relaxed_metrics']['fp'] or error_fn!=report['relaxed_metrics']['fn']
            or error_frames!=len(records)-report['relaxed_metrics']['exact_frames']):
        raise ValueError('Error-only export disagrees with full-frame metrics')
    return report


ERROR_COLORS=dict(tp=(30,255,80),fp=(255,60,60),fn=(60,150,255))


def draw_error_image(saved, errors):
    """Draw predictions and missed GT on source RGB only after evaluation."""
    from PIL import Image, ImageDraw
    source=Path(saved['identity']['source_rgb']);raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=saved['identity']['source_rgb_sha256']:
        raise ValueError('Source RGB changed before error visualization: '+str(source))
    with Image.open(io.BytesIO(raw)) as original:image=original.convert('RGB')
    pen=ImageDraw.Draw(image)
    false={d['prediction_index'] for d in errors['false_positive_detections']}
    if len(false)!=errors['fp'] or any(i<0 or i>=len(saved['detections']) for i in false):
        raise ValueError('Invalid false-positive indices for error visualization')
    if len(errors['missed_ground_truth'])!=errors['fn']:
        raise ValueError('Invalid missed-GT count for error visualization')

    def box(coordinates,color,label,width=2,below=False):
        x0,y0,x1,y1=coordinates
        pen.rectangle((x0,y0,x1,y1),outline=color,width=width)
        text_y=max(0,min(image.height-14,y1+3 if below else y0-13))
        pen.text((max(0,x0),text_y),label,fill=color,stroke_width=1,stroke_fill=(0,0,0))

    for index,detection in enumerate(saved['detections']):
        kind='fp' if index in false else 'tp';label=kind.upper()
        box(detection['bbox_xyxy'],ERROR_COLORS[kind],f"{label} UAV: {detection['detection_score']:.2f}")
    for missed in errors['missed_ground_truth']:
        box(missed['bbox_xyxy'],ERROR_COLORS['fn'],f"FN GT {missed['target_id']}",width=3,below=True)
    x=6
    for kind,label in [('tp','TP detection'),('fp','FP false positive'),('fn','FN GT missed')]:
        bounds=pen.textbbox((x,6),label)
        if bounds[2]>=image.width:
            # Small images still carry per-box labels; avoid covering targets.
            break
        pen.rectangle((x-2,4,bounds[2]+2,bounds[3]+2),fill=(0,0,0))
        pen.text((x,6),label,fill=ERROR_COLORS[kind])
        x=bounds[2]+16
    return image


def prune_empty_error_dirs(destination):
    removed = 0
    for root, directories, _ in os.walk(destination, topdown=False, followlinks=False):
        for name in directories:
            directory = Path(root) / name
            if directory.is_symlink():
                continue
            try:
                directory.rmdir()
            except OSError as error:
                if error.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT):
                    raise
            else:
                removed += 1
    return removed


def export_error_images(output, state, report):
    """Render TP/FP/FN error views; keep original detection images intact."""
    output=Path(output).resolve();destination=output.with_name(output.name+'_errors')
    manifest_path=destination/'manifest.json';error_file=output/'detections.jsonl'
    if destination.is_symlink() or manifest_path.is_symlink():raise ValueError('Unexpected error-image symbolic link')
    if sha256(error_file)!=report['error_file_sha256']:raise ValueError('Error-only export changed before image collection')
    previous=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if previous and (previous.get('schema')!='dinov3_error_images_v1' or result_path(previous.get('source_output',''))!=output):
        raise ValueError('Error-image directory belongs to another run')

    def target_path(relative):
        relative=Path(relative)
        if relative.is_absolute() or '..' in relative.parts or relative.suffix!='.png':
            raise ValueError('Invalid error-image path')
        target=destination/relative
        if any(p.is_symlink() for p in (target,*target.parents)):
            raise ValueError('Unexpected error-image symbolic link')
        return target

    renderer=dict(method='tp_fp_fn_without_identity_v2',source='original RGB',matching=report.get('error_evaluation'),
        colors={k:list(v) for k,v in ERROR_COLORS.items()},renderer_sha256=source_sha256(__file__))
    previous_images={entry['path']:entry for entry in previous.get('images',[])}
    images=[];jobs=[];seen=set()
    for line in error_file.read_text().splitlines():
        if not line.strip():continue
        row=json.loads(line);errors=row['errors']
        if row.get('schema')!='dinov3_detection_errors_v1' or not (errors['fp'] or errors['fn']):
            raise ValueError('Expected an error-only detection record')
        receipt=receipt_path(output,state,Path(row['identity']['source_rgb']).resolve())
        raw=receipt.read_bytes();saved=json.loads(raw);picture=receipt.with_suffix('.png')
        if saved['identity']!=row['identity'] or picture.is_symlink() or sha256(picture)!=saved['image_sha256']:
            raise ValueError('Error-frame visualization differs from its receipt: '+str(picture))
        relative=str(picture.relative_to(output))
        if relative in seen:raise ValueError('Duplicate error-frame visualization')
        seen.add(relative);target_path(relative)
        render_key=hashlib.sha256(json.dumps(dict(renderer=renderer,receipt_sha256=hashlib.sha256(raw).hexdigest(),
            errors=errors),sort_keys=True).encode()).hexdigest()
        entry=dict(path=relative,render_key=render_key,source_visualization_sha256=saved['image_sha256'],
            fp=errors['fp'],fn=errors['fn'])
        images.append(entry);jobs.append((saved,errors))
    if len(images)!=report['error_frames']:raise ValueError('Error-image count differs from report')
    obsolete=[]
    for entry in previous.get('images',[]):
        if entry['path'] not in seen:
            target=target_path(entry['path'])
            if target.exists():
                if sha256(target)!=entry['sha256']:raise ValueError('Previous error-frame copy changed: '+str(target))
                obsolete.append(target)
    destination.mkdir(parents=True,exist_ok=True)
    rendered=reused=0
    for entry,(saved,errors) in tqdm(zip(images,jobs),total=len(images),desc='Render error images',unit='frame'):
        target=target_path(entry['path'])
        old=previous_images.get(entry['path'],{});existing_hash=sha256(target) if target.exists() else None
        if old.get('render_key')==entry['render_key'] and existing_hash==old.get('sha256') and existing_hash is not None:
            entry['sha256']=existing_hash;reused+=1;continue
        image=draw_error_image(saved,errors)
        try:
            buffer=io.BytesIO();image.save(buffer,format='PNG',compress_level=1);raw=buffer.getvalue()
        finally:image.close()
        entry['sha256']=hashlib.sha256(raw).hexdigest()
        if existing_hash==entry['sha256']:reused+=1;continue
        if existing_hash is not None and existing_hash!=old.get('sha256'):
            raise ValueError('Existing error image differs from its manifest: '+str(target))
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.tmp')
        if temporary.is_symlink():raise ValueError('Unexpected temporary image symbolic link')
        try:
            temporary.write_bytes(raw)
            if sha256(temporary)!=entry['sha256']:raise ValueError('Error-frame copy checksum differs')
            temporary.replace(target);rendered+=1
        finally:temporary.unlink(missing_ok=True)
    manifest=dict(schema='dinov3_error_images_v1',source_output=str(output),
        error_file_sha256=report['error_file_sha256'],frames=len(images),visualization=renderer,images=images)
    for target in obsolete:target.unlink()
    prune_empty_error_dirs(destination)
    temporary=manifest_path.with_name('manifest.json.tmp')
    if temporary.is_symlink():raise ValueError('Unexpected temporary manifest symbolic link')
    try:
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        temporary.replace(manifest_path)
    finally:temporary.unlink(missing_ok=True)
    return dict(directory=str(destination),frames=len(images),copied=rendered,rendered=rendered,reused=reused,
        visualization=renderer,manifest=str(manifest_path),original_images_retained=True)


def text_report(report):
    lines=['', 'DINOv3 检测结果汇报',
        f"处理帧数：{report['frames']}（新处理 {report['newly_processed_frames']}，复用 {report['reused_frames']}）",
        f"检测框总数（逐帧累计）：{report['total_detections']}；平均每帧 {report['average_detections_per_frame']:.2f}",
        f"无检测帧数：{report['zero_detection_frames']}",
        f"处理阶段耗时：{report['processing_elapsed_seconds']:.1f} 秒；平均 {report['frames_per_second'] or 0:.2f} 帧/秒",
        f"评价覆盖：{report['evaluation_frames']}/{report['frames']} 帧；IoU门限 0.50，检测阈值 {report['detector']['confidence']:.3f}"]
    def quality(label,m):
        return (f"{label}：TP={m['tp']}，误检FP={m['fp']}，漏检FN={m['fn']}；"
                f"精确率={m['precision']:.2%}，召回率={m['recall']:.2%}，F1={m['f1']:.2%}；"
                f"无误检且无漏检帧比例={m['exact_frame_fraction']:.2%}")
    if report['metrics'] is None:lines.append('没有可用真值标签，仅汇报数量，不能计算检测准确性。')
    else:
        lines.append(quality('标准 IoU≥0.5（全部有标签帧）',report['metrics']))
        if report.get('relaxed_metrics') is not None:
            lines.append(quality('宽松中心匹配（错误文件和可视化采用此口径）',report['relaxed_metrics']))
            rule=report['error_evaluation']
            lines.append(f"补充匹配：中心距离≤min({rule['center_max_pixels']:g}像素, GT对角线×{rule['center_max_gt_diagonal_fraction']:g})，宽高各自比例≤{rule['max_dimension_ratio']:g}；优先保留标准匹配，一对一。")
            lines.append(f"额外匹配 {report['relaxed_metrics']['center_matched_count']} 对框；只改变评价口径，预测框未修改。")
        for role,part in report['by_split'].items():
            if 'metrics' in part:lines.append(quality(role+' 标准',part['metrics']))
            if 'relaxed_metrics' in part:lines.append(quality(role+' 宽松',part['relaxed_metrics']))
        lines.append('总指标可能包含训练集；判断泛化请单独查看验证集 validation。这些是当前阈值/去重后的指标，不是 mAP。')
    lines.append(f"有误检/漏检的帧：{report['error_frames']}；detections.jsonl仅保存这些帧的错误框。")
    if 'temporal_filter' in report:
        temporal=report['temporal_filter'];config=temporal['configuration']
        mode='检测中' if config.get('execution_mode')=='integrated' else '后处理'
        lines.append(f"时序过滤（{'启用' if config['enabled'] else '关闭/恢复单帧'}）："
            f"{temporal['input_detections']} → {temporal['kept_detections']} 个框，"
            f"过滤 {temporal['removed_detections']} 个；{mode}关联累计耗时 {temporal['elapsed_seconds']:.1f} 秒。")
        if config.get('association_direction')=='past_only':
            lines.append('当前帧仅与历史帧关联，判断完成即提交保存。已有目标全部匹配且当前新增框时，新增目标连续两帧匹配后确认。已有目标未匹配齐时保守保留。')
        else:
            lines.append('前后帧关联使用RGB运动补偿及框位置/尺寸；保留首尾和运动估计不可靠的帧，不用GT筛选预测。')
    if 'error_visualizations' in report:
        images=report['error_visualizations']
        lines.append(f"误检/漏检图片：{images['frames']} 张（生成/更新 {images.get('rendered',images['copied'])}，复用 {images['reused']}）；原图保留。")
        if 'visualization' in images:lines.append('框颜色：绿色 TP 检测正确；红色 FP 误检；蓝色 FN GT 漏检真值框。')
        lines.append('误检/漏检图片目录：'+images['directory'])
    lines.append('结果目录：'+report['output_directory'])
    lines.append('详细汇报：detection_report.json / detection_report.txt')
    return '\n'.join(lines)+'\n'
