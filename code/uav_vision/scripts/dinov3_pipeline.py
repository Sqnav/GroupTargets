"""Integrated sequence-detection entrypoint, cached-output helpers and reporting."""
from functools import partial
import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from . import dinov3_inference as base

WRITE = base._write


def execution():
    return dict(adapter='online_sequence_detection_v1' if os.environ.get('CGT_DINO_INTEGRATED')=='1' else 'prefetch_and_background_png_v1',adapter_sha256=base.sha256(__file__),
        io_workers=int(os.environ.get('CGT_DINO_IO_WORKERS','4')),
        prefetch=int(os.environ.get('CGT_DINO_PREFETCH','4')),
        png_compress_level=int(os.environ.get('CGT_DINO_PNG_LEVEL','1')),inference_batch_size=1,
        physical_gpus=os.environ.get('CGT_SELECTED_GPUS'),gpu_uuids=os.environ.get('CGT_SELECTED_GPU_UUIDS'))


def load(job, binding):
    source,stem=map(Path,job)
    if any(p.is_symlink() for p in (stem.parent,*stem.parent.parents)):
        raise ValueError('Unexpected output directory symbolic link')
    raw=source.read_bytes()
    identity=dict(binding,source_rgb_sha256=hashlib.sha256(raw).hexdigest(),source_rgb=str(source))
    picture=Path(str(stem)+'.png');receipt=Path(str(stem)+'.json')
    if picture.is_symlink() or receipt.is_symlink():raise ValueError('Unexpected output symbolic link')
    old=json.loads(receipt.read_text()) if receipt.exists() else None
    if old is not None:
        if (old.get('identity')==identity and picture.is_file() and base.sha256(picture)==old.get('image_sha256')
                and old.get('detected_count')==len(old['detections'])
                and hashlib.sha256(json.dumps(old['detections'],sort_keys=True).encode()).hexdigest()==old.get('detections_sha256')):
            return None
    with Image.open(io.BytesIO(raw)) as image:rgb=np.asarray(image.convert('RGB'))
    return picture,receipt,identity,rgb


def save(item, rows, settings):
    picture,receipt,identity,rgb=item
    picture.parent.mkdir(parents=True,exist_ok=True)
    temporary=picture.with_name(picture.name+f'.{os.getpid()}.tmp')
    try:
        base.draw(rgb,rows).save(temporary,format='PNG',compress_level=settings['png_compress_level'])
        temporary.replace(picture)
    finally:temporary.unlink(missing_ok=True)
    WRITE(receipt,dict(identity=identity,detected_count=len(rows),detections=rows,
        detections_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
        image_sha256=base.sha256(picture),execution=settings))


def write_summary(path, value, *, preserve_execution=False, export_errors=False, temporal_options=None):
    if Path(path).name=='summary.json':
        if value.get('temporal_association'):
            value = dict(value, tracking=False, identity_owner='association')
        value=dict(value) if preserve_execution else dict(value,execution=execution())
        if Path(path).exists() and 'single_frame_cache' not in value:
            previous=json.loads(Path(path).read_text())
            if previous.get('identity')==value.get('identity') and previous.get('input')==value.get('input'):
                if 'single_frame_cache' in previous:value['single_frame_cache']=previous['single_frame_cache']
        if value.get('status')=='complete':
            from .detection_report import create_report, export_error_images, text_report
            output=Path(path).parent
            try:
                if temporal_options is not None:
                    from .temporal_filter import apply_temporal
                    print('单帧检测已完成，正在进行 RGB 运动补偿和前后帧一致性过滤…',flush=True)
                    if value.get('processing_stage') not in ('temporal','report'):
                        value['processing_stage']='prepare_temporal'
                    value['detection_outputs_complete']=True
                    WRITE(path,dict(value,status='postprocessing'))
                    apply_temporal(output,value,**temporal_options)
                print('检测已完成，正在汇总结果并进行事后标签评价…',flush=True)
                report=create_report(output,value)
                if export_errors:
                    report['error_visualizations']=export_error_images(output,value,report)
                WRITE(output/'detection_report.json',report)
                text=text_report(report)
                temporary=output/'detection_report.txt.tmp'
                temporary.write_text(text);temporary.replace(output/'detection_report.txt')
                value.update(report_status='complete',detection_report=str(output/'detection_report.json'),
                    frame_index_sha256=report['frame_index_sha256'],
                    detections_jsonl_scope='error_frames_only',error_frames=report['error_frames'],
                    detection_statistics={k:report[k] for k in ('total_detections','zero_detection_frames','evaluation_frames')},
                    detection_metrics=report['metrics'],relaxed_detection_metrics=report['relaxed_metrics'],
                    error_evaluation=report['error_evaluation'])
                if export_errors:value['error_visualizations']=report['error_visualizations']
                value['processing_stage']='complete'
                value.pop('report_error',None);value.pop('error',None)
                print(text,flush=True)
            except Exception as error:
                WRITE(path,dict(value,status='failed',detection_outputs_complete=True,report_status='failed',report_error=str(error)))
                raise
    WRITE(path,value)


def main(argv=None):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--io-workers',type=int,default=4)
    parser.add_argument('--prefetch',type=int,default=4)
    parser.add_argument('--png-compress-level',type=int,default=1)
    parser.add_argument('--report-only',action='store_true',help='Report a completed run without GPU or repeated inference')
    parser.add_argument('--temporal-only',action='store_true',help='Apply temporal filtering to saved detections without GPU')
    parser.add_argument('--temporal-filter',dest='temporal_filter',action='store_true',default=True)
    parser.add_argument('--no-temporal-filter',dest='temporal_filter',action='store_false',help='Restore single-frame predictions from their cache')
    parser.add_argument('--temporal-workers',type=int,default=8)
    parser.add_argument('--export-error-images',action='store_true',help='Render green TP, red FP and blue missed-GT boxes in a sibling <output>_errors directory')
    parser.add_argument('--confidence',type=float,default=base.DEFAULT_CONFIDENCE)
    options,remaining=parser.parse_known_args(argv)
    if not 1<=options.io_workers<=16 or not 1<=options.prefetch<=32 or not 0<=options.png_compress_level<=9:
        parser.error('Invalid I/O workers, prefetch or PNG compression')
    if not 0<=options.confidence<=1:parser.error('Confidence must be in [0,1]')
    if not 1<=options.temporal_workers<=32:parser.error('Temporal workers must be between 1 and 32')
    if options.report_only and options.temporal_only:parser.error('Choose either --report-only or --temporal-only')
    temporal_options=dict(enabled=options.temporal_filter,workers=options.temporal_workers)
    os.environ.update(CGT_DINO_IO_WORKERS=str(options.io_workers),CGT_DINO_PREFETCH=str(options.prefetch),CGT_DINO_PNG_LEVEL=str(options.png_compress_level))
    if options.report_only or options.temporal_only:
        import fcntl
        output_parser=argparse.ArgumentParser(description='Summarize a completed detection run')
        output_parser.add_argument('--output',type=Path,default=base.DEFAULT_OUTPUT)
        output=output_parser.parse_args(remaining).output.resolve()
        if not output.is_dir():output_parser.error('Detection output directory does not exist')
        with (output/'.detection.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:output_parser.error('Detection is still running; wait until it completes')
            summary=output/'summary.json'
            value=json.loads(summary.read_text())
            recoverable=(options.temporal_only and value.get('detection_outputs_complete') and
                (value.get('processing_stage')=='prepare_temporal' or
                 (value.get('single_frame_cache') and value.get('processing_stage') in ('temporal','report'))))
            if value.get('status')!='complete' and not recoverable:output_parser.error('A complete detection run is required')
            if options.temporal_only and value['identity']['confidence']!=options.confidence:
                output_parser.error('Saved confidence differs; run full detection with the desired confidence first')
            value['status']='complete'
            write_summary(summary,value,preserve_execution=True,export_errors=options.export_error_images,
                temporal_options=temporal_options if options.temporal_only else None)
        return 0
    from .online_detection import worker as online_worker
    os.environ.update(CGT_DINO_INTEGRATED='1',CGT_DINO_TEMPORAL_ENABLED='1' if options.temporal_filter else '0')
    base._worker=online_worker
    base._write=partial(write_summary,export_errors=options.export_error_images)
    return base.main(remaining+['--confidence',str(options.confidence)])


if __name__=='__main__':raise SystemExit(main())
