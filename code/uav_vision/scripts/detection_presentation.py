"""CPU-only migration of cached detection pictures to the no-ID contract."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
from .features import atomic_json,digest
from .dinov3_detector import sha256
from . import dinov3_inference as base
from .online_detection import stream_configuration


def without_identity_settings(value):
    if isinstance(value,dict):
        return {k:without_identity_settings(v) for k,v in value.items() if k!='tracking' and not k.endswith('sha256')}
    return value


def refresh_cached_detection(config,output,workers=16):
    """Return False if actual detector/filter recomputation is needed."""
    from .dinov3_pipeline import write_summary
    from ..layout import source_sha256,PACKAGE
    output=Path(output);summary=output/'summary.json'
    if not summary.exists():return False
    journal=output/'.presentation.json'
    if journal.exists():
        recover=json.loads(journal.read_text());index=output/'frame_index.jsonl';tmp=index.with_suffix('.jsonl.tmp')
        tmp.write_text(recover['index']);tmp.replace(index);atomic_json(summary,recover['state']);journal.unlink()
    state=json.loads(summary.read_text());expected=stream_configuration(True)
    identity=dict(weights_sha256=sha256(config['detector_weights']),confidence=float(config['confidence']),
        duplicate_filter=base.exclusion_metadata(),implementation={n:source_sha256(PACKAGE/'scripts'/n) for n in ('dinov3_inference.py','dinov3_detector.py','vision.py')})
    old=state.get('temporal_filter',{}).get('configuration',{})
    if state.get('identity')!=identity or Path(state['input']).resolve()!=Path(config['data_root']).resolve():return False
    if without_identity_settings(old)!=without_identity_settings(expected):return False
    with (output/'.detection.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def render(item):
            row,entry=item;receipt=output/entry['receipt'];picture=receipt.with_suffix('.png')
            if digest(row['detections'])!=row['detections_sha256']:raise ValueError('Detection cache changed')
            rows=[{k:v for k,v in d.items() if not k.startswith('track_') and k!='association'} for d in row['detections']]
            if row.get('render_contract')=='detection_without_identity_v1' and picture.is_file() and sha256(picture)==row['image_sha256']:return
            source=Path(row['identity']['source_rgb'])
            if sha256(source)!=row['identity']['source_rgb_sha256']:raise ValueError('RGB source changed')
            with Image.open(source) as image:rgb=np.array(image.convert('RGB'))
            tmp=picture.with_suffix('.png.tmp')
            with base.draw(rgb,rows) as image:image.save(tmp,format='PNG',compress_level=1)
            tmp.replace(picture)
            metadata=dict(row['temporal_filter'],configuration=expected,tracking_detections_sha256=digest(rows))
            metadata['input_key']=digest(dict(previous_key=metadata['input_key'],presentation='no_identity_v1'))
            row.update(detections=rows,detections_sha256=digest(rows),image_sha256=sha256(picture),temporal_filter=metadata,
                tracking=dict(enabled=False,identity_owner='association'),render_contract='detection_without_identity_v1',render_migration_parent_sha256=entry['sha256'])
            atomic_json(receipt,row)
        # Small batches bound memory and preserve deterministic source receipts.
        index=output/'frame_index.jsonl'
        if sha256(index)!=state['frame_index_sha256']:raise ValueError('Detection frame index changed')
        entries=[json.loads(line) for line in index.read_text().splitlines()]
        if len(entries)!=state['frames'] or state.get('completed_frames')!=state['frames']:return False
        def records_iter():
            for entry in entries:
                relative=Path(entry['receipt'])
                if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe receipt path')
                receipt=output/relative;row=json.loads(receipt.read_text())
                if sha256(receipt)!=entry['sha256'] and (row.get('render_contract')!='detection_without_identity_v1' or row.get('render_migration_parent_sha256')!=entry['sha256']):raise ValueError('Detection receipt changed')
                if any(row['identity'].get(k)!=v for k,v in identity.items()):raise ValueError('Mixed detector identity')
                if digest(row['single_frame_detections'])!=row['single_frame_detections_sha256']:raise ValueError('Raw detections changed')
                yield row,entry
        records=iter(records_iter())
        from itertools import islice
        with ThreadPoolExecutor(max_workers=workers) as pool,tqdm(total=state['frames'],desc='Detection images without ID',unit='frame') as progress:
            while batch:=list(islice(records,workers*2)):
                list(pool.map(render,batch));progress.update(len(batch))
        for entry in entries:entry['sha256']=sha256(output/entry['receipt'])
        index_text=''.join(json.dumps(entry)+'\n' for entry in entries)
        import hashlib
        state.update(tracking=False,identity_owner='association',frame_index_sha256=hashlib.sha256(index_text.encode()).hexdigest(),report_status='pending')
        state['temporal_filter']['configuration']=expected
        atomic_json(journal,dict(index=index_text,state=state))
        tmp=index.with_suffix('.jsonl.tmp');tmp.write_text(index_text);tmp.replace(index)
        atomic_json(summary,state);journal.unlink()
        write_summary(summary,state,preserve_execution=True,export_errors=True)
    return True
