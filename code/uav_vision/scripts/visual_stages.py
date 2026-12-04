"""Read-only completion checks for the stages before visual depth processing."""
import json
import pickle
from pathlib import Path
import torch
from tqdm import tqdm
from ..layout import PACKAGE,source_sha256,result_path
from .dinov3_detector import ARCHITECTURE,sha256
from .dinov3_inference import exclusion_metadata
from .detection_report import prediction_records
from .features import digest,inventory,atomic_json
from .online_detection import stream_configuration


class VerifiedHashes:
    """Reuse a verified digest only while inode/size/mtime/ctime all stay equal."""
    def __init__(self,path,save):
        self.path=Path(path);self.save=save;self.values={}
        if self.path.is_file():
            try:
                saved=json.loads(self.path.read_text())
                if saved.get('schema')=='verified_file_identity_v1':self.values=saved['files']
            except (ValueError,KeyError):pass

    @staticmethod
    def identity(path):
        s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

    def __call__(self,path):
        path=Path(path).resolve();key=str(path);identity=self.identity(path);old=self.values.get(key)
        if old and old['identity']==identity:return old['sha256']
        checksum=sha256(path)
        if self.identity(path)!=identity:raise RuntimeError('File changed during validation: '+key)
        self.values[key]=dict(identity=identity,sha256=checksum)
        return checksum

    def commit(self):
        if self.save:atomic_json(self.path,dict(schema='verified_file_identity_v1',files=self.values))


def detector_status(weights,data_config=None,training_config=None):
    weights=result_path(weights)
    if not weights.is_file():return dict(status='pending',reason='缺少检测器权重',weights=str(weights))
    try:
        saved=torch.load(weights,map_location='cpu',weights_only=False)
        if saved.get('architecture')!=ARCHITECTURE or saved.get('steps',0)<1 or not saved.get('model') or 'config' not in saved:
            return dict(status='pending',reason='检测器权重不是完整训练产物',weights=str(weights))
    except (OSError,RuntimeError,EOFError,ValueError,pickle.UnpicklingError) as error:
        return dict(status='pending',reason='检测器权重无法读取: '+str(error),weights=str(weights))
    from .partitions import manifest_path,identity
    effective=data_config or saved['config']
    root=effective.get('data_root')
    if root is None and weights.is_relative_to(PACKAGE.parents[1]/'results/uav_vision/detection'):
        effective=dict(data_root=str(PACKAGE.parents[1]/'data'));root=effective['data_root']
    if root and manifest_path(root,effective) is not None:
        if saved.get('training_partition_sha256')!=identity(root,effective):
            return dict(status='pending',reason='检测器按旧数据划分训练，需按前800/后200重新训练',weights=str(weights))
    if training_config is not None and weights.parent==result_path(training_config['output']):
        marker=weights.parent/'training_status.json'
        state=json.loads(marker.read_text()) if marker.is_file() else {}
        if state.get('status')!='complete' or int(saved['config'].get('epochs',int(saved.get('epoch',-1))+1))<int(training_config['epochs']):
            ids=saved['config'].get('gpus',[])
            return dict(status='pending',reason='检测器训练未完成，从最近完整轮次继续',weights=str(weights),
                checkpoint_available=True,world_size=len(ids) if isinstance(ids,list) else None,
                completed_epochs=int(saved.get('epoch',-1))+1)
    return dict(status='complete',weights=str(weights.resolve()),weights_sha256=sha256(weights))


def _temporal_matches(actual):
    expected=stream_configuration(True)
    if actual==expected:return True
    # Earlier receipts predate shared ROI serialization; filtering/tracking math
    # was unchanged. The exception is tied to exact current source hashes.
    proof=PACKAGE/'configs/detection_receipt_migration.json'
    if not proof.is_file():return False
    proof=json.loads(proof.read_text())
    if any(sha256(PACKAGE/'scripts'/n)!=h for n,h in proof['current_sources'].items()):return False
    if actual!=proof['previous_configuration']:return False
    def settings(value):
        if isinstance(value,dict):return {k:settings(v) for k,v in value.items() if not k.endswith('sha256')}
        return value
    return settings(actual)==settings(expected)


def detection_status(config,output,weights_sha=None,progress=True,save_checks=False):
    output=result_path(output);summary=output/'summary.json'
    verified=VerifiedHashes(output/'.verified_files.json',save_checks)
    pending=lambda reason:dict(status='pending',reason=reason,output=str(output))
    if not summary.is_file():return pending('缺少检测完成清单')
    state=json.loads(summary.read_text())
    if state.get('status')!='complete' or state.get('report_status')!='complete':return pending('检测或结果汇总尚未完成')
    expected=dict(weights_sha256=weights_sha or sha256(config['detector_weights']),confidence=float(config['confidence']),
        duplicate_filter=exclusion_metadata(),implementation={n:source_sha256(PACKAGE/'scripts'/n) for n in ('dinov3_inference.py','dinov3_detector.py','vision.py')})
    if state.get('identity')!=expected:return pending('检测权重、阈值或单帧处理版本已变化')
    if state.get('identity_owner')!='association' or not _temporal_matches(state.get('temporal_filter',{}).get('configuration')):
        return pending('时序过滤/无 ID 可视化配置未完成或已变化')
    root=Path(config['data_root']).resolve()
    if Path(state['input']).resolve()!=root:return pending('检测输入数据集不匹配')
    protocol=json.loads((root/'protocol.json').read_text())
    published={str((root/name/row['path']).resolve()):row for name,ep in protocol['episodes'].items() for row in ep['rgb']}
    if state.get('frames')!=len(published) or state.get('completed_frames')!=len(published):return pending('RGB 覆盖不完整')
    seen=set()
    try:
        for row,entry in tqdm(prediction_records(output,state),total=len(published),desc='Checking RGB detections',unit='frame',disable=not progress,dynamic_ncols=True):
            identity=row['identity'];source=Path(identity['source_rgb']).resolve();key=str(source)
            if key in seen or key not in published:return pending('检测帧重复或不属于当前数据集')
            seen.add(key);rgb=published[key];info=source.stat()
            if [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]!=[rgb[k] for k in ('device','inode','size','mtime_ns')]:
                raise RuntimeError('Published RGB changed: '+key)
            if any(identity.get(k)!=v for k,v in expected.items()) or identity['source_rgb_sha256']!=verified(source):return pending('逐帧输入身份不匹配')
            if digest(row['detections'])!=row['detections_sha256'] or len(row['detections'])!=row['detected_count']:return pending('检测框校验失败')
            if digest(row.get('single_frame_detections',[]))!=row.get('single_frame_detections_sha256'):return pending('单帧检测缓存不完整')
            if any('track_uid' in r for r in row['detections']):return pending('旧二维 ID 尚未清理')
            if row['temporal_filter']['configuration']!=state['temporal_filter']['configuration']:return pending('存在不一致的时序处理版本')
            image=output/Path(entry['receipt']).with_suffix('.png')
            if not image.is_file() or verified(image)!=row['image_sha256']:return pending('检测可视化缺失或校验失败')
        if seen!=set(published):return pending('检测结果未覆盖全部 RGB')
        report=output/'detection_report.json'
        if not report.is_file():return pending('检测评估报告缺失')
        errors=state.get('error_visualizations')
        if not errors:return pending('错误可视化未完成')
        folder=result_path(errors['directory']);manifest=json.loads((folder/'manifest.json').read_text())
        if manifest['error_file_sha256']!=sha256(output/'detections.jsonl'):return pending('错误可视化与检测结果不一致')
        if manifest['frames']!=len(manifest['images']):return pending('错误图片清单不完整')
        for item in manifest['images']:
            relative=Path(item['path'])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid error image path')
            image=folder/relative
            if not image.is_file() or verified(image)!=item['sha256']:return pending('错误可视化缺失或校验失败')
    except (FileNotFoundError,KeyError,json.JSONDecodeError,ValueError) as error:
        return pending('检测产物未通过完整性校验: '+str(error))
    verified.commit()
    return dict(status='complete',output=str(output),frames=len(seen),reason='检测、时序过滤、报告和无 ID 可视化已完整')


def feature_status(config,progress=True):
    output=result_path(config['output']);run_path=output/'run_config.json'
    if not run_path.is_file():return dict(status='pending',reason='尚未建立冻结特征缓存')
    run=json.loads(run_path.read_text());_,protocol,splits,binding=inventory(config)
    if digest(binding)!=run['feature_fingerprint']:raise ValueError('Frozen feature source/config changed; use a new baseline output')
    cache=output/'features'/run['feature_fingerprint'][:16]
    manifest=cache/'manifest.json'
    if not manifest.is_file():return dict(status='pending',reason='冻结特征清单缺失')
    try:valid=digest(json.loads(manifest.read_text())['binding'])==run['feature_fingerprint']
    except (KeyError,ValueError):valid=False
    if not valid:return dict(status='pending',reason='冻结特征清单损坏')
    names=[n for part in splits.values() for n in part]
    for name in tqdm(names,desc='Checking frozen ROI cache',unit='episode',disable=not progress,dynamic_ncols=True):
        path=cache/f'{name}.pt';receipt=path.with_suffix('.json')
        if not path.is_file() or not receipt.is_file():return dict(status='pending',reason='冻结特征缓存缺失: '+name)
        try:record=json.loads(receipt.read_text())
        except ValueError:return dict(status='pending',reason='冻结特征收据损坏: '+name)
        if record.get('fingerprint')!=run['feature_fingerprint'] or record.get('sha256')!=sha256(path):return dict(status='pending',reason='冻结特征缓存校验失败: '+name)
    return dict(status='complete',episodes=len(names),output=str(cache))
