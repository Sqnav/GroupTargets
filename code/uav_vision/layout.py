"""Canonical visual-side locations and exact, audited source-move compatibility.

Old result files are immutable inputs, not filesystem aliases. New outputs use
results/uav_vision. Only an exact source hash pair may reuse an older fingerprint.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from results_layout import result_path, result_references

PACKAGE=Path(__file__).resolve().parent
PROJECT=PACKAGE.parents[1]
RESULTS=PROJECT/'results/uav_vision'
LEGACY_RESULTS=RESULTS/'history/radar_vision_localization'
DETECTION_RESULTS=RESULTS/'detection'
ASSOCIATION_RESULTS=RESULTS/'association'
ID_MAPPING_ROOT=ASSOCIATION_RESULTS/'target_id_mapping'
DETECTION_OUTPUT=DETECTION_RESULTS/'dinov3_rgb'


def training_config_identity(config):
    """Keep training signatures stable across the audited weight-directory move."""
    config=dict(config)
    if 'detector_weights' in config:
        path=result_path(config['detector_weights'])
        training=DETECTION_RESULTS/'training'
        if path.is_relative_to(training):
            config['detector_weights']=str(PROJECT/'weights/uav_detection/outputs/training'/path.relative_to(training))
    return config


def baseline_path(project=PROJECT):
    project=Path(project);new=project/'results/uav_vision/localization/training'
    pending=project/'results/uav_vision/visual_depth'
    if pending.exists() and not new.exists():return pending
    old=project/'results/uav_vision/history/radar_vision_localization/visual_depth'
    return old if not new.exists() and old.exists() else new


def phase_path(project,fingerprint):
    project=Path(project);root=project/'results/uav_vision/localization/validation_oof_cache'
    new=result_path(root/fingerprint[:16],project)
    if new.exists():return new
    pending=project/'results/uav_vision/phase15'/fingerprint[:16]
    if pending.exists():return pending
    old=result_path(project/'results/radar_vision_localization/phase15'/fingerprint[:16],project)
    if old.exists():return old
    for manifest in sorted(root.glob('*/manifest.json')):
        if json.loads(manifest.read_text()).get('run_fingerprint')==fingerprint:return manifest.parent
    numbers=[int(p.name[11:]) for p in root.glob('validation_*') if p.is_dir() and p.name[11:].isdigit()]
    return root/f'validation_{max(numbers,default=0)+1:06d}'


def organize_work_cache(project=PROJECT):
    """Move idle legacy working runs atomically; never touch an active run.

    The workflow calls this while holding its coordinator lock. Completed
    manifests and checkpoint bytes remain unchanged, so their hashes still hold.
    """
    import fcntl
    root=Path(project)/'results/uav_vision'
    legacy=root/'phase15'
    if not legacy.is_dir():return
    for run in sorted(legacy.iterdir()):
        if not run.is_dir():continue
        with (run/'.phase15.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                print('[layout] 工作缓存正在写入，完成后的下次启动再整理：'+str(run),flush=True)
                continue
            target=root/'localization/validation_oof_cache'/run.name
            if target.exists():raise RuntimeError('工作缓存目标已存在，保留两侧数据：'+str(target))
            target.parent.mkdir(parents=True,exist_ok=True)
            run.rename(target)
            print('[layout] 验收与 OOF 工作缓存已归入：'+str(target),flush=True)
    if not any(legacy.iterdir()):legacy.rmdir()


def detection_input():
    old=result_path(PROJECT/'results/uav_detection/dinov3_rgb')
    return old if not DETECTION_OUTPUT.exists() and old.exists() else DETECTION_OUTPUT


@lru_cache(maxsize=4)
def _migration_snapshot(path,version):
    return json.loads(path.read_text())['files']


def _migration():
    # Workflows can remain alive while a storage-only source migration is
    # published. Refresh its exact hash pairs instead of retaining stale ones.
    path=PACKAGE/'configs/source_migration.json'
    if not path.is_file():return {}
    stat=path.stat()
    return _migration_snapshot(path,(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))


_migration.cache_clear=_migration_snapshot.cache_clear


def _source(path):
    path=Path(path).resolve();actual=hashlib.sha256(path.read_bytes()).hexdigest()
    try:relative=str(path.relative_to(PACKAGE))
    except ValueError:return actual,None
    entry=_migration().get(relative)
    return actual,entry if entry and entry['current_sha']==actual else None


def source_sha256(path):
    actual,entry=_source(path)
    return entry['previous_sha'] if entry else actual


def export_source_sha(path):
    """Exact storage/recovery-only revisions may retain an export's identity."""
    actual,entry=_source(path)
    return entry.get('export_sha',actual) if entry else actual


def source_name(path,project=PROJECT):
    """Historical manifest keys remain stable only for exact migrated sources."""
    actual,entry=_source(path)
    return entry['previous_path'] if entry else str(Path(path).resolve().relative_to(Path(project).resolve()))
