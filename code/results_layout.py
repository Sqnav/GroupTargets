"""Three result domains; historical paths are translated without symlinks."""
from pathlib import Path
from functools import lru_cache
import json

PROJECT=Path(__file__).resolve().parent.parent
RESULTS=PROJECT/'results'
VISION=RESULTS/'uav_vision'
BASE_STATION=RESULTS/'BS_echo'
JOINT=RESULTS/'joint_processing'
RELOCATIONS={
    'uav_vision/visual_depth':'uav_vision/localization/training',
    'uav_vision/detector_training':'uav_vision/detection/training',
    'radar_vision_localization/visual_depth':'uav_vision/localization/training',
    'radar_vision_localization':'uav_vision/history/radar_vision_localization',
    'uav_detection':'uav_vision/detection',
    'shared_visual/observations':'uav_vision/detection/observations',
    'shared_visual/associations':'uav_vision/association/id_mapping',
    'shared_visual/identity_audit':'uav_vision/association/evaluation',
    'uav_vision/shared/observations':'uav_vision/detection/observations',
    'uav_vision/shared/associations':'uav_vision/association/id_mapping',
    'uav_vision/shared/identity_audit':'uav_vision/association/evaluation',
    'radar_spectra':'BS_echo/radar_spectra',
    'radar_spectra_hann':'BS_echo/radar_spectra_hann',
    '.cache':'BS_echo/.cache',
    '.runtime':'joint_processing/.runtime',
    'dataset_construction':'joint_processing/dataset_construction',
}


@lru_cache(maxsize=4)
def _aliases(path,version):
    values=json.loads(path.read_text())['paths']
    return values,{tuple(key.split('/')[:4]) for key in values}


def _readable_path(path,project):
    index=project/'results/uav_vision/.workflow/path_aliases.json'
    if not index.is_file():index=project/'results/uav_vision/localization/export_status/path_aliases.json'
    if not index.is_file() or not path.is_relative_to(project):return path
    st=index.stat();aliases,prefixes=_aliases(index,(st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns))
    if path.relative_to(project).parts[:4] not in prefixes:return path
    if path.suffix:
        key=str(path.with_suffix('').relative_to(project))
        if key in aliases:return (project/aliases[key]).with_suffix(path.suffix)
    for ancestor in (path,*path.parents):
        if not ancestor.is_relative_to(project):break
        key=str(ancestor.relative_to(project))
        if key in aliases:return project/aliases[key]/path.relative_to(ancestor)
    return path


def result_path(value,project=PROJECT):
    project=Path(project).absolute();path=Path(value).expanduser().absolute()
    if not (path.is_relative_to(project/'results') or path.is_relative_to(project/'weights')):return path
    path=_readable_path(path,project)
    path=_readable_path(_legacy_result_path(path,project),project)
    vision=project/'results/uav_vision'
    if path.is_relative_to(vision):
        parts=path.relative_to(vision).parts
        if len(parts)>1 and parts[:2] in (('localization','export_status'),('localization','_exports')):
            return vision/'.workflow'/Path(*parts[2:])
        names={('detection','observations'):'frame_features_cache',
            ('association','id_mapping'):'target_id_mapping',
            ('localization','_work_cache'):'validation_oof_cache',
            ('localization','_exports'):'export_status'}
        if len(parts)>1:
            name='prediction_results' if parts[1]=='runs' else names.get(parts[:2])
            if name:return vision/parts[0]/name/Path(*parts[2:])
    return path


def _legacy_result_path(value,project=PROJECT):
    path=Path(value).expanduser().absolute();root=Path(project).absolute()/'results'
    weights=Path(project).absolute()/'weights/uav_detection'
    # Original pretrained assets stay in weights; learned checkpoints live in results.
    models=root/'uav_vision/detection/models'
    if path.is_relative_to(models):return weights/'models'/path.relative_to(models)
    for old,new in (('outputs/training','training'),):
        if path.is_relative_to(weights/old):
            return root/'uav_vision/detection'/new/path.relative_to(weights/old)
    for prefix in ('uav_vision/phase15','uav_vision/visual_pipeline/_cache'):
        legacy=root/prefix
        if not path.is_relative_to(legacy):continue
        relative=path.relative_to(legacy);cache=root/'uav_vision/localization/validation_oof_cache'
        # Pending/active runs retain their physical location until safely moved.
        if relative.parts and (cache/relative.parts[0]).is_dir() and not (legacy/relative.parts[0]).exists():
            return cache/relative
        return path
    legacy=root/'uav_vision/visual_pipeline'
    if path.is_relative_to(legacy):
        parts=path.relative_to(legacy).parts
        if parts and parts[0] not in ('_cache','latest.json'):
            if len(parts)>1 and parts[1] in ('detection','localization','association','group_state'):
                return root/'uav_vision'/parts[1]/'runs'/parts[0]/Path(*parts[2:])
            return root/'uav_vision/localization/_exports'/Path(*parts)
    for old,new in RELOCATIONS.items():
        source=root/old
        if path.is_relative_to(source):return root/new/path.relative_to(source)
    return path


def result_references(value):
    """Use only on output references, never on hashed training/config payloads."""
    if isinstance(value,dict):return {k:result_references(v) for k,v in value.items()}
    if isinstance(value,list):return [result_references(v) for v in value]
    if isinstance(value,str) and value.startswith(str(RESULTS)+'/'):return str(result_path(value))
    return value
