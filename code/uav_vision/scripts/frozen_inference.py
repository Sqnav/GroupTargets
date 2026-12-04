"""Uniform frozen-model inference over every published episode, without GT input."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shutil
import threading
from contextlib import ExitStack
import numpy as np
import torch
from tqdm import tqdm
from ..layout import result_path,source_sha256
from .features import atomic_json,digest,validate_episode
from .geometry import camera_geometry
from .dinov3_detector import sha256
from .shared_observations import ObservationStore
from .phase15.data import load_head
from .phase15.pipeline import export_episode
from .association import configuration_contract


def episode_paths(output):
    output=Path(output)
    if is_all_episodes(output):
        return sorted((output/'episodes').glob('*/frames.jsonl'))
    return sorted(list((output/'dev').glob('*/frames.jsonl'))+list((output/'train_oof').glob('*/frames.jsonl')))


def is_all_episodes(output):
    manifest=Path(output)/'manifest.json'
    return manifest.is_file() and json.loads(manifest.read_text()).get('schema')=='frozen_all_episodes_v1'


class VisualInputs:
    """Load only detector observations, camera pose/intrinsics and time."""
    def __init__(self,baseline):
        self.baseline=result_path(baseline)
        self.config=json.loads((self.baseline/'run_config.json').read_text())['config']
        self.root=Path(self.config['data_root'])
        self.protocol=json.loads((self.root/'protocol.json').read_text())
        self.detector_sha=sha256(self.config['detector_weights'])
        self.thread=threading.local()

    def episode(self,name):
        meta,frames=validate_episode(self.root,name,self.protocol)
        if not hasattr(self.thread,'observations'):
            self.thread.observations=ObservationStore(self.config['detector_weights'],confidence=self.config['confidence'],baseline=self.baseline)
        arrays={k:[] for k in ('roi','geometry','origins','directions')};records=[];safe_frames=[]
        for frame in frames:
            source=self.root/name/frame['rgb_path']
            if not source.resolve().is_relative_to((self.root/name).resolve()):raise ValueError('Unsafe RGB path')
            obs=self.thread.observations.get(source,allow_compute=False)
            if obs is None:raise ValueError('Missing verified frozen ROI cache: '+str(source))
            geom,origin,direction=camera_geometry(obs['boxes'],frame,meta)
            for key,value in dict(roi=obs['roi'],geometry=geom,origins=origin,directions=direction).items():arrays[key].append(value)
            for i,(box,score) in enumerate(zip(obs['boxes'],obs['scores'])):
                records.append(dict(frame_index=frame['frame_idx'],detection_id=i,bbox_xyxy=box.tolist(),score=float(score)))
            safe_frames.append(dict(frame_idx=frame['frame_idx']))
        data={key:torch.from_numpy(np.concatenate(value)) for key,value in arrays.items()}
        data['records']=records
        return data,meta,safe_frames


def plan(baseline,results_root):
    baseline=result_path(baseline);config=json.loads((baseline/'run_config.json').read_text())['config'];data=Path(config['data_root'])
    checkpoint=sha256(baseline/'best.pt');calibration=dict(scale=1.,status='uncalibrated')
    # Reuse a calibration fitted without TEST only when its depth checkpoint agrees.
    for manifest in sorted((baseline.parent/'validation_oof_cache').glob('*/manifest.json')):
        saved=json.loads(manifest.read_text());file=manifest.parent/'sigma_calibration.json'
        if saved.get('checkpoint_sha')==checkpoint and saved.get('TEST_read') is False and file.is_file():
            fitted=json.loads(file.read_text());calibration=dict(scale=fitted['scale'],status='reused_DEV_calibration',source=str(file),source_sha256=sha256(file))
    sources={name:source_sha256(Path(__file__).parent/name) for name in
        ('frozen_inference.py','geometry.py','model.py','shared_observations.py','phase15/pipeline.py','association.py','tracking.py','temporal_filter.py')}
    group=Path(__file__).parents[1]/'src/rvloc/group_joint/group'
    sources.update({p.name:sha256(p) for p in sorted(group.glob('*.py'))})
    protocol=json.loads((data/'protocol.json').read_text())
    extrinsics={name:sha256(data/name/'echoes/metadata.json') for name in sorted(protocol['episodes'])}
    binding=dict(schema='frozen_all_episodes_v1',checkpoint_sha=checkpoint,detector_sha=sha256(config['detector_weights']),
        protocol_sha256=sha256(data/'protocol.json'),extrinsics_sha256=extrinsics,confidence=config['confidence'],calibration=calibration,source=sources,
        episode_count=len(json.loads((data/'protocol.json').read_text())['episodes']),GT_in_predictions=False,
        processing_order=['detection','association_2d','single_frame_localization','group_state'],association=configuration_contract(),
        inference_scope='all published episodes; uniform frozen depth checkpoint; IDs reset for each episode',
        evaluation_note='Includes training episodes; aggregate operational diagnostics are not held-out validation scores')
    binding['run_fingerprint']=digest(binding)
    root=Path(results_root).resolve()/'.workflow/frozen_observations'
    for name in ('current','.pending'):
        manifest=root/name/'manifest.json'
        if manifest.is_file() and json.loads(manifest.read_text())==binding:return binding,manifest.parent
    return binding,root/'.pending'


def complete(output,binding):
    marker=output/'complete.json'
    if not marker.is_file():return False
    saved=json.loads(marker.read_text())
    if saved.get('run_fingerprint')!=binding['run_fingerprint']:return False
    if sha256(output/'artifacts.json')!=saved['artifacts_sha']:raise ValueError('Frozen observation artifact manifest changed')
    for relative,checksum in json.loads((output/'artifacts.json').read_text()).items():
        file=output/relative
        if not file.is_file():return False
        if sha256(file)!=checksum:raise ValueError('Frozen observation artifact changed: '+str(file))
    return True


def status(baseline,results_root):
    binding,output=plan(baseline,results_root)
    return dict(status='complete' if complete(output,binding) and output.name=='current' else 'pending',output=str(output),episodes=binding['episode_count'])


def run(baseline,results_root,workers=16):
    from .module_outputs import episode_complete
    root=Path(results_root).resolve()/'.workflow/frozen_observations';root.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lock=stack.enter_context((root/'.inference.lock').open('a+'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        baseline_lock=stack.enter_context((result_path(baseline)/'.training.lock').open('a+'));fcntl.flock(baseline_lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        # Single-directory publication recovery; the completed candidate is rolled forward.
        current=root/'current';previous=root/'.previous'
        if not current.exists() and previous.exists():
            pending=root/'.pending'
            if (pending/'complete.json').is_file():pending.rename(current)
            else:previous.rename(current)
        binding,output=plan(baseline,results_root)
        if output.name=='current' and complete(output,binding):return output
        pending=root/'.pending'
        if output.name=='current':
            # Repair a missing file without changing the source used by the current export.
            output=current
        elif (pending/'manifest.json').is_file() and json.loads((pending/'manifest.json').read_text())!=binding:
            shutil.rmtree(pending)
        output.mkdir(parents=True,exist_ok=True)
        source_lock=stack.enter_context((output/'.phase15.lock').open('a+'));fcntl.flock(source_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(output/'manifest.json',binding)
        store=VisualInputs(baseline);model,_=load_head(result_path(baseline)/'best.pt',torch.device('cpu'))
        torch.set_num_threads(1)
        names=sorted(store.protocol['episodes']);total=sum(store.protocol['episodes'][n]['frames'] for n in names)
        class Progress:
            def update(self,n):pass
        def episode(name):
            folder=output/'episodes'/name;key=digest(dict(binding=binding,episode=name,extrinsics_sha256=sha256(store.root/name/'echoes/metadata.json')))
            if not episode_complete(folder,key):
                export_episode(store,name,model,torch.device('cpu'),binding['calibration'],binding['checkpoint_sha'],output,None,Progress(),'episodes')
                files={p.name:sha256(p) for p in folder.iterdir() if p.is_file() and p.name!='.episode_complete.json' and not p.name.endswith('.tmp')}
                atomic_json(folder/'.episode_complete.json',dict(key=key,files=files))
            return store.protocol['episodes'][name]['frames']
        with ThreadPoolExecutor(max_workers=workers) as pool,tqdm(total=total,desc='2D association -> localization -> group: all episodes',unit='frame') as progress:
            for n in pool.map(episode,names):progress.update(n)
        atomic_json(output/'acceptance.json',{})
        artifacts={str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name not in ('complete.json','artifacts.json','.phase15.lock')}
        atomic_json(output/'artifacts.json',artifacts)
        atomic_json(output/'complete.json',dict(status='complete',run_fingerprint=binding['run_fingerprint'],artifacts_sha=sha256(output/'artifacts.json')))
        if output!=current:
            if previous.exists():shutil.rmtree(previous)
            if current.exists():current.rename(previous)
            output.rename(current)
        if previous.exists():shutil.rmtree(previous)
        return current
