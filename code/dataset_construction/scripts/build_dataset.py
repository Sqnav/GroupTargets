#!/usr/bin/env python3
"""Shared durable episode stages; the parallel builder is the sole CLI."""
from runtime_layout import directory as _directory
import copy,csv,hashlib,io,json,math,os,re,shutil,signal,subprocess,tempfile,time,uuid,threading
from contextlib import contextmanager,nullcontext
from pathlib import Path
from collections import OrderedDict
from functools import lru_cache
from plan_preview_paths import is_preview_only_output, relocate_plan_preview,check_real_path
from capture_output_paths import archive_capture_output
from echo_config_compat import select_episode_config, config_identity, validate_frozen_plan, echo_path, read_episode_config
SOURCE_ROOT=Path(__file__).resolve().parents[1]
ROOT=SOURCE_ROOT
PYTHON='/data7/ysq/GroupTargets/.venv/bin/python'
CHILD_STOP_TIMEOUTS=(30.,10.,5.)

# Successful process-local checks. Production plan/capture checks may also
# reuse a stat-bound on-disk proof made by an earlier complete validation.
# IQ reuse has a separate proof made only after complete numeric/SHA validation.
# Final publication always performs its independent complete checks.
_READY_CHECKS=OrderedDict()
_PLAN_CHECKS=OrderedDict()
_RGB_CHECKS=OrderedDict()
_CHECK_LOCK=threading.RLock()
_VALIDATION_ENVIRONMENTS={}


def _file_stamp(path):
    path=Path(path);check_real_path(path)
    st=path.stat()
    return (st.st_dev,st.st_ino,st.st_mode,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


@lru_cache(maxsize=32)
def _mesh_dependencies(catalog,stamp):
    return tuple(Path(a['source_vertex_map']) for a in json.loads(Path(catalog).read_text())['assets'])


def _validation_stamp():
    # Scheduling cannot change a successful image/geometry validation. Its
    # full SHA remains frozen by the production implementation contract.
    files=[p for p in (SOURCE_ROOT/'scripts').rglob('*.py')
           if p!=SOURCE_ROOT/'scripts/build_dataset_parallel.py']
    files+=list((SOURCE_ROOT/'configs').glob('*.json'))
    catalog=SOURCE_ROOT/'configs/visibility_mesh_sources.json'
    files.extend(_mesh_dependencies(str(catalog),_file_stamp(catalog)))
    stamp=tuple((str(p),_file_stamp(p)) for p in sorted(set(files)))
    pid=os.getpid()
    if _VALIDATION_ENVIRONMENTS.setdefault(pid,stamp)!=stamp:
        raise RuntimeError('Validation source/config/mesh dependencies changed; restart required')
    return stamp


def _cache_put(cache,key,value,limit=4096):
    with _CHECK_LOCK:
        cache[key]=value
        cache.move_to_end(key)
        if len(cache)>limit:cache.popitem(last=False)


def _validated_rgb(path,width,height):
    """A process-local content proof; no image buffers or disk cache retained.

    ctime catches same-size rewrites even if mtime is restored. Changing expected
    dimensions or PID requires a fresh decode. Failed/unstable reads never cache.
    """
    import cv2
    import numpy as np
    key=(os.getpid(),str(path),width,height);stamp=_file_stamp(path)
    with _CHECK_LOCK:
        previous=_RGB_CHECKS.get(key)
        if previous is not None and previous[0]==stamp:
            _RGB_CHECKS.move_to_end(key)
            return previous[1]
    raw=Path(path).read_bytes()
    image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Invalid RGB image: '+str(path))
    if width is not None and height is not None and image.shape[:2]!=(height,width):
        raise ValueError('RGB resolution differs from capture metadata: '+str(path))
    digest=hashlib.sha256(raw).hexdigest()
    if _file_stamp(path)!=stamp:raise ValueError('RGB changed during validation: '+str(path))
    _cache_put(_RGB_CHECKS,key,(stamp,digest),limit=65536)
    return digest


def _validate_plan_once(path,plan):
    from plan_validation import validate_plan
    key=(os.getpid(),str(path));stamp=(_file_stamp(path),_validation_stamp())
    if read(path)!=plan:raise ValueError('Plan changed after it was read')
    if _PLAN_CHECKS.get(key)==stamp:return
    validate_plan(plan)
    if stamp!=(_file_stamp(path),_validation_stamp()):
        raise ValueError('Plan or validation dependencies changed during validation')
    _cache_put(_PLAN_CHECKS,key,stamp)


@lru_cache(maxsize=32)
def _audit_dependencies(path,stamp):
    record=json.loads(Path(path).read_text());old=record.get('old_identity',{});new=record.get('new_identity',{})
    return tuple(Path(path).parent/'sources'/Path(p).relative_to(SOURCE_ROOT.parent)
                 for p in old if old[p]!=new.get(p))


def _ready_stamp(root,job,name):
    """Bind cached plan/capture checks to every consumed input and RGB inventory."""
    data=_directory(root,'data')/name;folder=job/name
    qualification=folder/'render_qualification.json'
    # Production render qualifications enumerate all RGB. This optimization is
    # intentionally unavailable for unqualified captures or legacy depth data.
    # Only plan/capture receipt contents belong to this proof. Committing IQ
    # rewrites phase_state.json but must not invalidate unchanged RGB checks.
    receipt_path=folder/'phase_state.json';check_real_path(receipt_path)
    receipts=read(receipt_path)
    capture_receipts=json.dumps({key:receipts.get(key) for key in ('plan','capture')},
        sort_keys=True,separators=(',',':'),allow_nan=False)
    q=read(qualification);paths=[
        _directory(root,'plans')/(name+'.json'),qualification,
        folder/'render_validation.json',folder/'validation/dataset_validation.json',
        data/'metadata.json',data/'frames.jsonl',data/'rgb']
    # Worker-generated echo/settings copies are execution scratch space, not
    # inputs to a completed RGB/plan proof. The frozen top-level master files
    # already bind the actual data policy and every station configuration.
    paths.extend((root/'configs').glob('*.json'))
    paths.extend(data/p for p in q['inputs']['rgb'])
    for audit in ('boundary_sampling_upgrade','capture_optimization_upgrade','capture_runtime_upgrade'):
        p=root/'reports'/audit/'transaction.json'
        if p.exists():
            paths.append(p);paths.extend(_audit_dependencies(str(p),_file_stamp(p)))
    return (_validation_stamp(),hashlib.sha256(capture_receipts.encode()).hexdigest(),
        tuple((str(p),_file_stamp(p)) for p in sorted(set(paths))))

def _echo_payload_stamp(root,job,name,output=None):
    """Bind a complete IQ verification to capture, manifests and every file.

    IQ names/stats are relative so a checked worker directory can be atomically
    published without rereading its unchanged files. No payload bytes are read.
    """
    output=Path(output) if output is not None else echo_path(_directory(root,'data'),name)
    check_real_path(output)
    meta=read(output/'metadata.json');rows=[json.loads(line) for line in (output/'frames.jsonl').read_text().splitlines() if line.strip()]
    count=meta.get('planned_frame_count')
    if (meta.get('status')!='complete' or type(count) is not int or count<2
            or meta.get('frame_count')!=count or len(rows)!=count):
        raise ValueError(name+': incomplete IQ cannot have a reusable validation proof')
    names=[f'frame_{i:05d}.npy' for i in range(count)]
    if (any(row.get('frame_idx')!=i or row.get('iq_path')!='iq/'+names[i] for i,row in enumerate(rows))
            or sorted(p.name for p in (output/'iq').iterdir())!=names):
        raise ValueError(name+': IQ file inventory changed')
    files=['metadata.json','frames.jsonl','iq']+['iq/'+n for n in names]
    stamps=tuple((relative,_file_stamp(output/relative)) for relative in files)
    # Library changes must not reuse old dtype/provenance checks. No CUDA
    # initialization is required merely to examine completed data.
    from importlib.metadata import version
    environment=tuple((package,version(package)) for package in ('numpy','scipy','torch'))
    return (_ready_stamp(root,job,name),str(output.resolve().relative_to(root.resolve())),environment,stamps)


def _echo_stamp(root,job,name):
    receipt=read(job/name/'phase_state.json',{}).get('echo')
    encoded=json.dumps(receipt,sort_keys=True,separators=(',',':'),allow_nan=False)
    return (_echo_payload_stamp(root,job,name),hashlib.sha256(encoded.encode()).hexdigest())


def _same_echo_payload(before,after):
    # Publishing only renames the outer directory. Every file and the IQ
    # subdirectory retains identity; the old/new paths themselves are checked.
    return before[0]==after[0] and before[2:]==after[2:]


class CaptureInfrastructureError(RuntimeError):
    """The shared scene setup failed; stop the batch instead of retrying slots."""

PLANNING_TIMING_FIELDS=('planning_seconds','geometry_seconds','station_search_seconds',
                       'guidance_seconds','io_seconds','other_seconds')
TIMED_STAGES=('plan','capture','validate','echo','verify_echo')
OPTIONAL_TIMED_STAGES=('rebuild_prepare',)
REBUILD_PROTECTED_SOURCES=('generate_echoes.py','range_separation.py','radar_signal/processor.py',
    'generate_echoes_fast.py','echo_acceleration.py','planning_range_fast.py','station_ground.py')


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024**2),b''):digest.update(block)
    return digest.hexdigest()


def rebuild_tree(path):
    """Hash real owned artifacts; refuse links instead of following them."""
    path=Path(path);check_real_path(path)
    if path.is_symlink() or not path.exists():raise ValueError('Missing or linked rebuild artifact: '+str(path))
    files=[path] if path.is_file() else sorted(path.rglob('*'))
    result={}
    for item in files:
        if item.is_symlink():raise ValueError('Linked rebuild artifact: '+str(item))
        if item.is_file():result['.' if item==path else str(item.relative_to(path))]=dict(
            size=item.stat().st_size,sha256=file_sha256(item))
        elif not item.is_dir():raise ValueError('Unsupported rebuild artifact: '+str(item))
    return dict(kind='file' if path.is_file() else 'directory',files=result)


def rebuild_state(job,name):
    pointer=read(Path(job)/name/'rebuild_state.json')
    if pointer is None:return None
    if type(pointer.get('generation_id')) is not int or pointer['generation_id']<1:
        raise ValueError('Invalid rebuild generation number: '+name)
    folder=Path(job)/name/'generations'/f"generation_{pointer['generation_id']:04d}"
    check_real_path(folder)
    if pointer.get('version')!=1 or pointer.get('episode')!=name or folder.is_symlink():
        raise ValueError('Invalid rebuild generation pointer: '+name)
    state=read(folder/'state.json')
    if not isinstance(state,dict) or state.get('episode')!=name or state.get('generation_id')!=pointer['generation_id']:
        raise ValueError('Missing rebuild generation state: '+name)
    return state,folder



def write_episode_timing_summary(job,start,count,episodes):
    """Rebuild from unique persisted attempts, including failures and retries."""
    rows=[]
    for number in range(start,start+count):
        name=f'episode_{number:06d}';path=job/name/'timing.json';record=episodes.get(name,{})
        document=read(path,{})
        if document and (document.get('version')!=1 or document.get('episode')!=name):
            raise ValueError('Invalid episode timing record: '+str(path))
        unique={}
        for attempt in document.get('stage_attempts',[]):
            key=attempt['attempt_id']
            duration=attempt.get('duration_seconds')
            if type(duration) not in (int,float) or not math.isfinite(duration) or duration<0:
                raise ValueError('Invalid measured duration: '+str(path))
            if key in unique and unique[key]!=attempt:raise ValueError('Conflicting timing attempt: '+key)
            unique[key]=attempt
        all_attempts=list(unique.values())
        attempts=[value for value in unique.values() if value['stage']=='plan']
        failed=[value for value in attempts if value['status'] not in ('passed','running')]
        running=sum(value['status']=='running' for value in attempts)
        status=record.get('phases',{}).get('plan',{}).get('status')
        status='planned' if record.get('status') in ('complete','planned') or status=='passed' else record.get('status',status or 'pending')
        if running:status='running'
        row=dict(episode=name,status=record.get('status','pending'),plan_status=status,plan_attempts=len(attempts),
            plan_passed_attempts=sum(value['status']=='passed' for value in attempts),
            plan_failed_attempts=len(failed),plan_running_attempts=running,
            plan_wall_seconds=sum(value['duration_seconds'] for value in attempts) if attempts else None,
            plan_failed_wall_seconds=sum(value['duration_seconds'] for value in failed),
            wall_time_is_lower_bound=any(value.get('duration_is_lower_bound',False) for value in attempts))
        from planning_resampling import load as load_resampling
        resampling=load_resampling(job/name,name)
        row.update(scenario_resamples=len(resampling['draws'])-1 if resampling else 0,
            planning_current_seed=resampling['draws'][-1]['scenario']['seed'] if resampling else None,
            planning_resampling_exhausted=bool(record.get('planning_resampling_exhausted',False)))
        for stage in TIMED_STAGES+OPTIONAL_TIMED_STAGES:
            group=[value for value in all_attempts if value['stage']==stage]
            row[stage+'_attempts']=len(group)
            row[stage+'_wall_seconds']=sum(value['duration_seconds'] for value in group) if group else None
            row[stage+'_requested_compute_devices']=';'.join(sorted({value.get('requested_compute_device','cpu') for value in group})) or None
            row[stage+'_actual_backends']=';'.join(sorted({value['actual_backend'] for value in group if value.get('actual_backend')})) or None
            row[stage+'_gpu_uuids']=';'.join(sorted({value['gpu_uuid'] for value in group if value.get('gpu_uuid')})) or None
            row[stage+'_physical_gpu_indices']=';'.join(str(index) for index in sorted({value['physical_gpu_index'] for value in group if value.get('physical_gpu_index') is not None})) or None
        row.update(total_all_attempts_seconds=sum(value['duration_seconds'] for value in all_attempts) if all_attempts else None,
            failed_attempt_seconds=sum(value['duration_seconds'] for value in all_attempts if value['status'] not in ('passed','running')),
            wall_time_is_lower_bound=any(value.get('duration_is_lower_bound',False) for value in all_attempts),
            timing_complete=record.get('status')=='complete' and
                all(row[stage+'_attempts'] for stage in TIMED_STAGES) and
                all(value['status']!='running' and not value.get('duration_is_lower_bound',False) for value in all_attempts))
        if any(value['status']=='running' for value in all_attempts):row['status']='running'
        known=[value for value in attempts if value.get('planning_timing') is not None]
        row.update(internal_timing_attempts=len(known),missing_internal_timing_attempts=len(attempts)-len(known))
        for key in PLANNING_TIMING_FIELDS:
            subtotal=sum(value['planning_timing'][key] for value in known)
            row[key[:-8]+'_known_seconds']=subtotal
            row[key]=subtotal if attempts and len(known)==len(attempts) else None
        residual=sum(max(0.,value['duration_seconds']-value['planning_timing']['planning_seconds']) for value in known)
        row['initialization_plot_and_wrapper_known_seconds']=residual
        row['initialization_plot_and_wrapper_seconds']=residual if attempts and len(known)==len(attempts) else None
        rows.append(row)
    timed=[row for row in rows if row['plan_attempts']]
    planned=[row for row in timed if row['plan_status']=='planned']
    total=sum(row['plan_wall_seconds'] for row in timed)
    summary=dict(version=1,clock='time.perf_counter',updated_unix=time.time(),
        scope='Per-episode accumulated stage command wall time, including failed/retried attempts; parallel sum is not batch elapsed time',
        internal_scope='Current joint report generate call only; missing internal timings remain null; known subtotals cover available attempts only',
        start=start,count=count,timed_episodes=sum(row['total_all_attempts_seconds'] is not None for row in rows),
        planning_timed_episodes=len(timed),planned_episodes=len(planned),
        complete_episodes=sum(row['status']=='complete' for row in rows),
        scenario_resamples=sum(row['scenario_resamples'] for row in rows),
        total_all_attempts_seconds=sum(row['total_all_attempts_seconds'] or 0. for row in rows),
        failed_attempt_seconds=sum(row['failed_attempt_seconds'] for row in rows),
        plan_attempts=sum(row['plan_attempts'] for row in rows),plan_wall_seconds=total,
        failed_plan_wall_seconds=sum(row['plan_failed_wall_seconds'] for row in rows),
        mean_wall_seconds_per_timed_episode=total/len(timed) if timed else None,
        mean_wall_seconds_per_planned_episode=sum(row['plan_wall_seconds'] for row in planned)/len(planned) if planned else None,
        wall_time_is_lower_bound=any(row['wall_time_is_lower_bound'] for row in rows),episodes=rows)
    summary['stage_totals_seconds']={stage:sum(row[stage+'_wall_seconds'] or 0. for row in rows) for stage in TIMED_STAGES+OPTIONAL_TIMED_STAGES}
    summary['stage_mean_seconds_per_timed_episode']={stage:
        summary['stage_totals_seconds'][stage]/sum(row[stage+'_wall_seconds'] is not None for row in rows)
        if any(row[stage+'_wall_seconds'] is not None for row in rows) else None for stage in TIMED_STAGES+OPTIONAL_TIMED_STAGES}
    for key in PLANNING_TIMING_FIELDS:
        known=key[:-8]+'_known_seconds'
        summary[known]=sum(row[known] for row in rows)
        summary[key]=summary[known] if timed and all(row[key] is not None for row in timed) else None
    save(job/'episode_timing.json',summary)
    path=job/'episode_timing.csv';temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]) if rows else ['episode','status'])
        writer.writeheader();writer.writerows(rows)
    temporary.replace(path)
    return summary


def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def alive(pid):
    try:os.kill(pid,0);return True
    except (ProcessLookupError,PermissionError):return False


def stop_child(process):
    """Bounded shutdown/reap of this builder's explicit child only."""
    if process.poll() is not None:
        process.wait();return
    actions=(lambda:process.send_signal(signal.SIGINT),process.terminate,process.kill)
    for action,timeout in zip(actions,CHILD_STOP_TIMEOUTS):
        try:action()
        except ProcessLookupError:pass
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:continue
    # Keep the caller's process reference if even SIGKILL could not be reaped.
    raise RuntimeError(f'Owned child {process.pid} did not exit after SIGKILL')


class Builder:
    def __init__(self,args):
        self.args=args
        prefix='production' if getattr(args,'production_root',None) is not None else 'build'
        self.job=_directory(ROOT,'reports')/f'{prefix}_{args.start:06d}_{args.count}'
        if getattr(args,'correct_reference_centers',False):
            self.job=self.job.with_name(self.job.name+'_reference_center_v1')
        self.job.mkdir(parents=True,exist_ok=True)
        self.state_file=self.job/'status.json'
        self.child=None
        self.state={}

    def update(self,**values):
        self.state.update(values,updated_unix=time.time())
        self.state['completed']=sum(v.get('status')=='complete' for v in self.state.get('episodes',{}).values())
        self.state['failed']=sum(v.get('status')=='failed' for v in self.state.get('episodes',{}).values())
        self.state['completed_frames']=sum(v.get('frames',0) for v in self.state.get('episodes',{}).values() if v.get('status')=='complete')
        save(self.state_file,self.state)

    def _save_stage_timing(self):
        context=getattr(self,'_stage_timer',None)
        if context is None:return
        context['record']['duration_seconds']=time.perf_counter()-context['started']
        save(context['path'],context['document'])
        context['last_saved']=time.perf_counter()
        coordinator=getattr(self,'coordinator',None)
        if coordinator is not None:
            with coordinator.mutex:coordinator.timing_dirty=True

    def _timing_heartbeat(self):
        context=getattr(self,'_stage_timer',None)
        if context is not None and time.perf_counter()-context['last_saved']>=5.:
            self._save_stage_timing()

    @contextmanager
    def stage_timing(self,stage,folder):
        """One durable record across Worker/Builder wrappers, even on failures."""
        active=getattr(self,'_stage_timer',None)
        if active is not None:
            if active['record']['stage']!=stage:raise RuntimeError('Unexpected nested timing stage')
            yield active['record'];return
        started=time.perf_counter();path=folder/'timing.json';name=self.state['current_episode']
        document=read(path,dict(version=1,episode=name,stage_attempts=[]))
        if document.get('version')!=1 or document.get('episode')!=name or not isinstance(document.get('stage_attempts'),list):
            raise ValueError('Invalid episode timing file: '+str(path))
        # A process killed without finally leaves only measured heartbeat time.
        # Never invent its missing tail from a timestamp or count it twice.
        for previous in document['stage_attempts']:
            if previous.get('status')=='running':
                previous.update(status='interrupted_unfinalized',duration_is_lower_bound=True)
        record=dict(attempt_id=uuid.uuid4().hex,stage=stage,status='running',
            worker_id=getattr(self,'id','serial'),owner_pid=os.getpid(),
            started_unix=time.time(),duration_seconds=0.,duration_is_lower_bound=True,
            planning_timing=None)
        if stage=='plan':
            search=self.planning_folder(name,folder)
            if search!=folder:record['planning_search_folder']=str(search)
        environment=getattr(self,'environment',{});gpu=getattr(self,'gpu',None)
        record.update(requested_compute_device=environment.get('CGT_COMPUTE_DEVICE','cpu')
            if stage in ('plan','echo','verify_echo') else
            f"vulkan:{gpu['adapter']}" if stage=='capture' and gpu is not None else 'cpu',
            physical_gpu_index=gpu['index'] if gpu is not None else None,
            gpu_uuid=gpu['uuid'] if gpu is not None else None)
        current=rebuild_state(self.job,name)
        if stage=='rebuild_prepare' and hasattr(self,'rebuild_generation_id'):
            record.update(generation_id=self.rebuild_generation_id,phase='rebuild')
            if current is not None and current[0]['generation_id']==self.rebuild_generation_id:
                record['rebuild_context_sha256']=current[0]['context_sha256']
        elif current is not None:
            generation,location=current
            record.update(generation_id=generation['generation_id'],
                phase=getattr(self,'phase',stage),rebuild_context_sha256=generation['context_sha256'])
        document['stage_attempts'].append(record)
        self._stage_timer=dict(path=path,document=document,record=record,started=started,last_saved=started)
        try:
            self._save_stage_timing()
            yield record
        except BaseException as exc:
            record.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else
                'timeout' if isinstance(exc,subprocess.TimeoutExpired) else 'failed',
                error=type(exc).__name__+': '+str(exc))
            raise
        else:record['status']='passed'
        finally:
            try:
                if stage=='rebuild_prepare':
                    current=rebuild_state(self.job,name)
                    if current is not None and current[0]['generation_id']==record.get('generation_id'):
                        record['rebuild_context_sha256']=current[0]['context_sha256']
                report_path=record.get('joint_report')
                if stage=='plan' and report_path:
                    try:
                        report=read(Path(report_path),{})
                        if report.get('episode')==name:
                            station=report.get('station_first') or {}
                            manifest=(report.get('planning_backend_manifest') or station.get('backend_manifest')
                                or report.get('station_search',{}).get('backend_manifest'))
                            if isinstance(manifest,dict):
                                record['backend_manifest']=manifest
                                record['actual_backend']=manifest.get('backend') or manifest.get('implementation') or manifest.get('device','unknown')
                            record['numerical_screen_statistics']=(station.get('numerical_screen')
                                or report.get('station_search',{}).get('numerical_screen'))
                        timing=report.get('planning_timing')
                        if (report.get('episode')!=name or not isinstance(timing,dict) or
                                any(type(timing.get(key)) not in (int,float) or
                                    not math.isfinite(timing[key]) or timing[key]<0 for key in PLANNING_TIMING_FIELDS)):
                            raise ValueError('No complete internal timing for this planner invocation')
                        if timing['planning_seconds']>time.perf_counter()-started+1e-6:
                            raise ValueError('Internal planning timing exceeds its command wall time')
                        record['planning_timing']={key:timing[key] for key in PLANNING_TIMING_FIELDS}
                    except (OSError,ValueError,TypeError,KeyError) as exc:
                        record['internal_timing_unavailable_reason']=str(exc)
                if stage in ('echo','verify_echo') and record.get('child_pid'):
                    report_dir=self._stage_timer.get('runtime_report_dir')
                    if report_dir is not None:
                        for candidate in report_dir.glob(f"echo_acceleration_runtime_*_{record['child_pid']}.json"):
                            if candidate.name in self._stage_timer.get('runtime_reports_before',set()):continue
                            try:runtime=read(candidate,{})
                            except (OSError,ValueError) as exc:
                                record['backend_manifest_unavailable_reason']=str(exc);continue
                            if runtime.get('pid')!=record['child_pid']:continue
                            record.update(runtime_report=str(candidate),actual_backend=runtime.get('backend'),
                                backend_manifest=runtime.get('runtime_device'),cuda_statistics=runtime.get('cuda_statistics'))
                if stage=='capture' and record['status']=='passed' and gpu is not None:
                    record.update(actual_backend='unreal_vulkan',backend_manifest=dict(
                        device=f"vulkan:{gpu['adapter']}",physical_gpu_index=gpu['index'],gpu_uuid=gpu['uuid']))
                record.update(finished_unix=time.time(),duration_is_lower_bound=False)
                self._save_stage_timing()
            finally:self._stage_timer=None

    def command(self,stage,command,folder,timeout):
        if stage=='capture' and getattr(self.args,'correct_reference_centers',False):
            raise RuntimeError('Image-preserving reference correction forbids simulator capture')
        with self.stage_timing(stage,folder):
            return self._command(stage,command,folder,timeout)

    def _command(self,stage,command,folder,timeout):
        if getattr(self.args,'planning_root',None) is not None and stage!='plan':
            from render_planning import enabled
            if not (enabled(self.args) and stage in ('capture','validate')):
                raise RuntimeError('Isolated planning workspace forbids this non-planning command')
        if stage=='plan' and getattr(self.args,'production_root',None) is not None:
            raise RuntimeError('Isolated production forbids replanning')
        if stage=='capture' and getattr(self.args,'correct_reference_centers',False):
            raise RuntimeError('Image-preserving reference correction forbids simulator capture')
        record=self._stage_timer['record'];record['command']=list(command)
        if stage=='plan' and '--joint-report' in command:
            record['joint_report']=str(command[command.index('--joint-report')+1])
        if stage in ('echo','verify_echo'):
            directory=Path(command[command.index('--report-dir')+1]) if '--report-dir' in command else _directory(ROOT,'reports')
            self._stage_timer.update(runtime_report_dir=directory,
                runtime_reports_before={path.name for path in directory.glob('echo_acceleration_runtime_*.json')})
        self.update(stage=stage,stage_started_unix=time.time(),command=command)
        log=(self.planning_folder(self.state['current_episode'],folder) if stage=='plan' else folder)/(stage+'.log')
        print(json.dumps(dict(event='stage',episode=self.state['current_episode'],stage=stage,log=str(log))),flush=True)
        with log.open('ab') as handle:
            handle.write(('\nBuild stage started '+time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n').encode());handle.flush()
            child=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,cwd=SOURCE_ROOT,env=getattr(self,"environment",None))
            self.child=child;record['child_pid']=child.pid;self.update(child_pid=child.pid)
            try:
                deadline=time.monotonic()+timeout
                while True:
                    coordinator=getattr(self,'coordinator',None)
                    if coordinator is not None and coordinator.stop.is_set():raise KeyboardInterrupt()
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise subprocess.TimeoutExpired(command,timeout)
                    try:
                        result=child.wait(timeout=min(1.,remaining))
                        break
                    except subprocess.TimeoutExpired:
                        self._timing_heartbeat();continue
            except BaseException:
                stop_child(child)
                raise
            finally:
                if child.poll() is not None:self.child=None
        if stage=='capture' and result==78:
            with log.open('rb') as stream:
                stream.seek(max(0,log.stat().st_size-8192))
                lines=stream.read().decode(errors='replace').splitlines()
            cause=next((line for line in reversed(lines) if line.startswith(('Batch error:','Capture infrastructure error:'))),
                       'Scene initialization or ownership check failed')
            raise CaptureInfrastructureError(f'{cause}; see {log}')
        if result:raise RuntimeError(f'{stage} failed ({result}); see {log}')

    def archive_partial(self,name,folder):
        """Only this build's newly-created incomplete captures may be moved."""
        path=_directory(ROOT,'data')/name
        if not path.exists() and not path.is_symlink():return
        if is_preview_only_output(path):return
        meta=read(path/'metadata.json',{})
        if meta.get('status')=='complete':return
        if not (folder/'capture_owned.json').exists():
            raise RuntimeError(f'Refusing to move pre-existing data: {path}')
        archived=archive_capture_output(path,folder,prefix=f'incomplete_capture_{time.time_ns()}_')
        print(json.dumps(dict(event='preserved_incomplete_capture',**archived)),flush=True)

    def receipt_inputs(self,name,phase):
        paths={'plan':_directory(ROOT,'plans')/(name+'.json')}
        if phase in ('capture','echo'):
            paths.update(metadata=_directory(ROOT,'data')/name/'metadata.json',frames=_directory(ROOT,'data')/name/'frames.jsonl',
                validation=self.job/name/'validation/dataset_validation.json')
        inputs={key:hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                for key,path in paths.items()}
        try:
            config,_=self.episode_echo_config(name)
            inputs['radar_config']=config_identity(config,name)
        except (OSError,ValueError,RuntimeError,KeyError,TypeError):
            # Invalid provenance/config must enqueue an explicit stage failure,
            # never reuse a receipt or abort unrelated episodes during dispatch.
            inputs['radar_config']=None
        qualification=self.job/name/'render_qualification.json'
        if qualification.exists():
            from render_planning import verify_qualification
            try:
                verify_qualification(ROOT,name,self.job/name,SOURCE_ROOT,
                    allow_resume=getattr(self.args,'production_root',None) is not None
                        and not getattr(self.args,'status',False))
                inputs['render_qualification']=file_sha256(qualification)
            except (OSError,ValueError,KeyError,TypeError):inputs['render_qualification']=None
        elif getattr(self.args,'render_qualified_planning',False):inputs['render_qualification']=None
        current=rebuild_state(self.job,name)
        if current is not None:
            state,generation=current
            inputs['rebuild_context']=state['context_sha256']
        return inputs

    def episode_echo_config(self,name):
        coordinator=getattr(self,'coordinator',None)
        with coordinator.mutex if coordinator is not None else nullcontext():
            # Cache only read snapshots; station publication still reads and
            # merges the full master under the same coordinator lock. Each
            # caller receives an independent config for this episode only.
            master=read_episode_config(ROOT/'configs/echo_config.json',name)
            return select_episode_config(ROOT,self.job,name,master)

    def prepare_echo_config(self,name,folder):
        config,_=self.episode_echo_config(name)
        context=self.rebuild_context(name)
        if context is not None:
            from group_planner import rebuild_rf_instrument_identity
            if rebuild_rf_instrument_identity(config)!=context['rf_instrument_identity']:
                # Plans expand observer geometry/defaults. Authenticate the
                # original master first, then compare both expanded policies;
                # never rewrite the historical context's raw fingerprint.
                from plan_validation import observer_detectability_policy
                master=read_episode_config(ROOT/'configs/echo_config.json',name)
                if rebuild_rf_instrument_identity(master)!=context['rf_instrument_identity']:
                    raise ValueError('Rebuild RF instrument parameters changed: '+name)
                normalized=copy.deepcopy(config)
                for candidate in (master,normalized):
                    policy=observer_detectability_policy(candidate)
                    if policy is None:raise ValueError('Rebuild RF instrument parameters changed: '+name)
                    candidate['observer_detectability']=policy
                if rebuild_rf_instrument_identity(normalized)!=rebuild_rf_instrument_identity(master):
                    raise ValueError('Rebuild RF instrument parameters changed: '+name)
        path=getattr(self,'echo_config',folder/'echo_config.json')
        save(path,config)
        return path

    def publish_echo_station(self,name,path):
        station=read(path).get('stations',{}).get(name)
        if station is None:return
        coordinator=getattr(self,'coordinator',None)
        with coordinator.mutex if coordinator is not None else nullcontext():
            master=read(ROOT/'configs/echo_config.json')
            existing=master.setdefault('stations',{}).get(name)
            if existing is not None and existing!=station:
                raise ValueError('Conflicting fixed station: '+name)
            if existing is None:
                master['stations'][name]=station
                save(ROOT/'configs/echo_config.json',master)

    def echo_output_root(self,name):
        _,existing=self.episode_echo_config(name)
        if existing is None:return _directory(ROOT,'data')
        final=echo_path(_directory(ROOT,'data'),name)
        if existing==final:return _directory(ROOT,'data')
        # Old flat workers are read-compatible inputs. Adopt them into their
        # own nested data container before any generator may append a frame.
        if existing.parent.name=='echoes' and existing.name==name:
            worker=existing.parent.parent
            if worker.parent!=self.job/'workers':
                raise RuntimeError('Legacy published IQ requires layout migration before resume: '+str(existing))
            destination=echo_path(worker/'data',name)
            check_real_path(existing);check_real_path(destination)
            if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
            destination.parent.mkdir(parents=True,exist_ok=True);existing.rename(destination)
            return worker/'data'
        if existing.name=='echoes' and existing.parent.name==name:
            return existing.parent.parent
        raise ValueError('Unknown IQ output layout: '+str(existing))

    def publish_echo_output(self,name,output_root):
        source=echo_path(output_root,name);final=echo_path(_directory(ROOT,'data'),name)
        if source==final:return
        coordinator=getattr(self,'coordinator',None)
        with coordinator.mutex if coordinator is not None else nullcontext():
            check_real_path(source);check_real_path(final)
            if final.exists() or final.is_symlink():
                raise FileExistsError('Refusing to overwrite published IQ '+str(final))
            if source.is_symlink() or not source.is_dir():
                raise RuntimeError('Missing verified IQ output: '+str(source))
            final.parent.mkdir(parents=True,exist_ok=True)
            source.rename(final)


    def rebuild_context(self,name):
        current=rebuild_state(self.job,name)
        if current is None:return None
        state,folder=current
        if state['status']=='preparing':raise RuntimeError('Rebuild archival is not committed: '+name)
        from group_planner import load_rebuild_context
        context=load_rebuild_context(folder/'context.json',episode=name)
        for relative,digest in context['protected_sources_sha256'].items():
            if file_sha256(SOURCE_ROOT/'scripts'/relative)!=digest:
                raise ValueError('Protected RF source changed during rebuild: '+relative)
        return context

    def planning_folder(self,name,folder):
        current=rebuild_state(self.job,name)
        if current is None:
            restart=read(self.job/'planning_restart.json')
            if restart is None:return folder
            selected=restart.get('search_folders',{}).get(name,
                restart.get('episodes',{}).get(name,{}).get('search_folder'))
            if selected is None:return folder
            if restart.get('status')!='active':raise RuntimeError('Planning restart is not committed')
            path=Path(selected);check_real_path(path)
            if path!=folder:
                try:relative=path.relative_to(self.job/name/'planning_generations')
                except ValueError:raise ValueError('Invalid planning restart search path: '+name)
                if len(relative.parts)!=2 or not relative.parts[0].isdigit() or relative.parts[1]!='search':
                    raise ValueError('Invalid planning restart search path: '+name)
            return path
        state,generation=current
        if state['status']=='preparing':raise RuntimeError('Rebuild archival is not committed: '+name)
        return generation/'search'

    def preflight_rebuild(self,name,record,affinity):
        """No writes: establish that an explicit failed generation is eligible."""
        from echo_config_compat import find_echo_output,preserve_plan_range_policy
        folder=self.job/name;plan_path=_directory(ROOT,'plans')/(name+'.json');data=_directory(ROOT,'data')/name
        if (record.get('status')!='failed' or record.get('phases',{}).get('echo',{}).get('status')!='failed'
                or (folder/'complete.json').exists()):
            raise ValueError('Only formally failed, incomplete echo episodes may be rebuilt: '+name)
        receipts=read(folder/'phase_state.json',{})
        if receipts.get('echo',{}).get('status')=='passed':
            raise ValueError('Refusing to rebuild a passing echo receipt: '+name)
        if any(receipts.get(phase,{}).get('status')!='passed' for phase in ('plan','capture')):
            raise ValueError('Rebuild requires the original passing plan/capture receipts: '+name)
        plan=read(plan_path);meta=read(data/'metadata.json')
        if (not isinstance(plan,dict) or not isinstance(meta,dict) or meta.get('status')!='complete'
                or meta.get('frame_count')!=len(plan['frames']) or meta.get('planner_metadata')!=plan['metadata']):
            raise ValueError('Original capture and frozen plan disagree: '+name)
        for key,path in dict(plan=plan_path,metadata=data/'metadata.json',frames=data/'frames.jsonl',
                             validation=folder/'validation/dataset_validation.json').items():
            if path.is_symlink() or file_sha256(path)!=receipts['capture']['inputs'].get(key):
                raise ValueError('Original capture receipt changed: '+name+'/'+key)
        master=read(ROOT/'configs/echo_config.json')
        station=plan['metadata']['radar_station']
        if (master.get('stations',{}).get(name)!=station or
                master.get('range_separation')!=plan['metadata']['range_separation_policy'] or
                config_identity(preserve_plan_range_policy(master,plan),name)!=receipts['plan']['inputs'].get('radar_config')):
            raise ValueError('Original frozen RF configuration changed: '+name)
        self.episode_echo_config(name)  # Independently check existing partial-IQ provenance.
        output=find_echo_output(ROOT,self.job,name)
        if output is not None and read(output/'metadata.json',{}).get('status')=='complete':
            raise ValueError('Refusing to archive complete IQ: '+name)
        log=folder/'echo.log'
        if not log.is_file() or log.is_symlink():raise ValueError('Missing formal echo failure evidence: '+name)
        text=log.read_text(errors='replace').rsplit('Build stage started ',1)[-1]
        frames=set()
        for value in re.findall(re.escape(name)+r' frame (\d+): noisy IQ failed two-range-peak gate',text):
            frames.add(int(value))
        for values in re.findall(re.escape(name)+r': fixed station fails range-peak check in required frames \[([0-9, ]+)\]',text):
            frames.update(int(value.strip()) for value in values.split(',') if value.strip())
        limit=plan['metadata']['range_separation_policy'].get('validation_frame_limit',len(plan['frames']))
        if not frames or any(value<0 or value>=min(limit,len(plan['frames'])) for value in frames):
            raise ValueError('Failure is not an evidenced required-frame range gate rejection: '+name)
        timing=read(folder/'timing.json',{})
        captures=[a for a in timing.get('stage_attempts',[]) if a.get('stage')=='capture' and a.get('status')=='passed']
        if not captures or not captures[-1].get('gpu_uuid') or not affinity or not affinity.get('gpu_uuid'):
            raise ValueError('Original compute/capture GPU UUID is missing: '+name)
        current=rebuild_state(self.job,name)
        if current is None:parent_id=0;previous_context=None;search=self.planning_folder(name,folder)
        else:
            prior,generation=current;parent_id=prior['generation_id'];search=generation/'search'
            from group_planner import load_rebuild_context
            previous_context=load_rebuild_context(generation/'context.json',episode=name)
            if (previous_context['seed']!=plan['metadata']['seed'] or
                    previous_context['scenario_spec']!=plan['metadata']['scenario_spec'] or
                    previous_context['compute_gpu_uuid']!=affinity['gpu_uuid']):
                raise ValueError('Rebuild changed the original frozen specification or GPU: '+name)
        progress=read(search/'planning_state.json',{})
        report_path=Path(progress.get('active_report',''))
        report=read(report_path,{}) if report_path.is_file() else {}
        if report.get('status')!='accepted' or report.get('episode')!=name:
            raise ValueError('Missing original accepted planning report: '+name)
        return dict(episode=name,plan=plan,station=station,output=str(output) if output else None,
            failed_frames=sorted(frames),compute_gpu_uuid=affinity['gpu_uuid'],capture_gpu_uuid=captures[-1]['gpu_uuid'],
            parent_generation_id=parent_id,previous_context=previous_context,checkpoint_report=str(report_path),
            previous_record=copy.deepcopy(record),attempt_ids=[a['attempt_id'] for a in timing['stage_attempts']])

    def prepare_rebuild(self,description):
        """Create a verifiable archival transaction before any new search runs."""
        from group_planner import (rebuild_context_digest,rebuild_geometry_digest,rebuild_station_digest,
                                   rebuild_pose_policy,rebuild_rf_instrument_identity)
        name=description['episode'];folder=self.job/name;number=description['parent_generation_id']+1
        generation=folder/'generations'/f'generation_{number:04d}';check_real_path(generation)
        if generation.exists() or generation.is_symlink():
            raise FileExistsError('Rebuild generation already exists: '+str(generation))
        archive=generation/'archive';plan=description['plan']
        artifacts=[]
        choices=[(_directory(ROOT,'plans')/(name+'.json'),archive/'plan.json'),
                 (_directory(ROOT,'data')/name,archive/'data'),
                 (folder/'phase_state.json',archive/'phase_state.json'),
                 (folder/'validation',archive/'validation')]
        if description['output']:
            output=Path(description['output']);data=_directory(ROOT,'data')/name
            # A nested IQ subtree is already covered by the capture artifact;
            # archiving it twice would lose the source after the parent move.
            if not output.is_relative_to(data):choices.append((output,archive/'echoes'))
        if (folder/'capture_owned.json').exists():choices.append((folder/'capture_owned.json',archive/'capture_owned.json'))
        for source,destination in choices:
            artifacts.append(dict(source=str(source),destination=str(destination),manifest=rebuild_tree(source)))
        evidence_source=folder/'echo.log';evidence_path=archive/'echo.log'
        evidence=dict(source=str(evidence_source),destination=str(evidence_path),manifest=rebuild_tree(evidence_source))
        rejected=dict(plan_path=str(archive/'plan.json'),plan_sha256=file_sha256(_directory(ROOT,'plans')/(name+'.json')),
            geometry_sha256=rebuild_geometry_digest(plan),station_sha256=rebuild_station_digest(description['station']),
            actual_frames_path=str(archive/'data/frames.jsonl'),actual_frames_sha256=file_sha256(_directory(ROOT,'data')/name/'frames.jsonl'),
            actual_metadata_path=str(archive/'data/metadata.json'),actual_metadata_sha256=file_sha256(_directory(ROOT,'data')/name/'metadata.json'),
            failure_evidence=[dict(path=str(evidence_path),sha256=file_sha256(evidence_source),stage='echo',
                                   failed_frames=description['failed_frames'])],
            previous_checkpoint_report_path=description['checkpoint_report'],
            previous_checkpoint_report_sha256=file_sha256(description['checkpoint_report']))
        previous=description['previous_context'];rejected_candidates=list(previous['rejected_candidates']) if previous else []
        rejected_candidates.append(rejected)
        master=read(ROOT/'configs/echo_config.json');master['stations'].pop(name)
        context=dict(version='failed_episode_rebuild_v1',episode=name,generation_id=number,
            parent_generation_id=description['parent_generation_id'],seed=plan['metadata']['seed'],
            scenario_spec=plan['metadata']['scenario_spec'],compute_gpu_uuid=description['compute_gpu_uuid'],
            capture_gpu_uuid=description['capture_gpu_uuid'],repair_policy=rebuild_pose_policy(),
            search_config_identity=config_identity(master,name),
            rf_instrument_identity=rebuild_rf_instrument_identity(master),rejected_candidates=rejected_candidates,
            created_unix=time.time(),parent_job=str(self.job),
            parent_attempt_ids=description['attempt_ids'],
            parent_phase_receipt_sha256=file_sha256(folder/'phase_state.json'),
            protected_sources_sha256={key:file_sha256(SOURCE_ROOT/'scripts'/key) for key in REBUILD_PROTECTED_SOURCES},
            implementation_sha256={key:file_sha256(SOURCE_ROOT/'scripts'/key) for key in ('build_dataset.py','build_dataset_parallel.py')})
        context['archive_manifest_sha256']=rebuild_context_digest(dict(
            artifacts=artifacts,evidence=evidence,previous_station=description['station']))
        context['context_sha256']=rebuild_context_digest(context)
        state=dict(version=1,episode=name,generation_id=number,status='preparing',
            context_sha256=context['context_sha256'],artifacts=artifacts,evidence=evidence,
            previous_station=description['station'],previous_record=description['previous_record'])
        generation.parent.mkdir(parents=True,exist_ok=True)
        staging=Path(tempfile.mkdtemp(prefix='.preparing_',dir=generation.parent))
        (staging/'archive').mkdir();(staging/'search').mkdir()
        save(staging/'context.json',context);save(staging/'state.json',state)
        staging.rename(generation)
        save(folder/'rebuild_state.json',dict(version=1,episode=name,generation_id=number))
        return self.resume_rebuild_prepare(name)

    def resume_rebuild_prepare(self,name):
        current=rebuild_state(self.job,name)
        if current is None:raise ValueError('Missing rebuild transaction: '+name)
        state,generation=current
        if state['status']!='preparing':return self.rebuild_context(name)
        from group_planner import rebuild_context_digest,load_rebuild_context
        context=read(generation/'context.json')
        if context.get('context_sha256')!=rebuild_context_digest(context) or context['context_sha256']!=state['context_sha256']:
            raise ValueError('Rebuild transaction context changed: '+name)
        archive_identity=rebuild_context_digest({key:state[key] for key in ('artifacts','evidence','previous_station')})
        if archive_identity!=context.get('archive_manifest_sha256'):
            raise ValueError('Rebuild archival transaction changed: '+name)
        for relative,digest in context['implementation_sha256'].items():
            if file_sha256(SOURCE_ROOT/'scripts'/relative)!=digest:
                raise ValueError('Rebuild implementation changed during archival: '+relative)
        for item in state['artifacts']:
            source=Path(item['source']);destination=Path(item['destination'])
            if destination.exists() or destination.is_symlink():
                if source.exists() or source.is_symlink() or rebuild_tree(destination)!=item['manifest']:
                    raise ValueError('Ambiguous or altered rebuild archival: '+str(destination))
            else:
                if rebuild_tree(source)!=item['manifest']:raise ValueError('Rebuild source changed: '+str(source))
                source.rename(destination)
        item=state['evidence'];destination=Path(item['destination'])
        if not destination.exists():
            if rebuild_tree(item['source'])!=item['manifest']:raise ValueError('Failure evidence changed: '+name)
            temporary=destination.with_suffix('.copy.tmp');check_real_path(temporary)
            with Path(item['source']).open('rb') as source, temporary.open('wb') as target:shutil.copyfileobj(source,target)
            if rebuild_tree(temporary)!=item['manifest']:raise ValueError('Failure evidence copy changed: '+name)
            temporary.rename(destination)
        if rebuild_tree(destination)!=item['manifest']:raise ValueError('Archived failure evidence changed: '+name)
        master=read(ROOT/'configs/echo_config.json');station=master.get('stations',{}).get(name)
        if station is not None:
            if station!=state['previous_station']:raise ValueError('Unexpected station during rebuild: '+name)
            del master['stations'][name];save(ROOT/'configs/echo_config.json',master)
        if config_identity(master,name)!=context['search_config_identity']:
            raise ValueError('Fresh rebuild search configuration changed: '+name)
        load_rebuild_context(generation/'context.json',episode=name,seed=context['seed'])
        state.update(status='ready',archived_unix=time.time());save(generation/'state.json',state)
        return context

    def planned_resume_candidate(self,number):
        """Light scheduling check, NEVER a replacement for the final barrier.

        Read manifests and stat RGB, but defer pixel hashing/decoding and plan
        geometry to ordinary stage verification. This only keeps already-passed
        rendered plans out of the work queue; it cannot authorize production.
        """
        if not (getattr(self.args,'planning_root',None) is not None
                and getattr(self.args,'render_qualified_planning',False)):
            return self.phase_ready(number,'plan')
        name=f'episode_{number:06d}';folder=self.job/name;data=_directory(ROOT,'data')/name
        try:
            from render_planning import VERSION,capture_sources,digest
            receipts=read(folder/'phase_state.json',{});receipt=receipts.get('plan',{})
            capture=receipts.get('capture',{});qpath=folder/'render_qualification.json'
            q=read(qpath,{})
            if (receipt.get('status')!='passed' or capture.get('status')!='passed'
                    or q.get('version')!=VERSION or q.get('status')!='passed' or q.get('episode')!=name):return False
            inputs=q['inputs']
            # Historical capture-source migrations use their existing complete
            # authentication, not a new lightweight compatibility shortcut.
            if inputs['capture_sources']!=capture_sources(SOURCE_ROOT):
                return self.phase_ready(number,'plan')
            plan_path=_directory(ROOT,'plans')/(name+'.json');plan=read(plan_path)
            meta=read(data/'metadata.json');rows=[json.loads(s) for s in (data/'frames.jsonl').read_text().splitlines()]
            expected=len(plan['frames']);report=read(folder/'validation/dataset_validation.json')
            if (expected<2 or inputs['frames']!=expected or receipt['frames']!=expected or capture['frames']!=expected
                    or meta.get('status')!='complete' or meta.get('frame_count')!=expected or len(rows)!=expected
                    or [r['frame_idx'] for r in rows]!=list(range(expected)) or not report.get('passed')
                    or report.get('frame_count')!=expected):return False
            paths={'plan_sha256':plan_path,'metadata_sha256':data/'metadata.json','frames_sha256':data/'frames.jsonl',
                   'validation_sha256':folder/'validation/dataset_validation.json','image_settings_sha256':ROOT/'configs/airsim_settings.json'}
            if any(file_sha256(path)!=inputs[key] for key,path in paths.items()):return False
            qualification_sha=file_sha256(qpath)
            config,_=self.episode_echo_config(name)
            if (receipt['inputs'].get('plan')!=inputs['plan_sha256']
                    or receipt['inputs'].get('radar_config')!=config_identity(config,name)
                    or receipt['inputs'].get('render_qualification')!=qualification_sha
                    or capture['inputs'].get('render_qualification')!=qualification_sha
                    or inputs['policy_sha256']!=digest(plan['metadata']['render_quality_policy'])
                    or inputs['capture_render_settings']!=meta['capture_render_settings']):return False
            names=[row['rgb_path'] for row in rows]
            if len(set(names))!=expected or set(names)!=set(inputs['rgb']):return False
            for relative in names:
                path=data/relative;check_real_path(path)
                if (Path(relative).is_absolute() or '..' in Path(relative).parts or not path.is_file()
                        or not path.resolve().is_relative_to(data.resolve())
                        or path.stat().st_size!=inputs['rgb'][relative]['bytes']):return False
            if {str(p.relative_to(data)) for p in (data/'rgb').iterdir() if p.is_file()}!=set(names):return False
            return True
        except (OSError,ValueError,RuntimeError,KeyError,TypeError,IndexError,AttributeError):return False

    def reusable_capture_check(self,name):
        """Reuse a fully checked capture proof only while all bound stats match."""
        if getattr(self.args,'production_root',None) is None:return False
        key=(os.getpid(),str(ROOT),str(self.job),name,'capture')
        previous=_READY_CHECKS.get(key)
        if previous is None:return False
        try:return previous==_ready_stamp(ROOT,self.job,name)
        except (OSError,ValueError,RuntimeError,KeyError,TypeError):return False

    def phase_ready(self,number,phase):
        name=f'episode_{number:06d}'
        try:
            cacheable=(getattr(self.args,'production_root',None) is not None and phase in ('plan','capture','echo')
                and (self.job/name/'render_qualification.json').is_file())
            if phase=='echo' and rebuild_state(self.job,name) is not None:cacheable=False
            if cacheable:
                from plan_validation import capture_requires_depth
                cacheable=not capture_requires_depth(read(_directory(ROOT,'data')/name/'metadata.json'))
            key=(os.getpid(),str(ROOT),str(self.job),name,phase)
            stamp_function=_echo_stamp if phase=='echo' else _ready_stamp
            stamp=stamp_function(ROOT,self.job,name) if cacheable else None
            cache_schema='production_echo_stat_resume_v1' if phase=='echo' else 'production_phase_stat_resume_v2'
            if cacheable and _READY_CHECKS.get(key)==stamp:return True
            persistent=cacheable and not getattr(self.args,'status',False)
            if persistent:
                from render_planning import digest,resume_check_matches,save_resume_check
                signature=digest(stamp);cache=self.job/name/'resume_checks'/f'{phase}.json'
                if resume_check_matches(cache,cache_schema,signature):
                    _cache_put(_READY_CHECKS,key,stamp)
                    return True
            receipt=read(self.job/name/'phase_state.json',{}).get(phase,{})
            if (receipt.get('status')!='passed' or receipt.get('inputs')!=self.receipt_inputs(name,phase)
                    or any(value is None for value in receipt.get('inputs',{}).values())):return False
            outputs=(self.qualified_capture_outputs(name) if cacheable and phase=='capture' else None)
            if outputs is None:outputs=self.phase_outputs(name,phase)
            passed=(receipt.get('frames')==outputs['frames']
                and (receipt.get('outputs') is None or receipt['outputs']==outputs))
            if passed and cacheable:
                if stamp!=stamp_function(ROOT,self.job,name):
                    raise ValueError('Stage inputs changed during full validation')
                _cache_put(_READY_CHECKS,key,stamp)
                if persistent:save_resume_check(cache,cache_schema,signature)
            return passed
        except (OSError,ValueError,RuntimeError,KeyError,TypeError,IndexError,AttributeError,EOFError):return False

    def qualified_capture_outputs(self,name):
        """Summarize the same bytes already accepted by rendered-capture QA.

        This is a content-bound proof, never just a 'passed' flag. The verifier
        checks every RGB identity (or its exact file-attribute cache), the plan,
        camera metadata, frame inventory and frozen quality/geometry sources.
        Changed legacy validator sources and depth captures retain full checks.
        """
        from render_planning import verify_qualification,capture_sources
        from plan_validation import capture_requires_depth
        folder=self.job/name;data=_directory(ROOT,'data')/name
        if getattr(self.args,'production_root',None) is None or rebuild_state(self.job,name) is not None:
            return None
        meta=read(data/'metadata.json')
        if capture_requires_depth(meta):return None
        qualification=verify_qualification(ROOT,name,folder,SOURCE_ROOT,allow_resume=True)
        inputs=qualification['inputs']
        if inputs.get('capture_sources')!=capture_sources(SOURCE_ROOT):return None
        plan_path=_directory(ROOT,'plans')/(name+'.json');plan=read(plan_path)
        frames=plan['frames'];expected=len(frames)
        rows=[json.loads(line) for line in (data/'frames.jsonl').read_text().splitlines() if line.strip()]
        report=read(folder/'validation/dataset_validation.json',{})
        if (expected<2 or inputs['frames']!=expected or len(rows)!=expected
                or any(row.get('frame_idx')!=i for i,row in enumerate(frames))
                or any(row.get('frame_idx')!=i for i,row in enumerate(rows))
                or meta.get('status')!='complete' or meta.get('frame_count')!=expected
                or report.get('passed') is not True or report.get('episode_count')!=1
                or report.get('frame_count')!=expected or len(report.get('episodes',[]))!=1
                or report['episodes'][0].get('episode')!=name or report['episodes'][0].get('passed') is not True
                or len({row['rgb_path'] for row in rows})!=expected
                or {row['rgb_path'] for row in rows}!=set(inputs['rgb'])):
            raise ValueError(name+': qualified capture summary no longer matches the original payload')
        files={}
        for path,key in ((plan_path,'plan_sha256'),(data/'metadata.json','metadata_sha256'),
                         (data/'frames.jsonl','frames_sha256')):
            actual=file_sha256(path)
            if actual!=inputs[key]:raise ValueError(name+': qualified capture input changed')
            files[str(path)]=actual
        for relative,item in inputs['rgb'].items():files[str(data/relative)]=item['sha256']
        return dict(version=1,frames=expected,files=files)

    def echo_outputs(self,name):
        """Consume the just-completed generator check, or validate IQ once.

        A report/complete flag alone cannot enter the no-reread branch. Only
        the successful check-only command bounded by identical before/after
        payload snapshots authorizes it, in this worker invocation.
        """
        capture=self.qualified_capture_outputs(name)
        if capture is None:capture=self.phase_outputs(name,'capture')
        output=echo_path(_directory(ROOT,'data'),name)
        stamp=_echo_payload_stamp(ROOT,self.job,name)
        proof=getattr(self,'_verified_echo_payload',None)
        verified=(proof is not None and proof[0]==name and _same_echo_payload(proof[1],stamp))
        meta=read(output/'metadata.json');rows=[json.loads(line) for line in (output/'frames.jsonl').read_text().splitlines() if line.strip()]
        captured=[json.loads(line) for line in (_directory(ROOT,'data')/name/'frames.jsonl').read_text().splitlines() if line.strip()]
        if len(rows)!=capture['frames'] or len(captured)!=len(rows):raise ValueError(name+': IQ/capture frame count differs')
        shape=meta.get('provenance',{}).get('config',{}).get('iq_shape')
        if not isinstance(shape,list) or not shape or any(type(n) is not int or n<=0 for n in shape):
            raise ValueError(name+': missing IQ shape')
        files=dict(capture['files'])
        for relative in ('metadata.json','frames.jsonl'):files[str(output/relative)]=file_sha256(output/relative)
        if meta.get('frames_sha256')!=files[str(output/'frames.jsonl')]:raise ValueError(name+': IQ manifest hash differs')
        optical=getattr(self.args,'observer_reference','body')=='camera_optical_center'
        for row,frame in zip(rows,captured):
            path=output/row['iq_path'];expected=row.get('iq_sha256')
            if not isinstance(expected,str) or len(expected)!=64:raise ValueError(name+': missing IQ checksum')
            if not verified:
                import numpy as np
                raw=path.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError(name+': IQ checksum differs')
                iq=np.load(io.BytesIO(raw),allow_pickle=False)
                if tuple(iq.shape)!=tuple(shape) or iq.dtype!=np.dtype('complex64') or not np.isfinite(iq).all():
                    raise ValueError(name+': invalid IQ shape, dtype or values')
            position=frame['camera']['camera_position_ned'] if optical else frame['observer']['position_ned']
            if row.get('observer_reference',{}).get('position_ned_m')!=position:raise ValueError(name+': IQ observer reference differs')
            files[str(path)]=expected
        if not _same_echo_payload(stamp,_echo_payload_stamp(ROOT,self.job,name)):
            raise ValueError(name+': inputs changed during IQ verification')
        return dict(version=1,frames=len(rows),files=files)

    def phase_outputs(self,name,phase):
        """Reopen real stage payloads; a receipt or directory alone is insufficient."""
        if (phase=='echo' and getattr(self.args,'production_root',None) is not None
                and (self.job/name/'render_qualification.json').is_file()
                and rebuild_state(self.job,name) is None):
            return self.echo_outputs(name)
        plan_path=_directory(ROOT,'plans')/(name+'.json');check_real_path(plan_path)
        plan=read(plan_path)
        frames=plan['frames'];expected=len(frames)
        if expected<2 or any(row.get('frame_idx')!=index for index,row in enumerate(frames)):
            raise ValueError(name+': incomplete or unordered plan')
        from plan_validation import validate_plan,capture_requires_depth
        if plan.get('metadata',{}).get('motion_policy',{}).get('version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1'):
            _validate_plan_once(plan_path,plan)
        files={str(plan_path):file_sha256(plan_path)}
        if phase=='plan':return dict(version=1,frames=expected,files=files)
        data=_directory(ROOT,'data')/name;meta=read(data/'metadata.json')
        rows=[json.loads(line) for line in (data/'frames.jsonl').read_text().splitlines() if line.strip()]
        report=read(self.job/name/'validation/dataset_validation.json',{})
        if (meta.get('status')!='complete' or meta.get('frame_count')!=expected or len(rows)!=expected
                or not report.get('passed') or report.get('episode_count')!=1 or report.get('frame_count')!=expected
                or len(report.get('episodes',[]))!=1 or report['episodes'][0].get('episode')!=name
                or not report['episodes'][0].get('passed')
                or any(row.get('frame_idx')!=i for i,row in enumerate(rows))):
            raise ValueError(name+': incomplete capture or failed validation')
        _validation_stamp()
        def payload(path,owner):
            check_real_path(path)
            if not path.is_file() or not path.resolve().is_relative_to(owner.resolve()):
                raise ValueError('Missing payload or path escapes its episode: '+str(path))
            raw=path.read_bytes();files[str(path)]=hashlib.sha256(raw).hexdigest()
            return raw
        for relative in ('metadata.json','frames.jsonl'):payload(data/relative,data)
        for row in rows:
            path=data/row['rgb_path'];check_real_path(path)
            if not path.is_file() or not path.resolve().is_relative_to(data.resolve()):
                raise ValueError('Missing payload or path escapes its episode: '+str(path))
            width=meta.get('image_width',meta.get('resolution',[None,None])[0])
            height=meta.get('image_height',meta.get('resolution',[None,None])[1])
            files[str(path)]=_validated_rgb(path,width,height)
            if capture_requires_depth(meta):
                from validate_dataset import validated_depth
                path=data/row['depth_path'];payload(path,data);validated_depth(path,meta)
        if phase=='capture':return dict(version=1,frames=expected,files=files)
        import numpy as np
        output=echo_path(_directory(ROOT,'data'),name);echo_meta=read(output/'metadata.json')
        echoes=[json.loads(line) for line in (output/'frames.jsonl').read_text().splitlines() if line.strip()]
        if (echo_meta.get('status')!='complete' or echo_meta.get('frame_count')!=expected
                or echo_meta.get('planned_frame_count')!=expected or len(echoes)!=expected):
            raise ValueError(name+': incomplete IQ output')
        for relative in ('metadata.json','frames.jsonl'):payload(output/relative,output)
        shape=echo_meta.get('provenance',{}).get('config',{}).get('iq_shape')
        if shape is None:raise ValueError(name+': IQ configuration is missing its shape')
        optical=getattr(self.args,'observer_reference','body')=='camera_optical_center'
        for index,(row,capture) in enumerate(zip(echoes,rows)):
            if row.get('frame_idx')!=index or row.get('iq_path')!=f'iq/frame_{index:05d}.npy':
                raise ValueError(name+': missing or unordered IQ frame')
            path=output/row['iq_path'];raw=payload(path,output)
            if files[str(path)]!=row.get('iq_sha256'):raise ValueError(name+': IQ checksum differs')
            iq=np.load(io.BytesIO(raw),allow_pickle=False)
            if tuple(iq.shape)!=tuple(shape) or iq.dtype!=np.dtype('complex64') or not np.isfinite(iq).all():
                raise ValueError(name+': invalid IQ shape, dtype or values')
            position=capture['camera']['camera_position_ned'] if optical else capture['observer']['position_ned']
            if row.get('observer_reference',{}).get('position_ned_m')!=position:
                raise ValueError(name+': IQ observer reference differs from the requested point')
        return dict(version=1,frames=expected,files=files)

    def echo_generator_script(self):
        return ('scripts/optical_echoes.py' if getattr(self.args,'observer_reference','body')=='camera_optical_center'
            else 'scripts/generate_observer_echoes.py')

    def verified_echo_receipt_inputs(self,name,stamp):
        # The successful generator check authenticated this exact provenance.
        # Reconstruct the same scoped config as select_episode_config without
        # launching a second CPU provenance verifier for the same bytes.
        proof=getattr(self,'_verified_echo_payload',None)
        if proof is None or proof[0]!=name or not _same_echo_payload(proof[1],stamp):return None
        output=echo_path(_directory(ROOT,'data'),name)
        config=copy.deepcopy(read(output/'metadata.json').get('provenance',{}).get('config'))
        if not isinstance(config,dict) or not isinstance(config.get('station'),dict):return None
        station=config.pop('station');config.update(station_defaults=station,stations={name:station})
        data=_directory(ROOT,'data')/name;folder=self.job/name
        paths=dict(plan=_directory(ROOT,'plans')/(name+'.json'),metadata=data/'metadata.json',
            frames=data/'frames.jsonl',validation=folder/'validation/dataset_validation.json',
            render_qualification=folder/'render_qualification.json')
        inputs={key:file_sha256(path) for key,path in paths.items()}
        inputs['radar_config']=config_identity(config,name)
        return inputs

    def record_phase(self,name,phase,**values):
        path=self.job/name/'phase_state.json'
        state=read(path,{})
        reusable_echo=(phase=='echo' and getattr(self.args,'production_root',None) is not None
            and (self.job/name/'render_qualification.json').is_file() and rebuild_state(self.job,name) is None)
        before=_echo_payload_stamp(ROOT,self.job,name) if reusable_echo else None
        inputs=self.verified_echo_receipt_inputs(name,before) if reusable_echo else None
        if inputs is None:inputs=self.receipt_inputs(name,phase)
        if any(value is None for value in inputs.values()):
            raise RuntimeError(f'{name}: cannot record passing {phase} receipt with invalid inputs/config')
        outputs=(self.qualified_capture_outputs(name) if phase=='capture' else None)
        if outputs is None:outputs=self.phase_outputs(name,phase)
        if reusable_echo and not _same_echo_payload(before,_echo_payload_stamp(ROOT,self.job,name)):
            raise ValueError(name+': IQ changed before receipt commit')
        state[phase]=dict(status='passed',finished_unix=time.time(),inputs=inputs,outputs=outputs,**values)
        save(path,state)
        if reusable_echo:
            from render_planning import digest,save_resume_check
            stamp=_echo_stamp(ROOT,self.job,name)
            if not _same_echo_payload(before,stamp[0]):raise ValueError(name+': IQ changed during receipt commit')
            save_resume_check(self.job/name/'resume_checks/echo.json','production_echo_stat_resume_v1',digest(stamp))
            _cache_put(_READY_CHECKS,(os.getpid(),str(ROOT),str(self.job),name,'echo'),stamp)
        return state[phase]

    def episode(self,number,phase='all'):
        if phase not in ('all','plan','capture','echo'):raise ValueError('Unknown build phase')
        if getattr(self.args,'planning_root',None) is not None and phase!='plan':
            raise RuntimeError('An isolated planning workspace cannot capture or generate IQ')
        if getattr(self.args,'production_root',None) is not None and phase in ('all','plan'):
            raise RuntimeError('Production episode execution requires explicit capture or echo; no implicit planning')
        if getattr(self.args,'correct_reference_centers',False) and phase in ('all','capture'):
            raise RuntimeError('Image-preserving reference correction permits echo workers, never capture/all episode execution')
        name=f'episode_{number:06d}';folder=self.job/name;folder.mkdir(exist_ok=True)
        from render_planning import enabled as render_enabled
        if render_enabled(self.args):
            from render_planning import resume_rejection
            rejection=resume_rejection(self,ROOT,name,folder)
            if rejection is not None and rejection.get('status')=='complete' and not rejection.get('resampled'):
                raise RuntimeError('Rendered-quality scene-slot draw budget exhausted: '+name)
        self.update(current_episode=name,stage='plan' if phase=='all' else phase)
        if shutil.disk_usage(ROOT).free < self.args.reserve_gib*1024**3+8*1024**3:
            raise OSError('Disk free space reached the configured reserve; no new episode started')
        plan=_directory(ROOT,'plans')/(name+'.json')
        capture_meta=read(_directory(ROOT,'data')/name/'metadata.json',{})
        if capture_meta.get('status')=='complete':
            preserved_plan=read(plan)
            if preserved_plan is None:
                raise RuntimeError('Complete capture requires its original plan: '+str(plan))
            camera=preserved_plan['metadata']
            width,height,hfov=camera['image_width'],camera['image_height'],camera['hfov_deg']
        else:
            config=read(ROOT/'configs/dataset_config.json')
            width,height=config['resolution'];hfov=config['fov_deg']
        # Do not exclude previously-used frame counts: a large dataset naturally
        # contains repeated lengths; seeds, trajectories and models remain distinct.
        if phase in ('all','plan'):
            echo_config=self.prepare_echo_config(name,folder)
            command=[PYTHON,'-u','scripts/group_planner.py','--start',str(number),'--count','1',
                '--attempts',str(self.args.attempts),'--width',str(width),'--height',str(height),
                '--hfov',str(hfov),'--echo-config',str(echo_config),'--no-progress']
            if getattr(self.args,'planning_root',None) is not None:
                command.extend(['--output-dir',str(_directory(ROOT,'plans')),'--plot-dir',str(_directory(ROOT,'previews'))])
            self.command('plan',command,folder,7200)
            if not render_enabled(self.args):self.publish_echo_station(name,echo_config)
        elif not plan.is_file():
            raise RuntimeError(f'{phase} requires an existing plan; no implicit planning: {plan}')
        planned=read(plan);expected=len(planned['frames'])
        context=self.rebuild_context(name)
        if context is not None:
            from group_planner import rebuild_context_identity
            if planned['metadata'].get('rebuild_context')!=rebuild_context_identity(context):
                raise ValueError('Plan does not belong to the active rebuild generation: '+name)
        if len(set(planned['metadata'].get('member_asset_ids',[])))!=1 or planned['metadata'].get('asset_selection_policy')!='one_model_per_episode' or planned['metadata'].get('map_boundary',{}).get('horizontal_margin_m',0)<100:
            raise RuntimeError('Rebuild requires one model per group and a 100m horizontal map margin')
        if planned['metadata'].get('motion_policy',{}).get('version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1'):
            from plan_validation import validate_plan
            _validate_plan_once(plan,planned)
        else:
            if planned['metadata'].get('group_size_policy')!='fixed_per_formation':
                raise RuntimeError('Rebuild requires fixed per-formation member counts')
            if planned['metadata'].get('formation_spacing_policy')!='fixed_nearest_neighbor_5m' or planned['metadata'].get('formation_geometry_version')!='fixed_spacing_v1':
                raise RuntimeError('Rebuild requires actual nearest-neighbor distance fixed at 5m')
        if not planned['metadata'].get('member_asset_ids'):
            raise RuntimeError('This build requires frozen UAV1..UAV20 model IDs')
        if phase in ('all','plan') and render_enabled(self.args):
            from render_planning import qualify
            if not isinstance(planned['metadata'].get('render_quality_policy'),dict):
                raise ValueError('Rendered planning requires a frozen render_quality_policy on the candidate')
            receipt=qualify(self,ROOT,name,folder,PYTHON,SOURCE_ROOT)
            self.publish_echo_station(name,echo_config)
            self.record_phase(name,'capture',frames=expected,render_qualified=True)
            self.record_phase(name,'plan',frames=expected,render_qualified=True)
            return dict(status='planned',stage='plan',frames=expected,render_qualified=True,
                captured_frames=expected,render_qualification=str(folder/'render_qualification.json'))
        if phase in ('all','plan'):
            self.record_phase(name,'plan',frames=expected)
        if phase=='plan':return dict(status='planned',stage='plan',frames=expected)
        echo_config=self.prepare_echo_config(name,folder)
        data=_directory(ROOT,'data')/name
        if phase in ('all','capture'):
            validate_frozen_plan(planned,name,read(echo_config))
            self.archive_partial(name,folder)
            meta=read(data/'metadata.json',{})
            if meta.get('status')!='complete':
                if (data.exists() or data.is_symlink()) and not is_preview_only_output(data):
                    raise RuntimeError('Unrelated output exists: '+str(data))
                save(folder/'capture_owned.json',dict(output=str(data),created_unix=time.time()))
                self.command('capture',[PYTHON,'-u','scripts/run_batch.py','--start',str(number),'--count','1',
                    '--root',str(ROOT),'--plan-dir',str(_directory(ROOT,'plans')),'--data-dir',str(_directory(ROOT,'data')),
                    '--launch-scene','--no-progress'],folder,1200)
        elif capture_meta.get('status')!='complete' or capture_meta.get('frame_count')!=expected:
            raise RuntimeError('echo requires a complete capture; no implicit simulator execution: '+str(data))
        # A phase receipt cannot prove the image files are still intact hours
        # later. Re-open and validate all images again before echo synthesis.
        self.command('validate',[PYTHON,'-u','scripts/validate_dataset.py','--episode',name,
            '--data-dir',str(_directory(ROOT,'data')),'--report-dir',str(folder/'validation'),'--no-progress','--no-preview'],folder,600)
        actual=read(data/'metadata.json',{})
        validation=read(folder/'validation/dataset_validation.json',{})
        if actual.get('status')!='complete' or actual.get('frame_count')!=expected or not validation.get('passed'):
            raise RuntimeError('Capture is not fully validated')
        self.record_phase(name,'capture',frames=expected)
        if getattr(self.args,'production_root',None) is None:
            relocate_plan_preview(ROOT,name,plan_path=plan)
        else:
            # Retain the protected original preview; publish a separate copy.
            preview=_directory(ROOT,'previews')/(name+'_plan.png')
            if preview.exists():
                destination=data/'trajectory_plan.png';check_real_path(destination)
                if destination.exists():
                    if file_sha256(destination)!=file_sha256(preview):raise ValueError('Different captured plan preview: '+name)
                else:
                    with destination.open('xb') as output,preview.open('rb') as source:shutil.copyfileobj(source,output)
        if phase=='capture':return dict(status='captured',stage='capture',frames=expected,
            validation=str(folder/'validation/dataset_validation.json'))
        echo_output=self.echo_output_root(name)
        self.command('echo',[PYTHON,'-u',self.echo_generator_script(),'--data-dir',str(_directory(ROOT,'data')),
            '--episode',name,'--config',str(echo_config),'--output-dir',str(echo_output),
            '--workers','1','--report-dir',str(folder),'--reserve-gib',str(self.args.reserve_gib),'--no-progress'],folder,1800)
        # One full generator verification, reused by receipt creation and later
        # dispatch/barriers only while every bound input remains unchanged.
        self._verified_echo_payload=None
        snapshot_root=getattr(self,'active_output',echo_output)
        track_verification=(getattr(self.args,'production_root',None) is not None
            and (folder/'render_qualification.json').is_file() and rebuild_state(self.job,name) is None)
        before=(_echo_payload_stamp(ROOT,self.job,name,echo_path(snapshot_root,name)) if track_verification else None)
        self.command('verify_echo',[PYTHON,'-u',self.echo_generator_script(),'--data-dir',str(_directory(ROOT,'data')),
            '--episode',name,'--config',str(echo_config),'--output-dir',str(echo_output),
            '--workers','1','--report-dir',str(folder),'--reserve-gib',str(self.args.reserve_gib),'--check-only','--no-progress'],folder,600)
        self.publish_echo_output(name,echo_output)
        if track_verification:
            after=_echo_payload_stamp(ROOT,self.job,name)
            if not _same_echo_payload(before,after):raise ValueError(name+': IQ changed during generator verification/publication')
            self._verified_echo_payload=(name,after)
        actual=read(data/'metadata.json');echo=read(echo_path(_directory(ROOT,'data'),name)/'metadata.json')
        validation=read(folder/'validation/dataset_validation.json')
        if actual.get('status')!='complete' or actual.get('frame_count')!=expected or not validation['passed']:
            raise RuntimeError('Capture is not fully validated')
        if echo.get('status')!='complete' or echo.get('frame_count')!=expected:
            raise RuntimeError('Echo count/status mismatch')
        result=dict(status='complete',frames=expected,member_asset_ids=actual['member_asset_ids'],
            group_asset_id=actual['group_asset_id'],
            minimum_planned_boundary_clearance_m=planned['metadata']['map_boundary_quality']['minimum_horizontal_envelope_clearance_m'],
            completed_unix=time.time(),validation=str(folder/'validation/dataset_validation.json'))
        self.record_phase(name,'echo',frames=expected)
        save(folder/'complete.json',result)
        return result



def main():
    from build_dataset_parallel import main as staged_main
    return staged_main()
if __name__=='__main__':raise SystemExit(main())
