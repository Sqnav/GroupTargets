#!/usr/bin/env python3
"""Durable barriers: planning, capture, direct mixed echoes and validation."""
from runtime_layout import directory as _directory
import argparse,ast,concurrent.futures,copy,fcntl,hashlib,json,os,queue,shutil,signal,subprocess,sys,threading,time
from contextlib import ExitStack
from pathlib import Path
import planning_resampling as resampling
from build_dataset import Builder,CaptureInfrastructureError,ROOT,SOURCE_ROOT,PYTHON,read,save,alive,write_episode_timing_summary,rebuild_state,stop_child
from formation_counts import formation_counts,formation_member_choices,STRUCTURES
from echo_config_compat import worker_echo_outputs,config_identity,echo_path,select_episode_config,read_episode_config
from plan_preview_paths import check_real_path,is_preview_only_output
from runtime_layout import canonical as _layout_path, equivalent as _layout_equal, under as _layout_under


SEARCH_FAILURES={'budget_exhausted','geometry_exhausted'}


class PlanningTaskQueue(queue.Queue):
    """Shared work with GPU-local recovery only for existing search cursors.

    A retry is classified again after its episode claim is released. A new
    frozen scenario has no cursor and is immediately eligible on any worker.
    Waiting workers stay alive while another worker can still enqueue retries.
    """
    def __init__(self,requirement,gpu_uuids):
        super().__init__()
        self.requirement=requirement;self.gpu_uuids=set(gpu_uuids)

    def put(self,number,block=True,timeout=None):
        required=self.requirement(number)
        if required is not None and required not in self.gpu_uuids:
            raise ValueError(f'Planning recovery GPU is unavailable for episode_{number:06d}: {required}')
        super().put((number,required),block,timeout)

    def get_for(self,gpu_uuid,timeout=.5):
        deadline=time.monotonic()+timeout
        with self.not_empty:
            while True:
                for index,(number,required) in enumerate(self.queue):
                    if required is None or required==gpu_uuid:
                        del self.queue[index];self.not_full.notify()
                        return number
                remaining=deadline-time.monotonic()
                if remaining<=0:raise queue.Empty
                self.not_empty.wait(remaining)


class VerificationProgress:
    """Small independent heartbeat, including checks before status initialization."""
    def __init__(self,root,stage,total):
        self.path=Path(root)/'reports/verification_progress.json'
        self.stage=stage;self.total=total;self.last=-float('inf')
        self.started=time.time();self.update(0)

    def update(self,completed):
        now=time.monotonic()
        if completed not in (0,self.total) and now-self.last<1:return
        self.last=now
        save(self.path,dict(stage=self.stage,total=self.total,completed=completed,
            status='complete' if completed==self.total else 'running',pid=os.getpid(),
            started_unix=self.started,updated_unix=time.time()))


def configure_planning_root(args):
    """Isolate plan artifacts while executing the shared, frozen source tree."""
    requested=getattr(args,'planning_root',None)
    if requested is None:return None
    if getattr(args,'render_qualified_planning',False) and (getattr(args,'compute_backend','cpu')!='cuda' or getattr(args,'planning_workers_per_gpu',1)!=1):
        raise ValueError('Rendered candidate planning requires CUDA and exactly one worker per GPU')
    if (args.phase!='plan' or any(getattr(args,key,None) for key in ('rebuild_all','batch_generation',
            'rebuild_failed','resume_rebuild','correct_reference_centers','restart_unfinished_planning',
            'preserve_planning_cursors','planning_restart_baseline','capture_runtime_baseline','echo_runtime_baseline'))):
        raise ValueError('--planning-root permits only phase=plan without rebuild, migration, capture or echo actions')
    requested=Path(requested).absolute();check_real_path(requested);requested=requested.resolve()
    if requested.is_relative_to(SOURCE_ROOT.parents[1]/'data'):
        raise ValueError('Planning workspace must not be inside the published dataset')
    if (requested==SOURCE_ROOT or SOURCE_ROOT.is_relative_to(requested)
            or requested.is_relative_to(SOURCE_ROOT)):
        raise ValueError('Independent planning root must use its real location outside the source tree')
    marker=requested/'planning_workspace.json'
    if not marker.exists() and requested.exists() and any(requested.iterdir()):
        raise ValueError('Refusing to adopt a nonempty directory without an isolated planning manifest')
    configuration=prepared_batch_configuration(SOURCE_ROOT)
    from render_planning import MODE,enabled
    rendered=enabled(args)
    contract=dict(version=1,mode=MODE if rendered else 'isolated_plan_only',source_root=str(SOURCE_ROOT),output_root=str(requested),
        start=args.start,count=args.count,configuration_sha256=batch_digest(configuration),
        implementation_identity=implementation_identity(SOURCE_ROOT))
    if getattr(args,'status',False) and not marker.exists():
        raise ValueError('Isolated planning root has not been initialized')
    requested.mkdir(parents=True,exist_ok=True)
    with (requested/'.planning_workspace.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=read(marker)
        if previous is not None and ({k:v for k,v in previous.items() if k!='status'}!=contract
                or previous.get('status') not in ('preparing','ready')):
            raise ValueError('Isolated planning source/config/range changed; refusing incompatible resume')
        if previous is None:save(marker,dict(contract,status='preparing'))
        if previous is None or previous['status']=='preparing':
            for name,value in configuration.items():
                destination=requested/'configs'/name;destination.parent.mkdir(parents=True,exist_ok=True)
                if name=='echo_config.json':save(destination,value)
                else:
                    temporary=destination.with_suffix(destination.suffix+'.tmp')
                    shutil.copyfile(SOURCE_ROOT/'configs'/name,temporary);temporary.replace(destination)
            for directory in ('plans','data','previews','reports','logs','runtime'):(requested/directory).mkdir(exist_ok=True)
            save(marker,dict(contract,status='ready'))
        elif prepared_batch_configuration(requested)!=configuration:
            raise ValueError('Frozen isolated planning configuration changed')
    global ROOT
    ROOT=requested
    import build_dataset
    build_dataset.ROOT=requested
    return contract


def batch_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def production_contract(root, *, resume=False):
    """Authenticate every original plan before explicitly beginning production.

    Planning and production have different software contracts. The old marker,
    receipts and status remain byte-for-byte evidence, never upgraded in place.
    The contract always protects the whole batch, including for a small smoke.
    Resume and publication may reuse exact file-bound content checks.
    """
    from render_planning import MODE,verify_qualification
    root=Path(root).resolve();marker=root/'planning_workspace.json';planning=read(marker,{})
    render_qualified=planning.get('mode')==MODE
    if (planning.get('version')!=1 or planning.get('mode') not in ('isolated_plan_only',MODE)
            or planning.get('status')!='ready' or not _layout_equal(planning.get('source_root'), SOURCE_ROOT)
            or not _layout_equal(planning.get('output_root'), root)
            or any(type(planning.get(k)) is not int or planning[k]<1 for k in ('start','count'))):
        raise ValueError('Production requires a complete, authenticated isolated planning workspace')
    job=_directory(root,'reports')/f"build_{planning['start']:06d}_{planning['count']}"
    status=read(job/'status.json',{})
    if (status.get('status')!='phase_complete' or status.get('phase_counts',{}).get('plan',{}).get('passed')!=planning['count']
            or status.get('start')!=planning['start'] or status.get('count')!=planning['count']):
        raise ValueError('Every original plan must have passed before starting production')
    configuration=prepared_batch_configuration(root)
    if (batch_digest(configuration)!=planning.get('configuration_sha256')
            or read(job/'configuration_at_start.json')!=configuration):
        raise ValueError('Original planning configuration changed')
    protected={}
    def protect(path):
        protected[str(path.relative_to(root))]=small_file_identity(path)
    for path in (marker,job/'status.json',job/'configuration_at_start.json'):protect(path)
    for name in configuration:protect(root/'configs'/name)
    from echo_config_compat import scope_episode_config,preserve_plan_range_policy
    master=read(root/'configs/echo_config.json');episodes={}
    progress=VerificationProgress(root,'resume_authenticate' if resume else 'authenticate',planning['count'])
    for number in range(planning['start'],planning['start']+planning['count']):
        name=f'episode_{number:06d}';path=_directory(root,'plans')/(name+'.json');protect(path)
        receipt_path=job/name/'phase_state.json';protect(receipt_path)
        plan=read(path);receipt=read(receipt_path,{}).get('plan',{})
        station=plan.get('metadata',{}).get('radar_station')
        config=preserve_plan_range_policy(scope_episode_config(master,name),plan)
        if (not isinstance(station,dict) or master.get('stations',{}).get(name)!=station
                or receipt.get('status')!='passed' or receipt.get('frames')!=len(plan['frames'])
                or receipt.get('inputs',{}).get('plan')!=protected[str(path.relative_to(root))]['sha256']
                or receipt.get('inputs',{}).get('radar_config')!=config_identity(config,name)
                or status.get('episodes',{}).get(name,{}).get('phases',{}).get('plan',{}).get('status')!='passed'):
            raise ValueError('Original plan/station/receipt mismatch: '+name)
        episodes[name]=dict(frames=len(plan['frames']),plan_receipt=receipt,
            sampling_assignment=plan.get('metadata',{}).get('sampling_assignment'))
        if render_qualified:
            qualification=verify_qualification(root,name,job/name,SOURCE_ROOT,allow_resume=resume)
            capture=read(receipt_path,{}).get('capture',{})
            qualification_path=job/name/'render_qualification.json'
            if (capture.get('status')!='passed' or capture.get('frames')!=len(plan['frames'])
                    or capture.get('inputs',{}).get('render_qualification')!=small_file_identity(qualification_path)['sha256']
                    or receipt.get('inputs',{}).get('render_qualification')!=small_file_identity(qualification_path)['sha256']):
                raise ValueError('Rendered planning lacks matching passing capture receipts: '+name)
            for file in [qualification_path,_directory(root,'data')/name/'metadata.json',_directory(root,'data')/name/'frames.jsonl',
                         job/name/'validation/dataset_validation.json',job/name/'render_validation.json']:
                protect(file)
            for relative,identity in qualification['inputs']['rgb'].items():
                # verify_qualification already read and SHA256-verified all RGB;
                # preserve those exact identities without a second full read.
                protected[str((_directory(root,'data')/name/relative).relative_to(root))]=copy.deepcopy(identity)
            episodes[name].update(capture_receipt=capture,render_qualification=qualification)
        progress.update(number-planning['start']+1)

    for path in sorted((_directory(root,'previews')).rglob('*')):
        check_real_path(path)
        if path.is_file():protect(path)
    software=implementation_identity(SOURCE_ROOT)
    # Freeze the production contract; this pipeline ends at validated mixed IQ.
    return dict(version=1,mode='isolated_production',source_root=str(SOURCE_ROOT),output_root=str(root),
        start=planning['start'],count=planning['count'],planning_job=str(job),
        planning_implementation_identity=planning['implementation_identity'],implementation_identity=software,
        configuration_sha256=planning['configuration_sha256'],protected_files=protected,episodes=episodes,
        planning_sampling_coverage=status.get('sampling_coverage'),render_qualified=render_qualified,
        transition='Explicit production entry: original planning evidence preserved; render-qualified RGB is reused unchanged when available')


def configure_production_root(args):
    requested=getattr(args,'production_root',None)
    if requested is None:return None
    if getattr(args,'render_qualified_planning',False):
        raise ValueError('Rendered qualification runs only in a new planning workspace; production reuses its accepted images')
    if (getattr(args,'planning_root',None) is not None or args.phase=='plan'
            or any(getattr(args,k,None) for k in ('rebuild_all','batch_generation','rebuild_failed','resume_rebuild',
                'correct_reference_centers','restart_unfinished_planning','preserve_planning_cursors',
                'planning_restart_baseline','capture_runtime_baseline','echo_runtime_baseline'))):
        raise ValueError('--production-root permits capture/echo/all only, without planning/rebuild/source-migration flags')
    requested=Path(requested).absolute();check_real_path(requested);requested=requested.resolve()
    if requested.is_relative_to(SOURCE_ROOT.parents[1]/'data'):
        raise ValueError('Production workspace must not be inside the published dataset')
    if (requested==SOURCE_ROOT or SOURCE_ROOT.is_relative_to(requested)
            or requested.is_relative_to(SOURCE_ROOT)):
        raise ValueError('Production output must be independent of protected canonical data/source paths')
    if not requested.is_dir():raise ValueError('Production root must already contain completed isolated plans')
    contract=production_contract(requested,resume=not getattr(args,'status',False))
    if args.start<contract['start'] or args.start+args.count>contract['start']+contract['count']:
        raise ValueError('Production selection falls outside the protected planning batch')
    marker=requested/'production_workspace.json'
    with (requested/'.production_workspace.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=read(marker)
        if previous is None:
            if getattr(args,'status',False):raise ValueError('Production workspace has not been initialized')
            save(marker,dict(contract,status='ready'))
        elif previous!=dict(contract,status='ready'):
            raise ValueError('Production source/config/protected planning artifacts changed; refusing incompatible resume')
    global ROOT
    ROOT=requested
    import build_dataset
    build_dataset.ROOT=requested
    args.production_contract=contract
    return contract


def capture_validation_identity(root,name):
    """Bind decoded capture files, including the plan, without decoding again."""
    root=Path(root);folder=_directory(root,'data')/name;frames=folder/'frames.jsonl'
    small=dict(plan=_directory(root,'plans')/(name+'.json'),metadata=folder/'metadata.json',frames=frames)
    metadata=read(small['metadata'])
    from plan_validation import capture_requires_depth
    rgb_only=not capture_requires_depth(metadata)
    files=list(small.values())
    for line in frames.read_text().splitlines():
        row=json.loads(line)
        if rgb_only and ('depth_path' in row or 'depth_preview_path' in row or 'depth_timestamp_ns' in row.get('camera',{})):
            raise ValueError('RGB-only capture unexpectedly declares depth')
        for key in (('rgb_path',) if rgb_only else ('rgb_path','depth_path')):
            if not isinstance(row.get(key),str):raise ValueError('Capture is missing required '+key)
            path=folder/row[key];check_real_path(path)
            if not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Capture image escaped episode')
            files.append(path)
    signature=[];latest=0
    for path in files:
        check_real_path(path);stat=path.stat()
        if not path.is_file():raise ValueError('Capture input is not a file')
        signature.append((str(path),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
        latest=max(latest,stat.st_mtime_ns,stat.st_ctime_ns)
    return dict(version='capture_files_stat_v1',signature=batch_digest(signature),latest_change_ns=latest,
        inputs={key:hashlib.sha256(path.read_bytes()).hexdigest() for key,path in small.items()})


def restored_capture_inputs(root,job,name,inherited):
    """Rebind RGB receipts to the already-authenticated production contract.

    Restoring a capture must not discover/prepare downstream IQ. The contract
    validated the plan and scoped RF settings; IQ provenance is independently
    checked by the echo stage. Revalidation may replace the production-side
    validation report, so still hash its actual current bytes here.
    """
    root,job=Path(root),Path(job);data=_directory(root,'data')/name
    paths=dict(plan=_directory(root,'plans')/(name+'.json'),metadata=data/'metadata.json',
        frames=data/'frames.jsonl',validation=job/name/'validation/dataset_validation.json',
        render_qualification=job/name/'render_qualification.json')
    inputs={key:small_file_identity(path)['sha256'] for key,path in paths.items()}
    inputs['radar_config']=inherited['plan_receipt']['inputs']['radar_config']
    return inputs


def small_file_identity(path):
    """Fingerprint small provenance/manifest inputs, never multi-GB IQ trees."""
    path=Path(path);check_real_path(path)
    if not path.is_file() or path.stat().st_size>64*1024**2:
        raise ValueError('Expected a small regular provenance file: '+str(path))
    return dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def prepared_batch_configuration(root):
    result={}
    for name in ('dataset_config.json','uav_appearance.json','uav_reference_centers.json','visibility_mesh_sources.json','echo_config.json','planning_search.json','airsim_settings.json'):
        path=Path(root)/'configs'/name
        if path.exists():
            check_real_path(path);result[name]=read(path)
    if not isinstance(result.get('echo_config.json'),dict):raise ValueError('Missing master echo config')
    result['echo_config.json']['stations']={}
    return result


def owned_builder_alive(pid,root,scripts=('build_dataset.py','build_dataset_parallel.py')):
    """A reused PID is not evidence that the original builder is running."""
    if type(pid) is not int or pid<=0 or pid==os.getpid():return False
    path=Path('/proc')/str(pid)
    try:
        if path.stat().st_uid!=os.getuid() or (path/'cwd').resolve()!=Path(root).resolve():return False
        arguments=(path/'cmdline').read_bytes().decode(errors='replace').split('\0')
        return any(str((Path(root)/arg).resolve() if not Path(arg).is_absolute() else Path(arg).resolve())
            in {str((Path(root)/'scripts'/name).resolve()) for name in scripts}
            for arg in arguments if arg)
    except OSError:return False


def implementation_identity(root):
    root=Path(root);processing=SOURCE_ROOT.parent/'BS_echo/scripts'
    # Search checkpoints bind every Python source, including the coordinator.
    paths=sorted((root/'scripts').rglob('*.py'))
    paths.extend(processing/name for name in ('spectra.py','process_echoes.py','plotting.py'))
    return {str(path):small_file_identity(path) for path in paths}


def planning_restart_sources(root):
    root=Path(root)
    return {str(path.relative_to(root)):small_file_identity(path)
            for path in sorted((root/'scripts').rglob('*.py'))}


def planning_history(folder,seed,offset):
    """Combine authenticated inherited feedback with this generation's new reports."""
    from planning_guidance import _checked_history,collect_history
    inherited=read(Path(folder)/'inherited_route_history.json')
    if inherited is None:return collect_history(folder,seed,offset)
    inherited=_checked_history(inherited,seed)
    found={row['candidate_index']:row for row in inherited['decisions'] if row['candidate_index']<=offset}
    for path in sorted(Path(folder).glob('joint_round_*.json')):
        report=read(path)
        if report.get('seed')!=seed:continue
        for rejection in report.get('rejections',[]):
            index=rejection.get('candidate_index');decision=rejection.get('route_guidance')
            if type(index) is not int or not 1<=index<=offset or decision is None:continue
            if index in found and found[index]!=decision:
                raise ValueError('Conflicting inherited route-guidance history at candidate '+str(index))
            found[index]=decision
    if set(found)!=set(range(1,offset+1)):
        raise ValueError('Inherited search has no complete route-guidance history')
    return _checked_history(dict(version=inherited['version'],seed=seed,
        decisions=[found[index] for index in range(1,offset+1)]),seed,offset)


def retained_capture_archive(root,job,name,retained,transaction):
    """Find the exact old partial capture after an owned capture retry.

    Completed captures remain immutable. A retry may move incomplete files,
    but every byte protected by the prior restart must survive in one archive.
    This proves preservation, not acceptance of the replacement capture.
    """
    data=_directory(Path(root),'data')/name;folder=Path(job)/name
    files=retained.get('data_files',{})
    metadata_identity=files.get(str(data/'metadata.json'))
    owned=read(folder/'capture_owned.json',{})
    if (metadata_identity is None or owned.get('output')!=str(data)
            or owned.get('created_unix',0)<=transaction.get('activated_unix',float('inf'))):
        raise ValueError('Retained data changed without an owned capture retry: '+name)
    for archive in sorted(folder.glob('incomplete_capture_*')):
        check_real_path(archive)
        metadata=archive/'metadata.json'
        if (not metadata.is_file() or small_file_identity(metadata)!=metadata_identity
                or read(metadata,{}).get('status')=='complete'):
            continue
        preserved={}
        for original,identity in files.items():
            path=archive/Path(original).relative_to(data)
            check_real_path(path)
            if not path.is_file() or small_file_identity(path)!=identity:break
            preserved[str(path)]=identity
        else:
            return dict(archive=str(archive),files=preserved,
                capture_owned=copy.deepcopy(owned))
    raise ValueError('Retained partial capture has no unchanged archive: '+name)


def prepare_planning_restart(root,job,state,whole_batch,args):
    """Activate audited unfinished searches without rewriting old checkpoints.

    Fresh algorithm upgrades reset cursors. The explicit configuration-scope
    transition instead preserves every committed RNG/candidate/history state.
    The journal precedes writes; a repeat resumes the same activated generation.
    """
    root=Path(root);job=Path(job);path=job/'planning_restart.json'
    check_real_path(path)
    current=implementation_identity(root);sources=planning_restart_sources(root)
    transaction=read(path);previous=None;capture_archives={}
    if transaction is not None:
        if (transaction.get('version')!=1 or transaction.get('start')!=args.start
                or transaction.get('count')!=args.count
                or transaction.get('whole_batch_transaction_id')!=whole_batch['transaction_id']
                or transaction.get('scenarios_sha256')!=whole_batch['scenarios_sha256']):
            raise ValueError('Planning restart range/config changed; original journal preserved')
        if transaction.get('status') not in ('preparing','active'):
            raise ValueError('Invalid planning restart journal')
        parent=transaction.get('previous_restart');parent_document=None
        if parent is not None:
            archive=job/'planning_restarts'/parent['restart_id']/'transaction.json'
            if Path(parent['journal'])!=archive or small_file_identity(archive)!=parent['identity']:
                raise ValueError('Previous planning restart archive changed')
            parent_document=read(archive)
        for name,retained in transaction['retained_plans'].items():
            if (small_file_identity(_directory(root,'plans')/(name+'.json'))!=retained['plan']
                    or read(job/name/'phase_state.json',{}).get('plan')!=retained['plan_receipt']):
                raise ValueError('Retained passing plan/receipt changed: '+name)
            for original,identity in retained.get('data_files',{}).items():
                check_real_path(Path(original))
                if not Path(original).is_file() or small_file_identity(original)!=identity:
                    capture_archives[name]=retained_capture_archive(root,job,name,retained,transaction)
                    break
        for original,identity in transaction.get('preserved_search_files',{}).items():
            if small_file_identity(original)!=identity:raise ValueError('Historical planning evidence changed: '+original)
        for name,item in transaction['episodes'].items():
            if (Path(item['search_folder'])!=job/name/'planning_generations'/transaction['restart_id']/'search'
                    or item['scenario_sha256']!=batch_digest(whole_batch['scenarios'][name])
                    or item['compute_affinity']!=state.get('compute_affinity',{}).get(name)):
                raise ValueError('Planning restart path/spec/GPU changed: '+name)
            migration=item.get('cursor_migration')
            if migration is not None and transaction['status']=='active':
                search=Path(item['search_folder'])
                for filename,key in (('inherited_route_history.json','history'),
                                     ('checkpoint_source_transition.json','transition')):
                    expected=migration.get(key)
                    if expected is not None and read(search/filename)!=expected:
                        raise ValueError('Planning cursor migration evidence changed: '+name)
        mapping=transaction.get('search_folders')
        if mapping is not None:
            names={f'episode_{i:06d}' for i in range(args.start,args.start+args.count)}
            if set(mapping)!=names:raise ValueError('Planning search mapping differs from the frozen job range')
            for name in names:
                if name in transaction['episodes']:expected=transaction['episodes'][name]['search_folder']
                elif parent_document is not None:
                    expected=parent_document.get('search_folders',{}).get(name,
                        parent_document.get('episodes',{}).get(name,{}).get('search_folder',str(job/name)))
                else:expected=str(job/name)
                if mapping[name]!=expected:raise ValueError('Retained planning search provenance changed: '+name)
        compatible=(transaction.get('new_implementation_identity')==current
                    and transaction.get('new_planning_sources')==sources)
        if compatible:
            if transaction['status']=='active':return transaction
        elif transaction['status']=='preparing':
            raise ValueError('Cannot change source during an uncommitted planning restart')
        else:
            # A new explicit invocation may supersede an activated generation,
            # but the old journal and source identities remain immutable evidence.
            previous=transaction;transaction=None
    if transaction is None:
        if (state.get('start')!=args.start or state.get('count')!=args.count
                or state.get('status') not in ('interrupted','incomplete','phase_complete')):
            raise ValueError('Planning restart requires the same stopped, unfinished batch')
        if owned_builder_alive(state.get('pid'),root):
            raise ValueError('Original builder is still running')
        for worker in state.get('workers',{}).values():
            if owned_builder_alive(worker.get('child_pid'),root,
                    ('group_planner.py','run_batch.py','generate_observer_echoes.py')):
                raise ValueError('An owned dataset child is still running')
        baseline=getattr(args,'planning_restart_baseline',None)
        if not baseline:raise ValueError('First planning restart requires --planning-restart-baseline')
        baseline=Path(baseline);check_real_path(baseline)
        old=state.get('implementation_identity')
        if not isinstance(old,dict) or not old:raise ValueError('Missing frozen implementation identity')
        if previous is not None and (old!=previous['new_implementation_identity']
                or state.get('planning_restart',{}).get('restart_id')!=previous['restart_id']):
            raise ValueError('Previous planning restart activation has not been committed to batch status')
        old_sources=planning_restart_sources(baseline)
        if not old_sources:raise ValueError('Planning restart baseline contains no Python sources')
        if previous is not None and old_sources!=previous['new_planning_sources']:
            raise ValueError('Baseline does not match the previous planning generation sources')
        for original,identity in old.items():
            original=Path(original)
            try:snapshot=baseline/original.relative_to(root)
            except ValueError:
                # A pre-edit processing snapshot may explicitly resolve to an
                # unchanged shared processing tree. Its recorded SHA must match.
                try:snapshot=baseline.parent/original.relative_to(root.parent)
                except ValueError:raise ValueError('Unknown baseline source: '+str(original))
                snapshot=snapshot.resolve()
            if small_file_identity(snapshot)!=identity:
                raise ValueError('Baseline does not match the frozen old implementation: '+str(original))
        preserve_cursors=bool(getattr(args,'preserve_planning_cursors',False))
        if preserve_cursors:
            from group_planner import CONFIGURATION_SCOPE_TRANSITION_SOURCES
            changed={key for key in set(old_sources)|set(sources) if old_sources.get(key)!=sources.get(key)}
            if set(old_sources)!=set(sources) or not changed or not changed<=CONFIGURATION_SCOPE_TRANSITION_SOURCES:
                raise ValueError('Cursor preservation is limited to the audited configuration-scope source changes')
            if previous is None:raise ValueError('Cursor preservation requires an activated prior planning generation')
        master=read(root/'configs/echo_config.json');retained={};restarted={};evidence={};search_folders={}
        preserved_captures={path:identity for item in capture_archives.values()
            for path,identity in item['files'].items()}
        if previous is not None:
            preserved_captures.update(previous.get('preserved_capture_files',{}))
        preserved_search=dict(preserved_captures)
        restart_id=str(time.time_ns());archive=job/'planning_restarts'/restart_id
        names=[f'episode_{i:06d}' for i in range(args.start,args.start+args.count)]
        for name in names:
            folder=job/name;plan=_directory(root,'plans')/(name+'.json');check_real_path(folder);check_real_path(plan)
            frozen=whole_batch['scenarios'][name];record=state.get('episodes',{}).get(name,{})
            previous_search=folder
            if previous is not None:
                previous_search=Path(previous.get('search_folders',{}).get(name,
                    previous.get('episodes',{}).get(name,{}).get('search_folder',str(folder))))
                check_real_path(previous_search)
            search_folders[name]=str(previous_search)
            receipt=read(folder/'phase_state.json',{}).get('plan',{})
            if plan.exists():
                identity=small_file_identity(plan);document=read(plan)
                per_episode,_=select_episode_config(root,job,name,master)
                redraw=resampling.load(folder,name,frozen)
                expected_scenario=redraw['draws'][-1]['scenario'] if redraw else frozen
                if (receipt.get('status')!='passed' or receipt.get('inputs')!=dict(
                        plan=identity['sha256'],radar_config=config_identity(per_episode,name))
                        or document.get('metadata',{}).get('seed')!=expected_scenario['seed']
                        or document.get('metadata',{}).get('scenario_spec')!=expected_scenario['scenario_spec']):
                    raise ValueError('Existing plan has no matching passing frozen receipt: '+name)
                data_files={}
                data=_directory(root,'data')/name;check_real_path(data)
                if data.exists():
                    for source in sorted(data.rglob('*')):
                        check_real_path(source)
                        if source.is_file():data_files[str(source)]=small_file_identity(source)
                retained[name]=dict(plan=identity,plan_receipt=receipt,data_files=data_files)
            else:
                if preserve_cursors and resampling.load(folder,name) is not None:
                    raise ValueError('Resampled scenarios require a fresh algorithm restart, not cursor migration')
                if receipt.get('status')=='passed' or any(record.get('phases',{}).get(p,{}).get('status')=='passed'
                        for p in ('capture','echo')) or (_directory(root,'data')/name/'metadata.json').exists():
                    raise ValueError('Unfinished planning has downstream output or a missing accepted plan: '+name)
                current_spec=read(folder/'frozen_scenario.json')
                if current_spec is not None and current_spec!=frozen:
                    raise ValueError('Unfinished episode changed its frozen scenario: '+name)
                search=folder/'planning_generations'/restart_id/'search';check_real_path(search)
                if search.exists():raise ValueError('Unjournaled planning generation already exists: '+name)
                restarted[name]=dict(search_folder=str(search),seed=frozen['seed'],
                    scenario_sha256=batch_digest(frozen),compute_affinity=copy.deepcopy(
                        state.get('compute_affinity',{}).get(name)),previous_record=copy.deepcopy(record),
                    previous_search_folder=str(previous_search))
                if preserve_cursors:
                    progress,_=planning_progress(previous_search,args.attempts,
                        strategy_revision=getattr(args,'search_strategy_revision',None),persist=False)
                    history=planning_history(previous_search,frozen['seed'],progress['candidate_offset'])
                    transition=None
                    resume=progress.get('resume_attempts_report')
                    if resume is not None:
                        from planning_guidance import load_attempt_checkpoint
                        checkpoint=load_attempt_checkpoint(resume)
                        if (checkpoint['seed']!=frozen['seed'] or checkpoint['scenario_spec']!=frozen['scenario_spec']
                                or checkpoint['candidate_offset']!=progress['candidate_offset']
                                or checkpoint['route_guidance_state'].get('history')!=history
                                or checkpoint['station_routes_state'] is not None):
                            raise ValueError('Source transition requires the original complete route-first cursor: '+name)
                        transition=dict(version=1,kind='configuration_scope_v1',episode=name,seed=frozen['seed'],
                            baseline_path=str(archive/'baseline'),old_planning_sources=old_sources,new_planning_sources=sources,
                            resume_report_path=str(resume),resume_report_identity=small_file_identity(resume),
                            checkpoint_state_sha256=checkpoint['state_sha256'],
                            compute_affinity=copy.deepcopy(restarted[name]['compute_affinity']))
                        preserved_search[str(resume)]=small_file_identity(resume)
                    restarted[name]['cursor_migration']=dict(planning_state=progress,history=history,transition=transition)
                search_folders[name]=str(search)
            for filename in ('timing.json','phase_state.json','planning_state.json','frozen_scenario.json','planning_resampling.json'):
                source=folder/filename
                if source.exists():evidence[str(source)]=dict(identity=small_file_identity(source),
                    snapshot=str(archive/'evidence'/name/filename))
            search_evidence={folder,previous_search}
            for parent in tuple(search_evidence):
                for child in parent.glob('resample_*'):
                    check_real_path(child)
                    if child.is_dir():search_evidence.add(child)
            for search_folder in search_evidence:
                for pattern in ('joint_round_*.json','route_guidance_*.json','plan.log','planning_state.json',
                                'resampled_scenario.json','resampling_context.json'):
                    for source in search_folder.glob(pattern):preserved_search[str(source)]=small_file_identity(source)
            if previous_search!=folder and (previous_search/'planning_state.json').exists():
                source=previous_search/'planning_state.json'
                evidence[str(source)]=dict(identity=small_file_identity(source),
                    snapshot=str(archive/'evidence'/name/'previous_search_state.json'))
        if not restarted:raise ValueError('No unfinished planning episodes require a restart')
        # Every algorithm transition retains the exact old source bytes as
        # recovery evidence. Fresh searches also need this after a temporary
        # pre-edit baseline has been removed; this does not preserve cursors.
        for relative,identity in old_sources.items():
            evidence[str(baseline/relative)]=dict(identity=identity,
                snapshot=str(archive/'baseline'/relative))
        status_path=job/'status.json'
        evidence[str(status_path)]=dict(identity=small_file_identity(status_path),snapshot=str(archive/'status_before.json'))
        transaction=dict(version=1,restart_id=restart_id,status='preparing',created_unix=time.time(),
            start=args.start,count=args.count,whole_batch_transaction_id=whole_batch['transaction_id'],
            scenarios_sha256=whole_batch['scenarios_sha256'],old_implementation_identity=old,
            new_implementation_identity=current,old_planning_sources=old_sources,new_planning_sources=sources,
            baseline_path=str(baseline),retained_plans=retained,episodes=restarted,evidence=evidence,
            generation_number=1 if previous is None else previous.get('generation_number',1)+1,
            search_folders=search_folders,
            retained_capture_archives=capture_archives,
            preserved_capture_files=preserved_captures,
            preserved_search_files=preserved_search,
            old_phase_runs=copy.deepcopy(state.get('phase_runs',{})),
            old_phase_run_history=copy.deepcopy(state.get('phase_run_history',[])),
            search_parameters={key:getattr(args,key) for key in ('attempts','planning_rounds','radar_candidates',
                'station_candidates','station_refinements')},
            cursor_preservation=preserve_cursors,
            policy=('Preserve committed attempts/RNG/candidate history under audited configuration-scope source transition'
                if preserve_cursors else 'Fresh search cursor only for unfinished original specs; old reports/checkpoints remain immutable evidence'))
        if previous is not None:
            destination=job/'planning_restarts'/previous['restart_id']/'transaction.json'
            check_real_path(destination);identity=small_file_identity(path)
            if destination.exists():
                if small_file_identity(destination)!=identity:raise ValueError('Archived planning journal differs from active predecessor')
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                temporary=destination.with_name(destination.name+'.tmp');check_real_path(temporary)
                shutil.copyfile(path,temporary)
                if small_file_identity(temporary)!=identity:raise ValueError('Planning journal copy changed')
                with temporary.open('rb') as handle:os.fsync(handle.fileno())
                temporary.replace(destination)
            transaction['previous_restart']=dict(restart_id=previous['restart_id'],
                journal=str(destination),identity=identity)
        save(path,transaction)
    # The transition has not started any worker. Interrupted preparation can be
    # repeated after either a copied snapshot or a created empty search folder.
    for original,item in transaction['evidence'].items():
        source=Path(original);snapshot=Path(item['snapshot']);check_real_path(snapshot)
        if snapshot.exists():
            if small_file_identity(snapshot)!=item['identity']:raise ValueError('Restart evidence snapshot changed: '+str(snapshot))
        else:
            if small_file_identity(source)!=item['identity']:raise ValueError('Restart evidence source changed: '+str(source))
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            temporary=snapshot.with_name(snapshot.name+'.tmp');check_real_path(temporary)
            shutil.copyfile(source,temporary)
            if small_file_identity(temporary)!=item['identity']:raise ValueError('Restart evidence copy changed')
            with temporary.open('rb') as handle:os.fsync(handle.fileno())
            temporary.replace(snapshot)
    for name,item in transaction['episodes'].items():
        search=Path(item['search_folder']);check_real_path(search);search.mkdir(parents=True,exist_ok=True)
        migration=item.get('cursor_migration')
        if migration is None:
            if any(search.iterdir()):raise ValueError('Uncommitted restart search directory is not empty: '+name)
        else:
            payloads={'planning_state.json':migration['planning_state'],
                      'inherited_route_history.json':migration['history']}
            if migration['transition'] is not None:payloads['checkpoint_source_transition.json']=migration['transition']
            allowed=set(payloads)|{filename+'.tmp' for filename in payloads}
            if {entry.name for entry in search.iterdir()}-allowed:
                raise ValueError('Unexpected file in uncommitted cursor migration: '+name)
            for filename,document in payloads.items():
                destination=search/filename;temporary=destination.with_suffix(destination.suffix+'.tmp')
                check_real_path(destination);check_real_path(temporary)
                if destination.exists():
                    if read(destination)!=document:raise ValueError('Uncommitted cursor migration changed: '+str(destination))
                    if temporary.exists():temporary.unlink()
                else:save(destination,document)
    transaction.update(status='active',activated_unix=time.time());save(path,transaction)
    return transaction


def migrate_batch_scenario(episode,spec,seed,dataset_config=None):
    """Planner-owned, deterministic migration of explicitly approved numbers."""
    from group_planner import migrate_rebuild_scenario,SCENARIO_MIGRATION_FIELDS
    result=migrate_rebuild_scenario(episode,seed,copy.deepcopy(spec),dataset_config=dataset_config)
    changed={key for key in set(spec)|set(result) if spec.get(key)!=result.get(key)}
    if not changed<=SCENARIO_MIGRATION_FIELDS:raise ValueError('Scenario migration changed an unauthorized field')
    return result


def batch_generation_paths(job,generation=None):
    job=Path(job)
    if generation is not None and (type(generation) is not int or generation<2):
        raise ValueError('An explicit batch generation must be an integer >= 2')
    registry=job.with_name(job.name+'_generations')
    archive=(job/'rebuild_archive' if generation is None else registry/f'generation_{generation:04d}')
    return archive,registry/'active.json'


def frozen_batch_episode(root,source_job,name):
    """Read-only proof tying the canonical data to its actual completion receipts."""
    root=Path(root);source_job=Path(source_job);folder=_directory(root,'data')/name
    paths=dict(plan=_directory(root,'plans')/(name+'.json'),capture_metadata=folder/'metadata.json',
        capture_frames=folder/'frames.jsonl',echo_metadata=folder/'echoes/metadata.json',
        echo_manifest=folder/'echoes/frames.jsonl',phase_receipts=source_job/name/'phase_state.json')
    identities={key:small_file_identity(path) for key,path in paths.items()}
    plan=read(paths['plan']);capture=read(paths['capture_metadata']);echo=read(paths['echo_metadata'])
    meta=plan['metadata'];spec=meta.get('scenario_spec');seed=meta.get('seed')
    if (type(seed) is not int or not isinstance(spec,dict) or not spec
            or capture.get('status')!='complete' or echo.get('status')!='complete'
            or capture.get('planner_metadata')!=meta
            or capture.get('frame_count')!=len(plan['frames']) or echo.get('frame_count')!=len(plan['frames'])):
        raise ValueError('Original frozen scenario/capture/IQ is incomplete: '+name)
    old=echo.get('provenance',{});receipts=read(paths['phase_receipts'])
    if (old.get('source')!='actual' or old.get('source_sha256')!=identities['capture_frames']['sha256']
            or old.get('metadata_sha256')!=identities['capture_metadata']['sha256']
            or not isinstance(old.get('config'),dict)
            or any(receipts.get(phase,{}).get('status')!='passed' for phase in ('plan','capture','echo'))):
        raise ValueError('Original capture provenance differs from frozen IQ: '+name)
    old_config=copy.deepcopy(old['config']);old_station=old_config.pop('station',None)
    if not isinstance(old_station,dict):raise ValueError('Missing original fixed station: '+name)
    old_config.update(stations={name:old_station},station_defaults={})
    old_identity=config_identity(old_config,name)
    for phase in ('plan','capture','echo'):
        recorded=receipts[phase].get('inputs',{});expected=dict(plan=identities['plan']['sha256'])
        if phase!='plan':expected.update(metadata=identities['capture_metadata']['sha256'],frames=identities['capture_frames']['sha256'])
        if recorded.get('radar_config')!=old_identity or any(recorded.get(k)!=v for k,v in expected.items()):
            raise ValueError('Original frozen phase receipt differs: '+name+'/'+phase)
    for key in ('metadata.json','frames.jsonl'):
        mixed=folder/'echoes_with_observer'/key
        if mixed.exists():identities['mixed_'+key]=small_file_identity(mixed);paths['mixed_'+key]=mixed
    return dict(seed=seed,spec=spec,files=identities,file_paths={k:str(v) for k,v in paths.items()},frozen_rf_config=old['config'],
        original_iq_fingerprint=echo.get('fingerprint'))


def complete_batch_source(root,job,start,count,*,allow_corrected=False):
    """Select an exact receipt source, never the historically named stale job."""
    root=Path(root);job=Path(job);names={f'episode_{n:06d}' for n in range(start,start+count)}
    for directory in (_directory(root,'plans'),_directory(root,'data')):
        check_real_path(directory)
        if not directory.is_dir():raise ValueError('Missing original tree: '+str(directory))
    if {p.stem for p in (_directory(root,'plans')).glob('episode_*.json')}!=names or {p.name for p in (_directory(root,'data')).glob('episode_*')}!=names:
        raise ValueError('Canonical plan/data range differs from this whole-batch request')
    candidates=[job]
    if allow_corrected:candidates.append(job.with_name(job.name+'_reference_center_v1'))
    matched=[];rejected={}
    for candidate in candidates:
        previous=read(candidate/'status.json',{})
        if (previous.get('status')!='complete' or previous.get('start')!=start or previous.get('count')!=count
                or set(previous.get('episodes',{}))!=names
                or any(row.get('status')!='complete' for row in previous['episodes'].values())):
            rejected[str(candidate)]='not a complete matching batch';continue
        if owned_builder_alive(previous.get('pid'),root):
            raise ValueError('Original builder PID is still alive; stop owned tasks before rebuilding')
        try:frozen_batch_episode(root,candidate,min(names))
        except (ValueError,FileNotFoundError) as exc:rejected[str(candidate)]=str(exc);continue
        matched.append(candidate)
    if len(matched)!=1:
        raise ValueError('Expected one complete source job with current canonical receipts: '+json.dumps(rejected))
    return matched[0]


def audit_complete_batch(root,job,start,count):
    """Full read-only preflight; no sampling, directory creation or archive moves."""
    source=complete_batch_source(root,job,start,count,allow_corrected=True)
    proofs={f'episode_{n:06d}':frozen_batch_episode(root,source,f'episode_{n:06d}')['files'] for n in range(start,start+count)}
    return dict(source_job=str(source),episodes=len(proofs),proofs_sha256=batch_digest(proofs),
        source_status=small_file_identity(source/'status.json'),all_canonical_receipts_verified=True)


def verify_batch_archive_inputs(transaction):
    """Check original manifests on either side of an interrupted rename."""
    expected={}
    for proof in transaction['original_provenance'].values():
        expected.update({path:proof['files'][key] for key,path in proof.get('file_paths',{}).items()})
    if transaction.get('source_job'):
        expected[str(Path(transaction['source_job'])/'status.json')]=transaction['source_job_status']
    for original,identity in expected.items():
        path=Path(original)
        for move in transaction['moves']:
            source,destination=Path(move['source']),Path(move['destination'])
            if path==source or path.is_relative_to(source):
                archived=destination if path==source else destination/path.relative_to(source)
                if destination.exists():path=archived
                break
        if small_file_identity(path)!=identity:raise ValueError('Frozen archive input changed: '+original)


def prepare_whole_batch(root,job,start,count,phase='all',*,batch_generation=None):
    """Freeze output writers before taking the current metadata evidence."""
    root=Path(root)
    with ExitStack() as locks:
        for path in (_directory(root,'data/.generate.lock'),root.parent/'echo_processing/results/.processing.lock',
                     root.parent/'echo_processing/results_with_observer/.processing.lock'):
            if path.parent.exists():
                check_real_path(path);handle=locks.enter_context(path.open('a+'))
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _prepare_whole_batch(root,job,start,count,phase,output_locks_held=True,batch_generation=batch_generation)


def _prepare_whole_batch(root,job,start,count,phase='all',output_locks_held=False,*,batch_generation=None):
    """Idempotent rename transaction. Caller must hold .dataset_build.lock.

    Old absolute provenance is preserved verbatim for rollback, not rewritten
    into a supposedly usable second dataset. Only small manifests are hashed.
    """
    root=Path(root);job=Path(job);archive,pointer_path=batch_generation_paths(job,batch_generation);state_path=archive/'transaction.json'
    for path in (root,job,archive,state_path,pointer_path,_directory(root,'plans'),_directory(root,'data'),
                 root.parent/'echo_processing/results',root.parent/'echo_processing/results_with_observer'):
        check_real_path(path)
    pointer=read(pointer_path)
    if pointer is not None and (pointer.get('version')!=1 or pointer.get('job')!=str(job)
            or type(pointer.get('generation')) is not int or pointer['generation']<2
            or pointer.get('archive')!=str(batch_generation_paths(job,pointer['generation'])[0])):
        raise ValueError('Invalid active batch generation pointer')
    if pointer is not None and (batch_generation is None or batch_generation<pointer['generation']):
        raise ValueError('Repeat the active explicit --batch-generation; historical transactions cannot own current data')
    configuration=prepared_batch_configuration(root);configuration_sha=batch_digest(configuration)
    transaction=read(state_path)
    if transaction is not None:
        if (transaction.get('version')!=1 or transaction.get('start')!=start or transaction.get('count')!=count
                or transaction.get('prepared_configuration_sha256')!=configuration_sha
                or transaction.get('scenarios_sha256')!=batch_digest(transaction.get('scenarios'))):
            raise ValueError('Whole-batch rebuild range/config changed; original transaction preserved')
        if transaction.get('batch_generation')!=batch_generation:
            raise ValueError('Frozen batch generation differs from requested transaction')
        if batch_generation is not None:
            expected=transaction['generation_pointer']
            if pointer not in (expected,transaction.get('previous_generation_pointer')):
                raise ValueError('Active batch pointer changed outside its explicit transaction')
            if pointer!=expected:save(pointer_path,expected)
        if transaction.get('status')=='prepared':
            verify_batch_archive_inputs(transaction)
            for move in transaction['moves']:
                destination=Path(move['destination']);check_real_path(destination)
                if not destination.exists():raise ValueError('Committed rebuild archive is missing: '+str(destination))
                st=destination.stat()
                if move['status']!='moved' or (st.st_dev,st.st_ino)!=(move['device'],move['inode']):
                    raise ValueError('Committed rebuild archive identity changed: '+str(destination))
            return transaction
        if transaction.get('status')!='preparing':raise ValueError('Invalid whole-batch transaction state')
    else:
        if archive.exists():raise ValueError('Unrecognized rebuild archive; refusing to adopt it')
        if phase not in ('all','plan'):raise ValueError('A fresh whole-batch rebuild must begin with plan/all')
        if batch_generation is not None:
            next_generation=2 if pointer is None else pointer['generation']+1
            if batch_generation!=next_generation:raise ValueError('A new explicit batch must use generation '+str(next_generation))
            if pointer is not None:
                previous_transaction=read(Path(pointer['archive'])/'transaction.json',{})
                if previous_transaction.get('transaction_id')!=pointer.get('transaction_id') or previous_transaction.get('status')!='prepared':
                    raise ValueError('Previous batch archive transaction is incomplete or changed')
        source_job=complete_batch_source(root,job,start,count,allow_corrected=batch_generation is not None)
        names={f'episode_{i:06d}' for i in range(start,start+count)}
        scenarios={};provenance={};migrations={}
        for name in sorted(names):
            proof=frozen_batch_episode(root,source_job,name)
            spec=proof['spec'];seed=proof['seed']
            dataset_configuration=configuration.get('dataset_config.json')
            if resampling.coverage_policy(dataset_configuration) is not None:
                import numpy as np
                from group_planner import sample_spec
                assignment=resampling.assignment_for_episode(name,start,count,seed,dataset_configuration)
                migrated=sample_spec(np.random.default_rng(seed),seed=seed,
                    dataset_config=resampling.assigned_configuration(dataset_configuration,assignment))
                migration_producer='balanced_scene_cells_v1_explicit_whole_batch_replacement'
            else:
                migrated=migrate_batch_scenario(name,spec,seed,dataset_configuration)
                migration_producer='group_planner.migrate_rebuild_scenario'
            if not isinstance(migrated,dict) or not migrated:raise ValueError('Invalid migrated scenario: '+name)
            changes={key:dict(original=spec.get(key),approved=migrated.get(key)) for key in set(spec)|set(migrated)
                     if spec.get(key)!=migrated.get(key)}
            scenarios[name]=dict(episode=name,seed=seed,scenario_spec=migrated)
            migrations[name]=dict(original_spec=spec,approved_field_changes=changes,
                producer=migration_producer,
                original_scenario_sha256=batch_digest(dict(episode=name,seed=seed,scenario_spec=spec)),
                migrated_scenario_sha256=batch_digest(scenarios[name]))
            provenance[name]=dict(files=proof['files'],file_paths=proof['file_paths'],original_iq_fingerprint=proof['original_iq_fingerprint'],
                frozen_rf_config=proof['frozen_rf_config'],original_scenario_sha256=migrations[name]['original_scenario_sha256'],
                migrated_scenario_sha256=batch_digest(scenarios[name]))
        # Explicit generations live beside the active job. Its old transaction,
        # settings, receipts and logs are retained together, without nesting the
        # new archive within a tree being moved.
        destinations=[(_directory(root,'plans'),archive/'plans'),(_directory(root,'data'),archive/'data')]
        destinations.extend((p,archive/'job'/p.name) for p in sorted(job.iterdir()))
        if source_job!=job:destinations.append((source_job,archive/'source_jobs'/source_job.name))
        processing=root.parent/'echo_processing'
        result_manifests={name:small_file_identity(processing/name/'summary.json') for name in
            ('results','results_with_observer') if (processing/name/'summary.json').is_file()}
        destinations.extend((processing/name,archive/name) for name in ('results','results_with_observer') if (processing/name).exists())
        for directory,patterns in ((_directory(root,'reports'),('observer_pipeline_status.json',)),
                (processing/'reports',('results*_validation.json','station_plots_*.json','observer_detection_analysis*'))):
            if directory.exists():
                for pattern in patterns:
                    for path in sorted(directory.glob(pattern)):
                        if path.is_file():destinations.append((path,archive/'derived_reports'/directory.parent.name/path.name))
        moves=[]
        for source,destination in destinations:
            check_real_path(source);check_real_path(destination);st=source.stat()
            moves.append(dict(source=str(source),destination=str(destination),device=st.st_dev,inode=st.st_ino,status='pending'))
        transaction=dict(version=1,status='preparing',start=start,count=count,transaction_id=str(time.time_ns()),
            batch_generation=batch_generation,source_job=str(source_job),source_job_status=small_file_identity(source_job/'status.json'),
            started_unix=time.time(),prepared_configuration=configuration,prepared_configuration_sha256=configuration_sha,
            configuration_before_preparation={name:read(root/'configs'/name) for name in configuration},
            scenarios=scenarios,scenarios_sha256=batch_digest(scenarios),original_provenance=provenance,moves=moves,
            scenario_migrations=migrations,
            original_result_summaries=result_manifests,
            archive_policy='rename trees; hash small capture/plan/IQ manifests only; IQ contents retained unchanged')
        if batch_generation is not None:
            transaction.update(previous_generation_pointer=pointer,
                previous_generation_pointer_identity=small_file_identity(pointer_path) if pointer is not None else None,
                generation_pointer=dict(version=1,job=str(job),generation=batch_generation,
                    transaction_id=transaction['transaction_id'],archive=str(archive)))
        archive.mkdir(parents=True);save(state_path,transaction)
        if batch_generation is not None:save(pointer_path,transaction['generation_pointer'])
    verify_batch_archive_inputs(transaction)
    with ExitStack() as locks:
        for path in (_directory(root,'data/.generate.lock'),root.parent/'echo_processing/results/.processing.lock',
                     root.parent/'echo_processing/results_with_observer/.processing.lock'):
            if not output_locks_held and path.parent.exists():
                check_real_path(path);handle=locks.enter_context(path.open('a+'))
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for move in transaction['moves']:
            source,destination=Path(move['source']),Path(move['destination'])
            check_real_path(source);check_real_path(destination)
            if move['status']=='moved':
                if not destination.exists():raise ValueError('Committed rebuild archive is missing: '+str(destination))
                st=destination.stat()
                if (st.st_dev,st.st_ino)!=(move['device'],move['inode']):raise ValueError('Committed archive identity changed: '+str(destination))
                continue
            if source.exists() and destination.exists():raise ValueError('Ambiguous archive move: '+str(source))
            current=source if source.exists() else destination
            if not current.exists():raise ValueError('Rebuild move lost both paths: '+str(source))
            st=current.stat()
            if (st.st_dev,st.st_ino)!=(move['device'],move['inode']):raise ValueError('Rebuild source identity changed: '+str(current))
            if current==source:
                destination.parent.mkdir(parents=True,exist_ok=True);source.rename(destination)
            move['status']='moved';save(state_path,transaction)
        for name,value in transaction['prepared_configuration'].items():
            if name=='uav_reference_centers.json':
                # Frozen references bind the table's exact bytes, not just JSON values.
                if read(root/'configs'/name)!=value:raise RuntimeError('Reference-centre table changed during batch preparation')
                continue
            save(root/'configs'/name,value)
        (_directory(root,'plans')).mkdir(exist_ok=True);(_directory(root,'data')).mkdir(exist_ok=True)
        transaction.update(status='prepared',prepared_unix=time.time());save(state_path,transaction)
    return transaction


def frozen_formation(spec):
    if not isinstance(spec,dict):return None
    kind=spec.get('formation_type');count=spec.get('member_count')
    if spec.get('group_size_policy') in ('sampled_per_formation_v2','fixed_per_formation_v2'):
        try:choices=formation_member_choices(spec)
        except ValueError:return None
        if kind not in choices or type(count) is not int or count not in choices[kind]:return None
        result=dict(formation_type=kind,member_count=count,group_size_policy=spec['group_size_policy'],
            formation_member_count_choices=choices)
        # The reduced cursor record must retain the horizontal geometry tag;
        # otherwise a second validation interprets its seven keys as ten.
        if spec.get('formation_geometry_version')=='horizontal_seven_formations_v3':
            result['formation_geometry_version']=spec['formation_geometry_version']
        return result
    if kind not in ('line','v','ring','grid','staggered_3d') or type(count) is not int or not 5<=count<=10:
        return None
    return dict(formation_type=kind,member_count=count)


def planning_progress(folder,base_attempts,plan_exists=False,strategy_revision=None,persist=True):
    """Recover committed attempts; a larger budget continues the same RNG stream."""
    path=folder/'planning_state.json'
    state=read(path,dict(version=1,rounds_completed=0,round_start_offset=0,
        candidate_offset=0,geometry_attempts=base_attempts,status='pending'))
    state['geometry_attempts']=max(base_attempts,state['geometry_attempts'])
    report=read(Path(state['active_report']),{}) if state.get('active_report') else {}
    checkpoint=None;resume_report=None
    if not plan_exists:
        from planning_guidance import load_attempt_checkpoint
        # Keep the previous committed checkpoint if a new child has not yet
        # published its first checkpoint (including a stop before CLI startup).
        for source in (state.get('active_report'),state.get('resume_attempts_report')):
            if not source:continue
            value=report if source==state.get('active_report') else read(Path(source),{})
            if value.get('planning_checkpoint') is not None:
                checkpoint=load_attempt_checkpoint(source);resume_report=str(source)
                break
        progressed=(any(state.get(key,0)>0 for key in
            ('candidate_offset','active_offset','rounds_completed','next_attempt')) or
            (checkpoint is not None and checkpoint['next_attempt']>0) or
            any(report.get(key,0)>0 for key in
                ('candidate_offset','next_candidate_offset','candidates_tested')) or
            bool(report.get('last_geometric_attempt')) or
            report.get('status') in SEARCH_FAILURES|{'accepted'} or
            bool(report.get('station_first')))
        if checkpoint is None and progressed:
            raise ValueError('Existing search has progress without a compatible attempt checkpoint; '
                             'original search files preserved')
        if (strategy_revision is not None and progressed and
                state.get('search_strategy_revision')!=strategy_revision):
            raise ValueError('Search strategy changed for an existing planning cursor; '
                             'original search files preserved')
        if checkpoint is not None:
            if (checkpoint['candidate_offset']<state['candidate_offset'] or
                    checkpoint['next_attempt']<state.get('next_attempt',0)):
                raise ValueError('Planning checkpoint is older than committed attempt/candidate progress')
            if report.get('scenario_spec') is not None and report['scenario_spec']!=checkpoint['scenario_spec']:
                raise ValueError('Joint report differs from the checkpoint frozen scenario')
            state.update(next_attempt=checkpoint['next_attempt'],resume_attempts_report=resume_report)
    if not plan_exists:
        spec=frozen_formation(checkpoint['scenario_spec'] if checkpoint else report.get('scenario_spec'))
        if report.get('scenario_spec') is not None and spec is None:
            raise ValueError('Invalid frozen scenario in joint planning report')
        cached=frozen_formation(state.get('frozen_formation')) or frozen_formation(state.get('scenario_spec'))
        if spec is not None and cached is not None and spec!=cached:
            raise ValueError('Frozen formation changed within the existing planning cursor')
        spec=spec or cached
        offset=max(int(state.get('candidate_offset',0)),int(state.get('active_offset',0)),
                   int(report.get('candidate_offset',0)),int(report.get('next_candidate_offset',0)))
        if spec is None and offset>0:
            # A new round's report may not contain its spec yet. Recover the
            # latest valid frozen spec rather than treating that gap as a reset.
            history=sorted(folder.glob('joint_round_*.json'),key=lambda p:(p.stat().st_mtime_ns,p.name),reverse=True)
            for history_path in history:
                try:
                    previous=read(history_path,{})
                    spec=frozen_formation(previous.get('scenario_spec')) if isinstance(previous,dict) else None
                except (OSError,ValueError,TypeError):continue
                if spec is not None:break
            if spec is None:
                raise ValueError('Cannot verify frozen formation for nonzero planning cursor; original search files preserved')
        if spec is not None:
            kind=spec['formation_type'];count=spec['member_count']
            if spec.get('group_size_policy') in ('sampled_per_formation_v2','fixed_per_formation_v2'):
                choices=formation_member_choices(spec)
                if count not in choices[kind]:raise ValueError('Frozen variable formation count differs from its choices')
            else:
                counts=formation_counts()
                if count!=counts[kind]:
                    raise ValueError(f'Frozen {kind} search uses {count} members but current policy requires {counts[kind]}; '
                                     'refusing to reuse its candidate cursor; original search files preserved')
            state['frozen_formation']=spec
    if report:
        offset=int(report.get('candidate_offset',state['active_offset']))
        next_offset=int(report.get('next_candidate_offset',offset))
        if offset!=state['active_offset'] or next_offset<offset:
            raise ValueError('Joint planning report has inconsistent candidate progress')
        if checkpoint is not None:
            if not offset<=checkpoint['candidate_offset']<=next_offset:
                raise ValueError('Joint report and attempt checkpoint have inconsistent candidate progress')
            # A report may contain an in-flight rejection/acceptance beyond the
            # last committed attempt. Resume only the checkpoint, never skip it.
            next_offset=checkpoint['candidate_offset']
        state['candidate_offset']=max(state['candidate_offset'],next_offset)
        status=report.get('status')
        if checkpoint is not None and int(report.get('next_candidate_offset',offset))>next_offset:
            status='searching'
        if (status=='searching' and checkpoint is not None and
                checkpoint['next_attempt']>=int(report.get('geometry_attempts') or state['geometry_attempts'])):
            status='geometry_exhausted'
        completed_budget=state['candidate_offset']-state['round_start_offset']>=state['round_budget']
        if (status in SEARCH_FAILURES or (status=='searching' and completed_budget)) and state['rounds_completed']<state['active_round']:
            state['rounds_completed']=state['active_round']
            state['round_start_offset']=state['candidate_offset']
            previous_limit=int(report.get('geometry_attempts') or state['geometry_attempts'])
            if status=='geometry_exhausted' or (checkpoint is not None and
                    checkpoint['next_attempt']>=state['geometry_attempts']):
                state['geometry_attempts']=max(state['geometry_attempts'],2*previous_limit,
                    checkpoint['next_attempt']+1 if checkpoint is not None else 1)
            state['status']='retry_pending'
            state['last_failure']=status if status in SEARCH_FAILURES else 'budget_exhausted'
        elif status=='accepted' and plan_exists:state['status']='accepted'
        elif status=='error':state['status']='error'
    if strategy_revision is not None and state.get('search_strategy_revision')!=strategy_revision:
        state.setdefault('strategy_history',[]).append(dict(previous=state.get('search_strategy_revision','legacy'),
            current=strategy_revision,candidate_offset=state['candidate_offset'],
            rounds_completed=state['rounds_completed'],changed_unix=time.time()))
        state['search_strategy_revision']=strategy_revision
    if persist:save(path,state)
    return state,report


def discover_gpus(indices):
    env=dict(os.environ,VK_ICD_FILENAMES='/etc/vulkan/icd.d/nvidia_icd.json')
    lines=subprocess.check_output([str(SOURCE_ROOT/'tools/vulkan_devices')],env=env,text=True).splitlines()
    adapters={line.split()[1]:int(line.split()[0]) for line in lines}
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],text=True).splitlines()
    all_gpus={}
    for row in rows:
        index,uuid,pci=[x.strip() for x in row.split(',')]
        if uuid not in adapters:raise ValueError('GPU UUID not found by Vulkan: '+uuid)
        all_gpus[int(index)]=dict(index=int(index),uuid=uuid,pci=pci[-12:],adapter=adapters[uuid])
    return [all_gpus[i] for i in indices]


class Worker(Builder):
    def __init__(self,args,gpu,coordinator,phase='all',worker_index=None):
        super().__init__(args)
        self.gpu=gpu;self.coordinator=coordinator;self.phase=phase
        rendered_plan=phase=='plan' and getattr(args,'render_qualified_planning',False)
        capture=(phase in ('capture','all') or rendered_plan) and gpu is not None
        self.id=f"gpu{gpu['index']}" if capture else f'{phase}{worker_index}'
        self.work=self.job/'workers'/self.id;self.work.mkdir(parents=True,exist_ok=True)
        self.state_file=self.work/'status.json'
        self.state=dict(status='running',worker_id=self.id,phase=phase,
            gpu=gpu['index'] if gpu is not None else None,
            port=42120+gpu['index'] if capture else None,
            compute_device='cuda:0' if gpu is not None and not capture else 'cpu',
            gpu_uuid=gpu['uuid'] if gpu is not None else None,episodes={})
        self.echo_output=self.work/'data';self.echo_output.mkdir(exist_ok=True)
        configs=ROOT/'configs/workers'/self.id;configs.mkdir(parents=True,exist_ok=True)
        self.echo_config=configs/'echo_config.json';save(self.echo_config,read_episode_config(ROOT/'configs/echo_config.json',''))
        self.environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        self.environment['CGT_ECHO_WRITE_LOCK']=str(self.job/'.echo_writer.lock')
        self.environment['PYTHONDONTWRITEBYTECODE']='1'
        self.environment.pop('CGT_DATASET_ROOT',None)
        if getattr(args,'production_root',None) is not None or rendered_plan:self.environment['CGT_DATASET_ROOT']=str(ROOT)
        if rendered_plan:self.environment['CGT_RENDER_QUALIFIED_PLANNING']='1'
        else:self.environment.pop('CGT_RENDER_QUALIFIED_PLANNING',None)
        for key in ('CGT_WORKER_ID','CGT_GPU','CGT_GRAPHICS_ADAPTER','CGT_GPU_UUID','CGT_GPU_PCI','CGT_COMPUTE_DEVICE'):
            self.environment.pop(key,None)
        self.environment['CGT_COMPUTE_DEVICE']='cpu'
        if capture:
            settings=read(ROOT/'configs/airsim_settings.json');settings['ApiServerPort']=self.state['port']
            save(configs/'airsim_settings.json',settings)
            self.environment.update(CGT_WORKER_ID=self.id,CGT_GPU=str(gpu['index']),
                CGT_GRAPHICS_ADAPTER=str(gpu['adapter']),CGT_GPU_UUID=gpu['uuid'],CGT_GPU_PCI=gpu['pci'])
            if rendered_plan:
                self.environment.update(CUDA_VISIBLE_DEVICES=gpu['uuid'],CGT_COMPUTE_DEVICE='cuda:0')
                self.state['compute_device']='cuda:0'
        elif gpu is not None:
            # CUDA's local ordinal 0 is bound to one physical UUID. Vulkan
            # capture retains its independent adapter/port mapping above.
            self.environment.update(CUDA_VISIBLE_DEVICES=gpu['uuid'],CGT_COMPUTE_DEVICE='cuda:0',
                CGT_GPU=str(gpu['index']),CGT_GPU_UUID=gpu['uuid'],CGT_GPU_PCI=gpu['pci'])
        else:
            self.environment['CUDA_VISIBLE_DEVICES']=''
        self.active_output=self.echo_output;self.scene_managed=False
        self.echo_service=None;self.echo_service_directory=None
        self.planning_service=None;self.planning_service_directory=None

    def _planning_service_command(self,command,folder,timeout):
        if getattr(self.args,'production_root',None) is not None:
            raise RuntimeError('Isolated production forbids replanning')
        record=self._stage_timer['record'];record['command']=list(command)
        if '--joint-report' in command:
            record['joint_report']=str(command[command.index('--joint-report')+1])
        planner=next((arg for arg in command if arg in
                      ('scripts/group_planner.py',str(SOURCE_ROOT/'scripts/group_planner.py'))),None)
        if planner is None:raise ValueError('Unexpected planner command')
        argv=list(command[command.index(planner)+1:])
        if self.planning_service is None:
            self.planning_service_directory=self.work/'planning_service'/str(time.time_ns())
            self.planning_service_directory.mkdir(parents=True)
            with (self.planning_service_directory/'service.log').open('ab') as stream:
                self.planning_service=subprocess.Popen([PYTHON,'-u',str(SOURCE_ROOT/'scripts/planning_service.py'),
                    '--serve',str(self.planning_service_directory),'--owner-pid',str(os.getpid())],
                    cwd=SOURCE_ROOT,env=self.environment,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        elif self.planning_service.poll() is not None:
            raise CaptureInfrastructureError(f'Planning service exited; see {self.planning_service_directory}/service.log')
        service=self.planning_service;self.child=service
        record.update(child_pid=service.pid,persistent_service=True)
        self.update(stage='plan',stage_started_unix=time.time(),command=list(command),child_pid=service.pid)
        log=self.planning_folder(self.state['current_episode'],folder)/'plan.log'
        print(json.dumps(dict(event='stage',episode=self.state['current_episode'],stage='plan',log=str(log))),flush=True)
        with log.open('a') as stream:
            stream.write('\nPersistent planning stage started '+time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n')
        request_id=str(time.time_ns())
        save(self.planning_service_directory/'request.json',dict(id=request_id,argv=argv,log=str(log)))
        deadline=time.monotonic()+timeout
        reply={}
        try:
            while True:
                if self.coordinator.stop.is_set():raise KeyboardInterrupt()
                reply=read(self.planning_service_directory/'result.json',{})
                if reply.get('id')==request_id:
                    record.update(service_execution_seconds=reply['finished_unix']-reply['started_unix'],
                        planning_cache=reply.get('cache',{}))
                    if reply['returncode'] in (78,130):
                        raise CaptureInfrastructureError(f'Planning service stopped: {reply.get("error")}; see {log}')
                    if reply['returncode']:
                        raise RuntimeError(f'plan failed ({reply["returncode"]}); see {log}')
                    return
                if service.poll() is not None:
                    raise CaptureInfrastructureError(f'Planning service exited; see {self.planning_service_directory}/service.log')
                if time.monotonic()>=deadline:raise subprocess.TimeoutExpired(command,timeout)
                self._timing_heartbeat();time.sleep(.05)
        except BaseException:
            # Ordinary geometric failure is a completed reply and may retry in
            # this same process. Interrupt/timeout must reap the active request.
            if not (reply.get('id')==request_id and reply.get('returncode') not in (78,130)):
                stop_child(service)
            raise
        finally:
            if self.child is service:self.child=None

    def _command(self,stage,command,folder,timeout):
        if stage=='plan' and getattr(self.args,'persistent_planning',True):
            return self._planning_service_command(command,folder,timeout)
        if stage=='validate' and self.phase=='echo' and getattr(self.coordinator,'echo_validation_pool',None) is not None:
            name=self.state['current_episode'];future=self.coordinator.prefetch_validation(name)
            self.update(stage='wait_validation' if not future.done() else stage,
                stage_started_unix=time.time(),command=list(command),child_pid=None)
            self._stage_timer['record']['command']=list(command)
            while not future.done():
                if self.coordinator.stop.is_set():raise KeyboardInterrupt()
                self._timing_heartbeat();time.sleep(.05)
            result=future.result()
            self.update(stage=stage,stage_started_unix=time.time())
            self._stage_timer['record'].update(prefetch_cpu_stage_seconds=result['seconds'],
                prefetch_started_unix=result['started_unix'],prefetch_finished_unix=result['finished_unix'],
                prefetch_report=str(folder/'capture_prefetch.json'),
                timing_scope='duration_seconds is foreground wait; prefetch_cpu_stage_seconds includes all background validation work')
            if result.get('validation_execution') in ('reused_reference_center_full_decode','reused_process_full_capture'):
                self._stage_timer['record'].update({key:result[key] for key in
                    ('validation_execution','source_receipt','source_finished_unix','source_full_decode_seconds')})
                self._stage_timer['record']['timing_scope']='foreground wait and identity-check time only; source_full_decode_seconds retains original work, or null when the legacy receipt did not record it'
            if result['returncode']:raise RuntimeError('Prefetched image validation failed; see '+str(folder/'validate_prefetch.log'))
            if (result.get('validation_execution')=='reused_process_full_capture'
                    and not Builder(self.args).reusable_capture_check(name)):
                raise ValueError('Capture validation dependencies changed after process-local reuse: '+name)
            if self.coordinator.capture_signature(name)!=result['signature']:
                raise ValueError('Capture inputs changed after prefetched full image validation: '+name)
            with self.coordinator.mutex:self.coordinator.echo_validations.pop(name,None)
            return
        if stage not in ('echo','verify_echo') or not getattr(self.args,'persistent_echo',True):
            return super()._command(stage,command,folder,timeout)
        record=self._stage_timer['record'];record['command']=list(command)
        report_dir=Path(command[command.index('--report-dir')+1])
        self._stage_timer.update(runtime_report_dir=report_dir,
            runtime_reports_before={p.name for p in report_dir.glob('echo_acceleration_runtime_*.json')})
        if self.echo_service is None or self.echo_service.poll() is not None:
            self.echo_service_directory=self.work/'echo_service'/str(time.time_ns())
            self.echo_service_directory.mkdir(parents=True)
            service_log=(self.echo_service_directory/'service.log').open('ab')
            try:
                self.echo_service=subprocess.Popen([PYTHON,'-u',self.echo_generator_script(),
                    '--serve',str(self.echo_service_directory),'--owner-pid',str(os.getpid())],
                    cwd=SOURCE_ROOT,env=self.environment,stdin=subprocess.DEVNULL,stdout=service_log,stderr=subprocess.STDOUT)
            finally:service_log.close()
        self.child=self.echo_service;record.update(child_pid=self.child.pid,persistent_service=True)
        self.update(stage=stage,stage_started_unix=time.time(),command=list(command),child_pid=self.child.pid)
        log=folder/(stage+'.log')
        with log.open('a') as stream:stream.write('\nPersistent build stage started '+time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'\n')
        request_id=str(time.time_ns());argv=list(command[command.index(self.echo_generator_script())+1:])
        argv.extend(['--write-batch-frames',str(getattr(self.args,'echo_write_batch_frames',8))])
        save(self.echo_service_directory/'request.json',dict(id=request_id,argv=argv,log=str(log)))
        deadline=time.monotonic()+timeout
        try:
            while True:
                if self.coordinator.stop.is_set():raise KeyboardInterrupt()
                reply=read(self.echo_service_directory/'result.json',{})
                if reply.get('id')==request_id:
                    record['service_execution_seconds']=reply['finished_unix']-reply['started_unix']
                    if reply['returncode']:raise RuntimeError(f'{stage} failed ({reply["returncode"]}); see {log}')
                    return
                if self.child.poll() is not None:raise RuntimeError(f'Echo service exited; see {self.echo_service_directory}/service.log')
                if time.monotonic()>=deadline:raise subprocess.TimeoutExpired(command,timeout)
                self._timing_heartbeat();time.sleep(.05)
        except (KeyboardInterrupt,subprocess.TimeoutExpired):
            stop_child(self.echo_service);raise

    def _echo_config_signature(self,name,master):
        from build_dataset import _file_stamp,_validation_stamp
        from echo_config_compat import find_echo_output
        data=_directory(ROOT,'data')/name
        paths=[_directory(ROOT,'plans')/(name+'.json'),data/'metadata.json',data/'frames.jsonl']
        output=find_echo_output(ROOT,self.job,name)
        if output is not None:paths.append(output/'metadata.json')
        return (name,config_identity(master,name),str(output) if output is not None else None,
            tuple((str(path),_file_stamp(path)) for path in paths),_validation_stamp())

    def episode_echo_config(self,name):
        if (self.phase!='echo' or getattr(self.args,'production_root',None) is None
                or getattr(self.args,'observer_reference','body')!='camera_optical_center'):
            return super().episode_echo_config(name)
        # read_episode_config already makes an atomic, independent snapshot.
        # CPU provenance subprocesses must never hold the coordinator mutex.
        master=read_episode_config(ROOT/'configs/echo_config.json',name)
        signature=self._echo_config_signature(name,master)
        if signature[2] is not None:
            metadata=read(Path(signature[2])/'metadata.json',{})
            if metadata.get('provenance',{}).get('model')!='group_plus_observer_camera_optical_center_pipeline_v1':
                # Legacy verifiers may modify module-global RF state; retain
                # their original serialization instead of running them in parallel.
                return super().episode_echo_config(name)
        cached=getattr(self,'_echo_config_snapshot',None)
        if cached is not None and cached[0]==signature:
            return copy.deepcopy(cached[1]),cached[2]
        self.update(stage='prepare_echo',stage_started_unix=time.time())
        local,output=select_episode_config(ROOT,self.job,name,master)
        current=read_episode_config(ROOT/'configs/echo_config.json',name)
        if signature!=self._echo_config_signature(name,current):
            raise ValueError('IQ configuration/provenance changed during unlocked preparation: '+name)
        self._echo_config_snapshot=(signature,copy.deepcopy(local),output)
        return local,output

    def publish_echo_station(self,name,path):
        if self.phase!='echo' or getattr(self.args,'production_root',None) is None:
            return super().publish_echo_station(name,path)
        # Production consumes already frozen stations; it never adds a new
        # station. Validate the per-episode snapshot without a shared writer.
        station=read(path).get('stations',{}).get(name)
        master=read_episode_config(ROOT/'configs/echo_config.json',name)
        if station is None or master.get('stations',{}).get(name)!=station:
            raise ValueError('Production IQ station differs from frozen master: '+name)

    def sync_station(self):
        name=self.state['current_episode']
        if self.phase=='echo' and getattr(self.args,'production_root',None) is not None:
            local,_=self.episode_echo_config(name)
            if read(self.echo_config,{})!=local:save(self.echo_config,local)
            self.publish_echo_station(name,self.echo_config)
            return
        with self.coordinator.mutex:
            # Other modes retain their original serialized station writes.
            local,_=self.episode_echo_config(name)
            save(self.echo_config,local)
            if not getattr(self.args,'render_qualified_planning',False):self.publish_echo_station(name,self.echo_config)

    def retained_scene_after_rejection(self, metadata_path):
        """Probe the lease in the capture worker's isolated process environment."""
        # Coordinator threads share os.environ. An in-process OwnedScene would
        # resolve the coordinator's default settings instead of this GPU's file.
        # Never temporarily mutate os.environ: concurrent workers would race.
        probe = ('import sys; sys.path.insert(0, sys.argv[1]); '
                 'from owned_scene import retained_quality_rejection; '
                 'sys.exit(0 if retained_quality_rejection('
                 'sys.argv[2], int(sys.argv[3]), sys.argv[4]) else 3)')
        result = subprocess.run([PYTHON, '-B', '-c', probe, str(SOURCE_ROOT/'scripts'),
            str(ROOT), str(self.state['port']), str(metadata_path)],
            env=self.environment, cwd=SOURCE_ROOT, timeout=30)
        if result.returncode not in (0, 3):
            raise CaptureInfrastructureError(
                f'{self.id}: retained scene ownership probe failed ({result.returncode})')
        return result.returncode == 0

    def close_scene(self):
        """Release only the scene acquired by this worker's capture commands."""
        if not getattr(self,'scene_managed',False):return
        result=subprocess.run([PYTHON,str(SOURCE_ROOT/'scripts/owned_scene.py'),'--stop-managed',
            '--port',str(self.state['port'])],env=self.environment,cwd=SOURCE_ROOT,timeout=30)
        if result.returncode:raise RuntimeError(f'{self.id}: owned scene cleanup failed ({result.returncode})')
        self.scene_managed=False

    def merge_station(self):
        self.publish_echo_station(self.state['current_episode'],self.echo_config)

    def echo_output_root(self,name):
        return _directory(ROOT,'data') if echo_path(_directory(ROOT,'data'),name).exists() else self.echo_output

    def publish_echo_output(self,name,output_root):
        # command('verify_echo') publishes under the coordinator lock.
        if not echo_path(_directory(ROOT,'data'),name).is_dir():
            raise RuntimeError('Missing verified IQ output: '+name)

    def add_echo_config(self,command,flag):
        if flag in command:
            if Path(command[command.index(flag)+1]).resolve()!=self.echo_config.resolve():
                raise ValueError('Explicit '+flag+' differs from this worker configuration')
        else:command.extend([flag,str(self.echo_config)])

    def planning_command(self,command,folder):
        """Resume this draw, or use the journaled replacement after exhaustion."""
        self.update(stage='plan')
        name=self.state['current_episode']
        context=self.rebuild_context(name)
        if context is not None:
            command=list(command)
            index=int(command[command.index('--start')+1])
            base_seed=context['seed']-index+1
            if '--seed' in command:
                if int(command[command.index('--seed')+1])!=base_seed:raise ValueError('Rebuild seed changed')
            else:command.extend(['--seed',str(base_seed)])
            _,generation=rebuild_state(self.job,name)
            command.extend(['--rebuild-context',str(generation/'context.json')])
        else:
            transaction=getattr(self.coordinator,'whole_batch_transaction',None)
            if transaction is not None:
                frozen=transaction['scenarios'][name]
                number=int(command[command.index('--start')+1])
                command=list(command)
                command.extend(['--seed',str(frozen['seed']-number+1)])
                spec_path=folder/'frozen_scenario.json'
                if spec_path.exists() and read(spec_path)!=frozen:raise ValueError('Frozen rebuild scenario changed: '+name)
                save(spec_path,frozen)
                command.extend(['--frozen-scenario',str(spec_path)])
        original_transaction=getattr(self.coordinator,'whole_batch_transaction',None)
        original_scenario=original_transaction['scenarios'][name] if original_transaction is not None else None
        journal=resampling.load(folder,name,original_scenario)
        if context is None and not (_directory(ROOT,'plans')/(name+'.json')).exists():
            dataset_configuration=self.coordinator.dataset_configuration()
            settings=resampling.policy(self.args,dataset_configuration)
            if journal is None:
                transaction=getattr(self.coordinator,'whole_batch_transaction',None)
                if transaction is not None:original=transaction['scenarios'][name]
                else:
                    import numpy as np
                    from group_planner import sample_spec
                    number=int(command[command.index('--start')+1])
                    base_seed=int(command[command.index('--seed')+1]) if '--seed' in command else 20261107
                    seed=base_seed+number-1
                    assignment=resampling.assignment_for_episode(name,self.args.start,self.args.count,seed,dataset_configuration)
                    original=dict(episode=name,seed=seed,scenario_spec=sample_spec(np.random.default_rng(seed),seed=seed,
                        dataset_config=resampling.assigned_configuration(dataset_configuration,assignment)))
                journal=resampling.initialize(folder,name,original,settings)
            elif journal['policy']!=settings:
                restart=read(self.job/'planning_restart.json',{})
                previous=restart.get('episodes',{}).get(name,{}).get('previous_record',{})
                exhausted_report=(previous.get('joint_report') if previous.get('planning_resampling_exhausted') else None)
                journal=resampling.extend_until_success(folder,journal,settings,
                    exhausted_report=exhausted_report,dataset_config=dataset_configuration)
        if journal is not None and context is None:
            selected=journal['draws'][-1];scenario=selected['scenario']
            search=self.planning_folder(name,folder);search.mkdir(parents=True,exist_ok=True)
            spec_path=search/'resampled_scenario.json'
            if spec_path.exists() and read(spec_path)!=scenario:raise ValueError('Resampled scenario changed: '+name)
            save(spec_path,scenario)
            number=int(command[command.index('--start')+1]);command=list(command)
            for flag,value in (('--seed',str(scenario['seed']-number+1)),('--frozen-scenario',str(spec_path))):
                if flag in command:command[command.index(flag)+1]=value
                else:command.extend([flag,value])
            context_path=search/'resampling_context.json'
            provenance=dict(version=1,episode=name,generation=selected['generation'],
                origin_seed=journal['draws'][0]['scenario']['seed'],seed=scenario['seed'],
                scenario_sha256=resampling.digest(scenario),policy=journal['policy'],trigger=selected['trigger'])
            if context_path.exists() and read(context_path)!=provenance:raise ValueError('Resampling context changed')
            save(context_path,provenance)
            command.extend(['--planning-resampling-context',str(context_path)])
            self.update(planning_scenario_generation=selected['generation'],planning_scenario_seed=scenario['seed'])
            if scenario['scenario_spec'].get('sampling_assignment') is not None:
                self.update(sampling_assignment=copy.deepcopy(scenario['scenario_spec']['sampling_assignment']))
            timer=getattr(self,'_stage_timer',None)
            if timer is not None:timer['record'].update(planning_scenario_generation=selected['generation'],
                planning_scenario_seed=scenario['seed'],planning_search_folder=str(search))
        if (_directory(ROOT,'plans')/(name+'.json')).exists():return command
        folder=self.planning_folder(name,folder)
        state,_=planning_progress(folder,self.args.attempts,
            strategy_revision=getattr(self.args,'search_strategy_revision',None),persist=False)
        if journal is not None and context is None:
            state['geometry_attempts']=min(state['geometry_attempts'],journal['policy']['geometry_attempts'])
        from planning_guidance import collect_history,load_attempt_checkpoint,ROUTE_GUIDANCE_VERSION
        base_seed=int(command[command.index('--seed')+1]) if '--seed' in command else 20261107
        episode_index=int(command[command.index('--start')+1])
        seed=base_seed+episode_index-1
        history=planning_history(folder,seed,state['candidate_offset'])
        resume=state.get('resume_attempts_report')
        if resume is not None:
            checkpoint=load_attempt_checkpoint(resume)
            if checkpoint['seed']!=seed or checkpoint['candidate_offset']!=state['candidate_offset']:
                raise ValueError('Attempt checkpoint differs from the requested seed/candidate cursor')
            guide=checkpoint['route_guidance_state']
            if guide is None or guide.get('history')!=history:
                raise ValueError('Attempt checkpoint differs from the complete candidate rejection history')
            if checkpoint['next_attempt']>=state['geometry_attempts']:
                raise ValueError('Attempt checkpoint requires a larger absolute geometry budget')
        if state['rounds_completed']>=self.args.planning_rounds:
            raise RuntimeError(f'Joint planning exhausted {self.args.planning_rounds} rounds; '
                f'see {folder / "planning_state.json"}')
        budget=state.get('round_budget',self.args.radar_candidates)
        if state['candidate_offset']==state['round_start_offset']:budget=self.args.radar_candidates
        remaining=budget-(state['candidate_offset']-state['round_start_offset'])
        if journal is not None and context is None:
            remaining=min(remaining,journal['policy']['route_candidates']-state['candidate_offset'])
        if remaining<1:raise RuntimeError('Joint planning candidate budget is inconsistent')
        round_number=state['rounds_completed']+1
        report=folder/f'joint_round_{round_number:02d}_{time.time_ns()}.json'
        history_path=folder/f'route_guidance_{round_number:02d}_{time.time_ns()}.json'
        save(history_path,history)
        state.update(status='searching',active_round=round_number,round_budget=budget,
            active_offset=state['candidate_offset'],active_report=str(report),
            route_guidance_version=ROUTE_GUIDANCE_VERSION,route_guidance_history=str(history_path))
        save(folder/'planning_state.json',state)
        self.update(planning_round=round_number,radar_candidate_offset=state['candidate_offset'],
            geometry_attempt_offset=state.get('next_attempt',0),joint_report=str(report))
        # --attempts is an absolute limit; the saved RNG/controller start at the
        # committed next_attempt, including when this round increases the limit.
        command=list(command)
        command[command.index('--attempts')+1]=str(state['geometry_attempts'])
        if resume is not None:
            command.extend(['--resume-attempts',resume])
            transition_path=folder/'checkpoint_source_transition.json'
            transition=read(transition_path)
            if transition is not None and Path(resume).resolve()==Path(transition['resume_report_path']).resolve():
                command.extend(['--checkpoint-source-transition',str(transition_path)])
        command.extend(['--radar-candidates',str(remaining),
            '--radar-candidate-offset',str(state['candidate_offset']),
            '--station-candidates',str(self.args.station_candidates),
            '--station-refinements',str(self.args.station_refinements),
            '--route-guidance-history',str(history_path),
            '--joint-report',str(report)])
        return command

    def planning_folder(self,name,folder):
        base=super().planning_folder(name,folder)
        if rebuild_state(self.job,name) is not None:return base
        return resampling.active_folder(base,resampling.load(self.job/name,name))

    def planning_failure(self,folder):
        """Only structured search exhaustion can enqueue another planning round."""
        episode_folder=folder;name=self.state['current_episode']
        folder=self.planning_folder(name,folder)
        state,report=planning_progress(folder,self.args.attempts,
            (_directory(ROOT,'plans')/(self.state['current_episode']+'.json')).exists())
        retry=(state.get('status')=='retry_pending' and state.get('last_failure') in SEARCH_FAILURES and
               state['rounds_completed']<self.args.planning_rounds and
               not (_directory(ROOT,'plans')/(self.state['current_episode']+'.json')).exists())
        progress=dict(planning_rounds_completed=state['rounds_completed'],
            radar_candidate_offset=state['candidate_offset'],joint_report=state.get('active_report'))
        journal=resampling.load(episode_folder,name)
        if journal is not None and self.rebuild_context(name) is None:
            progress['planning_scenario_generation']=journal['draws'][-1]['generation']
            # A stop between the final committed checkpoint and the terminal
            # report still exhausted the budget. planning_progress authenticated
            # that checkpoint; unfinished attempts and errors never qualify.
            committed_limit=(report is not None and report.get('status')=='searching'
                and report.get('planning_checkpoint') is not None
                and (state.get('next_attempt',0)>=journal['policy']['geometry_attempts']
                     or state.get('candidate_offset',0)>=journal['policy']['route_candidates']))
            structured=(state.get('status')=='retry_pending' and state.get('last_failure') in SEARCH_FAILURES
                        and report is not None and (report.get('status') in SEARCH_FAILURES or committed_limit))
            if structured and resampling.exhausted(state,journal['policy'],self.args.planning_rounds):
                retry=False
                plan=_directory(ROOT,'plans')/(name+'.json');data=_directory(ROOT,'data')/name
                check_real_path(plan);check_real_path(data)
                receipt=read(episode_folder/'phase_state.json',{})
                if (plan.exists() or (data.exists() and not is_preview_only_output(data))
                        or any(v.get('status')=='passed' for v in receipt.values() if isinstance(v,dict))):
                    raise ValueError('Refusing to redraw a scenario with published or downstream output: '+name)
                trigger=dict(reason=state['last_failure'],route_candidates=state['candidate_offset'],
                    geometry_attempts=state.get('next_attempt',report.get('last_geometric_attempt',0)),
                    report=state['active_report'],report_identity=small_file_identity(state['active_report']),
                    search_strategy_revision=getattr(self.args,'search_strategy_revision',None))
                replacement=resampling.redraw(episode_folder,journal,trigger,self.coordinator.dataset_configuration())
                if replacement is not None:
                    retry=True;progress.update(planning_resampled=True,planning_resampling_exhausted=False,
                        planning_scenario_generation=replacement['draws'][-1]['generation'],
                        planning_scenario_seed=replacement['draws'][-1]['scenario']['seed'])
                else:
                    progress['planning_resampling_exhausted']=True
                    if journal['draws'][0]['scenario']['scenario_spec'].get('sampling_assignment') is not None:
                        progress.update(sampling_assignment=copy.deepcopy(journal['draws'][0]['scenario']['scenario_spec']['sampling_assignment']),
                            coverage_status='unfilled_after_bounded_search',
                            coverage_failure='Assigned class/asset/count cell exhausted; no easier cell substituted')
        return retry,progress

    def command(self,stage,command,folder,timeout):
        with self.stage_timing(stage,folder):
            return self._worker_command(stage,command,folder,timeout)

    def _worker_command(self,stage,command,folder,timeout):
        command=list(command);name=self.state['current_episode']
        if self.coordinator.stop.is_set():raise KeyboardInterrupt()
        if stage=='plan':
            self.add_echo_config(command,'--echo-config')
            self.sync_station()
            command=self.planning_command(command,folder)
        elif stage=='capture':
            if self.gpu is None:raise RuntimeError('A CPU worker cannot start a simulator')
            self.scene_managed=True
            command.extend(['--port',str(self.state['port']),'--reuse-scene',
                '--image-rpc-mode',getattr(self.args,'image_rpc_mode','serial'),
                '--render-max-fps',str(getattr(self.args,'render_max_fps',120.))])
        elif stage in ('echo','verify_echo'):
            self.add_echo_config(command,'--config')
            if '--report-dir' not in command:command.extend(['--report-dir',str(folder)])
            reusable=getattr(self,'_completed_echo_config',None)
            if stage!='verify_echo' or reusable!=(name,small_file_identity(self.echo_config)):
                self.sync_station()
            final=echo_path(_directory(ROOT,'data'),name)
            self.active_output=_directory(ROOT,'data') if final.exists() else self.echo_output
            if stage in ('echo','verify_echo'):
                from echo_config_compat import find_echo_output
                existing=find_echo_output(ROOT,self.job,name)
                if existing is not None:
                    metadata=read(existing/'metadata.json',{})
                    backend=metadata.get('provenance',{}).get('group_backend',{})
                    required=backend.get('device_identity',{}).get('gpu_uuid')
                    actual=self.gpu.get('uuid') if self.gpu is not None else None
                    if backend.get('device_kind')=='cuda' and (not required or not actual or
                            str(required).removeprefix('GPU-').lower()!=str(actual).removeprefix('GPU-').lower()):
                        raise ValueError(f'{name}: existing IQ belongs to physical GPU {required}, '
                            f'but worker selected {actual}; preserve the output and resume on its original GPU')
            if stage=='echo' and not final.exists():
                with self.coordinator.mutex:
                    candidates=worker_echo_outputs(self.job,name)
                    if len(candidates)>1:raise RuntimeError('Multiple partial IQ outputs require inspection')
                    if candidates:
                        source=candidates[0];destination=echo_path(self.echo_output,name)
                        check_real_path(source);check_real_path(destination)
                        if source.is_symlink() or not source.is_dir():raise ValueError('Invalid partial IQ output: '+str(source))
                        if source!=destination:
                            if destination.exists() or destination.is_symlink():raise FileExistsError(destination)
                            destination.parent.mkdir(parents=True,exist_ok=True);source.rename(destination)
            if '--output-dir' in command:
                if Path(command[command.index('--output-dir')+1])!=self.active_output:
                    raise ValueError('Explicit --output-dir differs from this worker output')
            else:command.extend(['--output-dir',str(self.active_output)])
        super().command(stage,command,folder,timeout)
        search_folder=self.planning_folder(name,folder) if stage=='plan' else folder
        if stage=='plan' and (search_folder/'planning_state.json').exists():
            planning_progress(search_folder,self.args.attempts,True)
        if stage=='echo' or (stage=='plan' and not getattr(self.args,'render_qualified_planning',False)):self.merge_station()
        if stage=='echo':self._completed_echo_config=(name,small_file_identity(self.echo_config))
        if stage=='verify_echo':
            source=echo_path(self.active_output,name);final=echo_path(_directory(ROOT,'data'),name)
            if source!=final:
                with self.coordinator.mutex:
                    check_real_path(source);check_real_path(final)
                    if final.exists() or final.is_symlink():raise FileExistsError('Refusing to overwrite published IQ '+str(final))
                    if not source.is_dir():raise RuntimeError('Missing verified IQ output: '+str(source))
                    final.parent.mkdir(parents=True,exist_ok=True)
                    source.rename(final)
                report=read(folder/'echo_generation.json',{})
                report['published_output']=str(final);save(folder/'echo_generation.json',report)

    def run_queue(self,tasks):
        try:
            while not self.coordinator.stop.is_set():
                if isinstance(tasks,PlanningTaskQueue) and self.state.get('status')!='waiting':
                    self.update(status='waiting',stage='idle',current_episode=None)
                try:
                    number=(tasks.get_for(self.gpu['uuid'],timeout=.5)
                            if isinstance(tasks,PlanningTaskQueue) else tasks.get(timeout=.5))
                except queue.Empty:
                    with tasks.all_tasks_done:
                        if tasks.unfinished_tasks==0:break
                    continue
                name=f'episode_{number:06d}';folder=self.job/name
                if self.phase=='echo' and getattr(self.coordinator,'echo_validation_pool',None) is not None:
                    self.coordinator.prefetch_validation(name)
                    with tasks.mutex:following=list(tasks.queue)[:1]
                    for upcoming in following:self.coordinator.prefetch_validation(f'episode_{upcoming:06d}')
                claimed=False;retry_number=None
                try:
                    claim=getattr(self.coordinator,'claim',None)
                    if claim is not None:claim(name,self);claimed=True
                    for attempt in range(1,self.args.capture_retries+1):
                        self.update(status='running',current_episode=name,attempt=attempt)
                        try:
                            phase=getattr(self,'phase','all')
                            result=self.episode(number) if phase=='all' else self.episode(number,phase=phase)
                            result['gpu']=self.gpu['index'] if self.gpu is not None else None
                            result['worker_id']=getattr(self,'id',None)
                            if phase!='all':result['phase']=phase
                            self.coordinator.record(name,result)
                            break
                        except OSError:raise
                        except CaptureInfrastructureError:raise
                        except Exception as exc:
                            if self.coordinator.stop.is_set():raise KeyboardInterrupt()
                            stage=self.state.get('stage')
                            from render_planning import RenderQualityRejected,reject
                            if isinstance(exc,RenderQualityRejected) and getattr(self.args,'render_qualified_planning',False):
                                if not self.retained_scene_after_rejection(
                                        _directory(ROOT,'data')/name/'metadata.json'):
                                    self.close_scene()
                                transaction=reject(self,ROOT,name,folder,exc)
                                retry=bool(transaction['resampled'])
                                journal=resampling.load(folder,name)
                                progress=dict(render_quality_rejected=True,
                                    render_rejection_transaction=str(folder/'render_rejection_transaction.json'),
                                    planning_scenario_generation=journal['draws'][-1]['generation'],
                                    planning_resampling_exhausted=not retry,
                                    sampling_assignment=copy.deepcopy(journal['draws'][0]['scenario']['scenario_spec'].get('sampling_assignment')))
                                self.coordinator.record(name,dict(status='retry_pending' if retry else 'failed',
                                    error=str(exc),stage='plan',phase='plan',gpu=self.gpu['index'],worker_id=self.id,**progress))
                                if retry:retry_number=number
                                break
                            if stage=='capture':self.close_scene()
                            # Planning/echo failures must never move image data.
                            if stage in ('capture','validate'):self.archive_partial(name,folder)
                            if stage=='capture' and attempt<self.args.capture_retries:continue
                            retry=False;progress={}
                            if stage=='plan':retry,progress=self.planning_failure(folder)
                            self.coordinator.record(name,dict(status='retry_pending' if retry else 'failed',
                                error=str(exc),stage=stage,phase=getattr(self,'phase',stage),
                                gpu=self.gpu['index'] if self.gpu is not None else None,
                                worker_id=getattr(self,'id',None),**progress))
                            if retry:retry_number=number
                            break
                finally:
                    if claimed:self.coordinator.release(name,self)
                    # Enqueue after releasing the per-episode claim, before the
                    # old task is marked done: no duplicate claim or early exit.
                    if retry_number is not None:tasks.put(retry_number)
                    tasks.task_done()
        except BaseException as exc:
            # Publish the actual failure before waking the coordinator and
            # interrupting peers. A stop event alone loses its original cause.
            if not isinstance(exc,KeyboardInterrupt):
                with self.coordinator.mutex:
                    if self.coordinator.primary_worker_error is None:
                        self.coordinator.primary_worker_error=exc
            self.update(status='interrupted',error=type(exc).__name__+': '+str(exc));self.coordinator.stop.set()
            raise
        finally:
            try:
                try:
                    if self.planning_service is not None:
                        stop_child(self.planning_service)
                        if self.child is self.planning_service:self.child=None
                finally:
                    try:
                        if self.echo_service is not None:
                            stop_child(self.echo_service)
                            if self.child is self.echo_service:self.child=None
                    finally:self.close_scene()
            finally:
                child=getattr(self,'child',None)
                child=next((p for p in (child,self.planning_service,self.echo_service)
                            if p is not None and p.poll() is None),None)
                unreaped=child is not None
                self.update(status='stop_failed' if unreaped else 'stopped',stage='idle',
                    current_episode=None,child_pid=child.pid if unreaped else None)


PHASES=('plan','capture','echo')
SUCCESS_STATUS={'plan':'planned','capture':'captured','echo':'complete'}


def phase_counts(episodes,total):
    result={}
    for phase in PHASES:
        counts=dict(passed=0,failed=0,blocked=0,pending=0)
        for record in episodes.values():
            status=record.get('phases',{}).get(phase,{}).get('status','pending')
            counts[status if status in counts else 'pending']+=1
        counts['pending']+=max(0,total-len(episodes))
        result[phase]=counts
    return result


class Coordinator:
    def __init__(self,args):
        self.args=args
        prefix='production' if getattr(args,'production_root',None) is not None else 'build'
        self.job=_directory(ROOT,'reports')/f'{prefix}_{args.start:06d}_{args.count}'
        if getattr(args,'correct_reference_centers',False):
            self.job=self.job.with_name(self.job.name+'_reference_center_v1')
        self.job.mkdir(parents=True,exist_ok=True)
        self.path=self.job/'status.json';self.mutex=threading.RLock();self.stop=threading.Event();self.workers=[]
        self.state=read(self.path,{})
        self.claims={};self.run_id=str(time.time_ns())
        self.timing_dirty=True;self.timing_summary_updated=-float('inf')
        self.rebuild_names=None;self.rebuild_capture_affinity={};self.run_started=False
        self.whole_batch_transaction=None;self.post_child=None
        self.primary_worker_error=None

    def dataset_configuration(self):
        # A new default must not retroactively label completed legacy batches
        # as failed quota batches. New jobs freeze this same existing manifest.
        snapshot=read(self.job/'configuration_at_start.json')
        if snapshot is not None:
            value=snapshot.get('dataset_config.json')
            if not isinstance(value,dict):raise ValueError('Missing frozen batch dataset configuration')
            return value
        return read(ROOT/'configs/dataset_config.json')

    def prepare_production_run(self):
        contract=getattr(self.args,'production_contract',None)
        if contract is None:return
        if small_file_identity(ROOT/'configs/echo_config.json')!=contract['protected_files']['configs/echo_config.json']:
            raise ValueError('Frozen RF configuration changed after production authentication')
        self.state['production_contract']=dict(path=str(ROOT/'production_workspace.json'),
            sha256=small_file_identity(ROOT/'production_workspace.json')['sha256'],
            original_planning_job=contract['planning_job'])
        self.state['planning_sampling_coverage']=contract.get('planning_sampling_coverage')
        snapshot=self.job/'configuration_at_start.json'
        if not snapshot.exists():save(snapshot,prepared_batch_configuration(ROOT))
        self._restored_qualified_capture=False
        progress=VerificationProgress(ROOT,'restore',self.args.count)
        for number in range(self.args.start,self.args.start+self.args.count):
            name=f'episode_{number:06d}';inherited=contract['episodes'][name]
            folder=self.job/name;folder.mkdir(exist_ok=True)
            path=folder/'phase_state.json';receipts=read(path,{})
            if 'plan' in receipts and receipts['plan']!=inherited['plan_receipt']:
                raise ValueError('Production inherited plan receipt changed: '+name)
            if 'plan' not in receipts:
                receipts['plan']=copy.deepcopy(inherited['plan_receipt']);save(path,receipts)
            if contract.get('render_qualified'):
                original=Path(contract['planning_job'])/name
                for relative in ('render_qualification.json','render_validation.json','validation/dataset_validation.json'):
                    source=original/relative;destination=folder/relative
                    if destination.exists():
                        if relative!='validation/dataset_validation.json' and small_file_identity(destination)!=small_file_identity(source):
                            raise ValueError('Inherited rendered capture report changed: '+name)
                    else:
                        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
                capture=copy.deepcopy(inherited['capture_receipt'])
                existing_capture=receipts.get('capture')
                if existing_capture is not None:
                    # Echo may have independently revalidated the same RGB and
                    # updated its ordinary capture receipt. The frozen render
                    # qualification remains immutable across that revalidation.
                    current=restored_capture_inputs(ROOT,self.job,name,inherited)
                    if (existing_capture.get('status')!='passed'
                            or existing_capture.get('frames')!=inherited['frames']
                            or existing_capture.get('inputs')!=current
                            or any(v is None for v in current.values())):
                        raise ValueError('Production capture receipt no longer matches its qualified RGB: '+name)
                    capture=existing_capture
                if existing_capture!=capture:
                    receipts['capture']=capture;save(path,receipts)

            self.state.setdefault('episodes',{}).setdefault(name,dict(status='planned',stage='plan',
                frames=inherited['frames'],sampling_assignment=inherited['sampling_assignment'],
                inherited_plan_receipt=str(Path(contract['planning_job'])/name/'phase_state.json'),
                phases=dict(plan=dict(status='passed',inherited=True),
                    **({'capture':dict(status='passed',inherited=True,render_qualified=True)} if contract.get('render_qualified') else {}))))
            progress.update(number-self.args.start+1)
        # This proof is local to this successful authentication/restore call.
        # It only avoids rediscovery; the capture barrier still checks payloads.
        self._restored_qualified_capture=bool(contract.get('render_qualified'))

    def prepare_whole_batch_run(self):
        generation=getattr(self.args,'batch_generation',None)
        archive,pointer_path=batch_generation_paths(self.job,generation);path=archive/'transaction.json'
        pointer=read(pointer_path)
        if pointer is not None and (generation is None or generation<pointer['generation']):
            raise ValueError('Current canonical batch requires its explicit --batch-generation '+str(pointer['generation']))
        if not getattr(self.args,'rebuild_all',False):
            if path.exists() and not getattr(self.args,'rebuild_failed_ids',None):
                raise ValueError('This batch belongs to --rebuild-all; repeat that explicit flag to resume it')
            return
        self.whole_batch_transaction=prepare_whole_batch(ROOT,self.job,self.args.start,self.args.count,self.args.phase,
            batch_generation=generation)
        self.state=read(self.path,{})
        snapshot=self.job/'configuration_at_start.json'
        if not snapshot.exists():save(snapshot,self.whole_batch_transaction['prepared_configuration'])
        elif read(snapshot)!=self.whole_batch_transaction['prepared_configuration']:
            raise ValueError('New-batch initial configuration snapshot changed')
        self.state['whole_batch_rebuild']=dict(transaction_id=self.whole_batch_transaction['transaction_id'],
            archive=str(archive),batch_generation=generation,
            prepared_configuration_sha256=self.whole_batch_transaction['prepared_configuration_sha256'])

    def prepare_planning_restart_run(self):
        if not getattr(self.args,'restart_unfinished_planning',False):
            if read(self.job/'planning_restart.json',{}).get('status')=='preparing':
                raise ValueError('Uncommitted planning restart requires --restart-unfinished-planning')
            return
        if self.whole_batch_transaction is None:raise ValueError('Planning restart requires the existing --rebuild-all transaction')
        transaction=prepare_planning_restart(ROOT,self.job,self.state,self.whole_batch_transaction,self.args)
        previous=self.state.get('planning_restart',{})
        if previous.get('restart_id')!=transaction['restart_id']:
            parent=transaction.get('previous_restart')
            if parent is not None:
                for transition in self.state.get('implementation_transitions',[]):
                    if transition.get('restart_id')==parent['restart_id']:
                        transition['journal']=parent['journal']
            for name in transaction['episodes']:
                record=copy.deepcopy(self.state.setdefault('episodes',{}).get(name,{}))
                phases=record.setdefault('phases',{})
                phases['plan']=dict(status='pending',planning_restart_id=transaction['restart_id'])
                record.update(status='pending',stage='plan',planning_restart_id=transaction['restart_id'])
                for key in ('error','joint_report','planning_rounds_completed','radar_candidate_offset','attempt'):
                    record.pop(key,None)
                self.state['episodes'][name]=record
            self.state.setdefault('implementation_transitions',[]).append(dict(
                kind=('explicit_configuration_scope_cursor_transition' if transaction.get('cursor_preservation')
                    else 'explicit_unfinished_planning_restart'),restart_id=transaction['restart_id'],
                generation_number=transaction.get('generation_number',1),
                journal=str(self.job/'planning_restart.json'),activated_unix=transaction['activated_unix'],
                old_identity_sha256=batch_digest(transaction['old_implementation_identity']),
                new_identity_sha256=batch_digest(transaction['new_implementation_identity']),
                retained_plan_count=len(transaction['retained_plans']),restarted_count=len(transaction['episodes']),
                cursor_preservation=transaction.get('cursor_preservation',False)))
        self.state['implementation_identity']=transaction['new_implementation_identity']
        self.state['planning_restart']=dict(restart_id=transaction['restart_id'],
            journal=str(self.job/'planning_restart.json'),retained_plan_count=len(transaction['retained_plans']),
            restarted_count=len(transaction['episodes']))
        # Commit the identity and generation pointer before a worker can run.
        save(self.path,self.state)

    def prepare_capture_runtime_restart(self):
        """Explicit source upgrade after all plans passed; preserve their receipts.

        This is limited to capture orchestration. It cannot restart planning,
        migrate search cursors, change RF code, or rewrite completed captures.
        The durable journal and archived old sources precede the identity commit.
        """
        baseline=getattr(self.args,'capture_runtime_baseline',None)
        path=self.job/'capture_runtime_restart.json';journal=read(path);previous=None
        if baseline is None:
            if journal is not None and journal.get('status')=='preparing':
                raise ValueError('Complete the journaled --capture-runtime-baseline transition first')
            return
        current=implementation_identity(ROOT)
        if journal is not None and journal.get('new_identity')!=current:
            if (journal.get('status')!='active' or self.state.get('implementation_identity')!=journal['new_identity']
                    or self.state.get('capture_runtime_restart',{}).get('restart_id')!=journal['restart_id']):
                raise ValueError('Cannot supersede an uncommitted capture runtime transition')
            for item in journal['retained_captures'].values():
                for original,identity in item['files'].items():
                    if small_file_identity(original)!=identity:raise ValueError('Previously retained capture changed: '+original)
            for item in journal['source_snapshots'].values():
                if small_file_identity(item['archived'])!=item['identity']:raise ValueError('Previous archived source changed')
            previous=journal;journal=None
        if journal is None:
            if (self.whole_batch_transaction is None or self.state.get('status') not in ('interrupted','incomplete','phase_complete')
                    or self.state.get('start')!=self.args.start or self.state.get('count')!=self.args.count
                    or owned_builder_alive(self.state.get('pid'),ROOT)):
                raise ValueError('Capture runtime upgrade requires this same stopped original batch')
            for worker in self.state.get('workers',{}).values():
                if owned_builder_alive(worker.get('child_pid'),ROOT,('run_batch.py','collect_group.py','generate_observer_echoes.py')):
                    raise ValueError('An owned dataset child is still running')
            old=self.state.get('implementation_identity',{})
            allowed={str(ROOT/'scripts'/name) for name in ('collect_group.py','run_batch.py','build_dataset_parallel.py')}
            changed={p for p in set(old)|set(current) if old.get(p)!=current.get(p)}
            if set(old)!=set(current) or not changed or not changed<=allowed:
                raise ValueError('Capture runtime transition cannot change planning, validation, RF, or unrelated sources')
            baseline=Path(baseline);check_real_path(baseline)
            for original,identity in old.items():
                source=Path(original)
                if source.is_relative_to(ROOT):source=baseline/source.relative_to(ROOT)
                if small_file_identity(source)!=identity:raise ValueError('Capture baseline does not match old source: '+str(source))
            plans={};captured={};master=read(ROOT/'configs/echo_config.json')
            for number in range(self.args.start,self.args.start+self.args.count):
                name=f'episode_{number:06d}';folder=self.job/name;receipt=read(folder/'phase_state.json',{})
                plan=_directory(ROOT,'plans')/(name+'.json');identity=small_file_identity(plan)
                config,_=select_episode_config(ROOT,self.job,name,master)
                expected=dict(plan=identity['sha256'],radar_config=config_identity(config,name))
                if receipt.get('plan',{}).get('status')!='passed' or receipt['plan'].get('inputs')!=expected:
                    raise ValueError('Capture runtime upgrade requires every original passing plan: '+name)
                plans[name]=dict(plan=identity,receipt=receipt['plan'])
                capture=receipt.get('capture',{})
                if capture.get('status')=='passed':
                    files={str(_directory(ROOT,'data')/name/f):small_file_identity(_directory(ROOT,'data')/name/f) for f in ('metadata.json','frames.jsonl')}
                    inputs=dict(expected,metadata=files[str(_directory(ROOT,'data')/name/'metadata.json')]['sha256'],
                        frames=files[str(_directory(ROOT,'data')/name/'frames.jsonl')]['sha256'],
                        validation=small_file_identity(folder/'validation/dataset_validation.json')['sha256'])
                    if capture.get('inputs')!=inputs:raise ValueError('Completed capture receipt changed: '+name)
                    captured[name]=dict(files=files,receipt=capture)
            restart_id=str(time.time_ns());archive=self.job/'capture_runtime_restarts'/restart_id
            snapshots={p:dict(source=str(baseline/Path(p).relative_to(ROOT)),
                archived=str(archive/Path(p).relative_to(ROOT)),identity=old[p]) for p in sorted(changed)}
            journal=dict(version=1,status='preparing',restart_id=restart_id,start=self.args.start,count=self.args.count,
                old_identity=old,new_identity=current,source_snapshots=snapshots,retained_plans=plans,
                retained_captures=captured,previous_status=copy.deepcopy(self.state),created_unix=time.time(),
                render_max_fps=self.args.render_max_fps,
                policy='Capture runtime/timing only; preserve plans, completed captures, logical steps and all acceptance checks')
            if previous is not None:
                destination=self.job/'capture_runtime_restarts'/previous['restart_id']/'transaction.json'
                check_real_path(destination);identity=small_file_identity(path)
                if destination.exists():
                    if small_file_identity(destination)!=identity:raise ValueError('Previous capture journal archive changed')
                else:
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    temporary=destination.with_suffix('.tmp');check_real_path(temporary);shutil.copyfile(path,temporary)
                    if small_file_identity(temporary)!=identity:raise ValueError('Previous capture journal copy changed')
                    temporary.replace(destination)
                journal['previous_restart']=dict(restart_id=previous['restart_id'],journal=str(destination),identity=identity)
            save(path,journal)
        if (journal.get('version')!=1 or journal['new_identity']!=current
                or journal['start']!=self.args.start or journal['count']!=self.args.count
                or journal['render_max_fps']!=self.args.render_max_fps
                or self.state.get('implementation_identity') not in (journal['old_identity'],current)):
            raise ValueError('Capture runtime transition identity/range/options changed')
        parent=journal.get('previous_restart')
        if parent is not None and small_file_identity(parent['journal'])!=parent['identity']:
            raise ValueError('Previous capture runtime journal changed')
        for name,item in journal['retained_plans'].items():
            if (small_file_identity(_directory(ROOT,'plans')/(name+'.json'))!=item['plan']
                    or read(self.job/name/'phase_state.json',{}).get('plan')!=item['receipt']):
                raise ValueError('Retained plan changed during capture runtime upgrade: '+name)
        for item in journal['retained_captures'].values():
            for original,identity in item['files'].items():
                if small_file_identity(original)!=identity:raise ValueError('Retained completed capture changed: '+original)
        for item in journal['source_snapshots'].values():
            dest=Path(item['archived']);check_real_path(dest)
            if not dest.exists():
                if small_file_identity(item['source'])!=item['identity']:raise ValueError('Old capture source snapshot changed')
                dest.parent.mkdir(parents=True,exist_ok=True)
                temporary=dest.with_suffix('.tmp');check_real_path(temporary);shutil.copyfile(item['source'],temporary)
                if small_file_identity(temporary)!=item['identity']:raise ValueError('Old capture source copy changed')
                temporary.replace(dest)
            if small_file_identity(dest)!=item['identity']:raise ValueError('Archived capture source changed')
        if journal['status']=='preparing':
            journal.update(status='active',activated_unix=time.time());save(path,journal)
        elif journal['status']!='active':raise ValueError('Invalid capture runtime transition status')
        if self.state.get('capture_runtime_restart',{}).get('restart_id')!=journal['restart_id']:
            self.state.setdefault('implementation_transitions',[]).append(dict(kind='explicit_capture_runtime_restart',
                restart_id=journal['restart_id'],journal=str(path),activated_unix=journal['activated_unix'],
                old_identity_sha256=batch_digest(journal['old_identity']),new_identity_sha256=batch_digest(current)))
        self.state['implementation_identity']=current
        self.state['capture_runtime_restart']=dict(restart_id=journal['restart_id'],journal=str(path),
            retained_plans=len(journal['retained_plans']),retained_captures=len(journal['retained_captures']),render_max_fps=self.args.render_max_fps)
        save(self.path,self.state)

    def prepare_echo_runtime_restart(self):
        """Explicit IO/scheduling upgrade; preserve all source data and IQ evidence."""
        path=self.job/'echo_runtime_restart.json';journal=read(path);baseline=getattr(self.args,'echo_runtime_baseline',None)
        if baseline is None:
            if journal is not None and journal.get('status')=='preparing':
                raise ValueError('Complete --echo-runtime-baseline before resuming')
            return
        current=implementation_identity(ROOT);old=self.state.get('implementation_identity',{})
        if journal is not None and journal.get('new_identity')==current:
            if old not in (journal['old_identity'],current):raise ValueError('Echo transition state identity differs')
        else:
            if (self.whole_batch_transaction is None or owned_builder_alive(self.state.get('pid'),ROOT)
                    or self.state.get('status') not in ('interrupted','incomplete','phase_complete')):
                raise ValueError('Echo upgrade requires the same stopped original batch')
            for worker in self.state.get('workers',{}).values():
                if owned_builder_alive(worker.get('child_pid'),ROOT,('generate_observer_echoes.py','validate_dataset.py')):
                    raise ValueError('Owned echo child is still alive')
            allowed={str(ROOT/'scripts'/name) for name in ('generate_observer_echoes.py','build_dataset_parallel.py')}
            allowed.add(str(ROOT.parent/'echo_processing/scripts/process_echoes.py'))
            changed={p for p in set(old)|set(current) if old.get(p)!=current.get(p)}
            if set(old)!=set(current) or not changed or not changed<=allowed:
                raise ValueError('Echo IO upgrade cannot change RF, planning, validation or detector sources')
            baseline=Path(baseline);check_real_path(baseline)
            for original,identity in old.items():
                source=Path(original)
                if source.is_relative_to(ROOT):source=baseline/source.relative_to(ROOT)
                elif str(source) in changed:source=baseline/source.relative_to(ROOT.parent)
                if small_file_identity(source)!=identity:raise ValueError('Echo baseline source mismatch: '+str(source))
            def physics_node(source):
                tree=ast.parse(Path(source).read_text())
                return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='observer_response'),include_attributes=False)
            generator=ROOT/'scripts/generate_observer_echoes.py'
            if physics_node(generator)!=physics_node(baseline/'scripts/generate_observer_echoes.py'):
                raise ValueError('Echo IO transition cannot change observer response mathematics')
            processing=ROOT.parent/'echo_processing/scripts/process_echoes.py'
            if str(processing) in changed:
                def nodes(path):return {n.name:n for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.FunctionDef)}
                before=nodes(baseline/'echo_processing/scripts/process_echoes.py');after=nodes(processing)
                for name,node in before.items():
                    if name not in ('main','process_frame') and ast.dump(node,include_attributes=False)!=ast.dump(after.get(name),include_attributes=False):
                        raise ValueError('Processing transition changed an acceptance/helper function: '+name)
                def detector_prefix(node):
                    result=[]
                    for statement in node.body:
                        result.append(ast.dump(statement,include_attributes=False))
                        if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='spectra_ready' for t in statement.targets):return result
                    raise ValueError('Missing original processing compute boundary')
                if detector_prefix(before['process_frame'])!=detector_prefix(after['process_frame']):
                    raise ValueError('Processing transition changed FFT/detection/evaluation arithmetic')
            retained={};receipts={}
            for number in range(self.args.start,self.args.start+self.args.count):
                name=f'episode_{number:06d}';folder=self.job/name;receipt=read(folder/'phase_state.json',{})
                if any(receipt.get(phase,{}).get('status')!='passed' for phase in ('plan','capture')):
                    raise ValueError('All plans/captures must pass before echo upgrade: '+name)
                inputs=receipt['capture']['inputs'];plan=_directory(ROOT,'plans')/(name+'.json')
                if inputs['plan']!=small_file_identity(plan)['sha256'] or receipt['plan']['inputs']['plan']!=inputs['plan']:
                    raise ValueError('Plan changed before echo upgrade: '+name)
                files=[plan,_directory(ROOT,'data')/name/'metadata.json',_directory(ROOT,'data')/name/'frames.jsonl',folder/'phase_state.json']
                for field,filename in (('metadata','metadata.json'),('frames','frames.jsonl')):
                    if inputs[field]!=small_file_identity(_directory(ROOT,'data')/name/filename)['sha256']:
                        raise ValueError('Capture changed before echo upgrade: '+name)
                for output in (echo_path(_directory(ROOT,'data'),name),*worker_echo_outputs(self.job,name)):
                    if output.exists():
                        files.extend(p for p in (output/'metadata.json',output/'frames.jsonl') if p.exists())
                retained.update({str(p):small_file_identity(p) for p in files});receipts[name]=receipt
            restart_id=str(time.time_ns());archive=self.job/'echo_runtime_restarts'/restart_id
            snapshots={}
            for p in changed:
                relative=Path(p).relative_to(ROOT) if Path(p).is_relative_to(ROOT) else Path(p).relative_to(ROOT.parent)
                snapshots[p]=dict(source=str(baseline/relative),archived=str(archive/relative),identity=old[p])
            compatible=[];parent=None
            if journal is not None:
                if journal.get('status')!='active' or journal['new_identity']!=old:
                    raise ValueError('Cannot supersede unfinished echo upgrade')
                destination=self.job/'echo_runtime_restarts'/journal['restart_id']/'transaction.json'
                destination.parent.mkdir(parents=True,exist_ok=True)
                if destination.exists() and small_file_identity(destination)!=small_file_identity(path):raise ValueError('Parent echo transaction changed')
                if not destination.exists():shutil.copyfile(path,destination)
                parent=dict(path=str(destination),identity=small_file_identity(destination))
                compatible=copy.deepcopy(journal['compatible_generator_sources'])
            if str(generator) in snapshots:compatible.append(snapshots[str(generator)])
            journal=dict(version=1,status='preparing',restart_id=restart_id,start=self.args.start,count=self.args.count,
                old_identity=old,new_identity=current,retained_files=retained,retained_receipts=receipts,
                source_snapshots=snapshots,compatible_generator_sources=compatible,previous_restart=parent,
                previous_status=copy.deepcopy(self.state),created_unix=time.time(),
                policy='IO and scheduling only; original RF/noise/observer-response/detector unchanged; completed artifacts never rewritten')
            save(path,journal)
        if journal['start']!=self.args.start or journal['count']!=self.args.count:raise ValueError('Echo upgrade range differs')
        parent=journal.get('previous_restart')
        if parent and small_file_identity(parent['path'])!=parent['identity']:raise ValueError('Echo parent journal changed')
        if journal['status']=='preparing':
            for original,identity in journal['retained_files'].items():
                if small_file_identity(original)!=identity:raise ValueError('Retained data changed before echo transition: '+original)
        for item in journal['source_snapshots'].values():
            dest=Path(item['archived']);check_real_path(dest)
            if not dest.exists():
                if small_file_identity(item['source'])!=item['identity']:raise ValueError('Echo source snapshot changed')
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(item['source'],dest)
            if small_file_identity(dest)!=item['identity']:raise ValueError('Echo archived source changed')
        if journal['status']=='preparing':journal.update(status='active',activated_unix=time.time());save(path,journal)
        if journal['status']!='active':raise ValueError('Invalid echo transition state')
        self.state['implementation_identity']=current
        self.state['echo_runtime_restart']=dict(restart_id=journal['restart_id'],journal=str(path),
            retained_echoes=sum(r.get('echo',{}).get('status')=='passed' for r in journal['retained_receipts'].values()))
        if not any(t.get('restart_id')==journal['restart_id'] for t in self.state.get('implementation_transitions',[])):
            self.state.setdefault('implementation_transitions',[]).append(dict(kind='explicit_echo_io_restart',
                restart_id=journal['restart_id'],journal=str(path),old_identity_sha256=batch_digest(journal['old_identity']),new_identity_sha256=batch_digest(current)))
        save(self.path,self.state)

    def remember_phase_run(self,phase):
        run=self.state.get('phase_runs',{}).get(phase)
        if not run:return
        entry=copy.deepcopy(run);entry['phase']=phase
        entry['phase_run_id']=run.get('phase_run_id',f"legacy:{phase}:{run.get('started_unix')}")
        history=self.state.setdefault('phase_run_history',[])
        for index,old in enumerate(history):
            if old['phase_run_id']==entry['phase_run_id']:
                history[index]=entry;break
        else:history.append(entry)

    def prepare_rebuild_run(self):
        ids=getattr(self.args,'rebuild_failed_ids',None)
        previous=self.state.get('rebuild_run')
        if not ids:
            if previous and previous.get('status') in ('preparing','running','interrupted'):
                raise ValueError('An unfinished rebuild requires its original --rebuild-failed whitelist')
            return
        if self.args.phase!='all' or self.args.compute_backend!='cuda':
            raise ValueError('Failed-episode rebuild requires --phase all --compute-backend cuda')
        if self.state.get('start')!=self.args.start or self.state.get('count')!=self.args.count:
            raise ValueError('Rebuild must keep the original full job start/count')
        names=[f'episode_{number:06d}' for number in ids]
        resume=bool(previous and (getattr(self.args,'resume_rebuild',False) or
                                  previous.get('status') in ('preparing','running','interrupted')))
        if getattr(self.args,'resume_rebuild',False) and not previous:
            raise ValueError('There is no rebuild run to resume')
        if resume and previous.get('episodes')!=names:
            raise ValueError('Rebuild resume requires its exact persisted whitelist')
        if not resume and self.state.get('active_phase') is not None:
            raise ValueError('The original batch must finish before a new full-chain rebuild')
        self.rebuild_names=set(names)
        builder=Builder(self.args);builder.coordinator=self;builder.phase='rebuild'
        available={gpu['uuid'] for gpu in discover_gpus([int(x) for x in self.args.gpus.split(',')])}
        descriptions={}
        if not resume:
            # Finish every read-only eligibility/device check before archiving any target.
            for name in names:
                description=builder.preflight_rebuild(name,self.state['episodes'].get(name,{}),
                    self.state.get('compute_affinity',{}).get(name))
                if not {description['compute_gpu_uuid'],description['capture_gpu_uuid']}<=available:
                    raise ValueError('An original rebuild GPU UUID is unavailable: '+name)
                descriptions[name]=description
            if previous:self.state.setdefault('rebuild_run_history',[]).append(copy.deepcopy(previous))
            previous=dict(version=1,run_id=self.run_id,status='preparing',episodes=names,
                started_unix=time.time(),generations={name:descriptions[name]['parent_generation_id']+1 for name in names})
            self.state['rebuild_run']=previous
        for phase in PHASES:self.remember_phase_run(phase)
        self.run_started=True
        self.state.update(status='running',pid=os.getpid(),stage='rebuild_prepare',active_phase='rebuild')
        self.publish()
        for name in names:
            number=previous['generations'][name];folder=self.job/name
            current=rebuild_state(self.job,name)
            if current is None or current[0]['generation_id']!=number:
                generation=folder/'generations'/f'generation_{number:04d}'
                if generation.exists():
                    state=read(generation/'state.json',{});context=read(generation/'context.json',{})
                    from group_planner import rebuild_context_digest
                    if (state.get('status')!='preparing' or state.get('episode')!=name or state.get('generation_id')!=number
                            or context.get('context_sha256')!=rebuild_context_digest(context)
                            or context.get('context_sha256')!=state.get('context_sha256')):
                        raise ValueError('Cannot adopt an uncommitted rebuild generation: '+name)
                    save(folder/'rebuild_state.json',dict(version=1,episode=name,generation_id=number))
                    current=rebuild_state(self.job,name)
            builder.state=dict(current_episode=name);builder.rebuild_generation_id=number
            if current is None or current[0]['generation_id']!=number:
                description=descriptions.get(name) or builder.preflight_rebuild(name,
                    self.state['episodes'].get(name,{}),self.state.get('compute_affinity',{}).get(name))
                if description['parent_generation_id']+1!=number:raise ValueError('Rebuild parent generation changed: '+name)
                with builder.stage_timing('rebuild_prepare',folder):context=builder.prepare_rebuild(description)
            elif current[0]['status']=='preparing':
                with builder.stage_timing('rebuild_prepare',folder):context=builder.resume_rebuild_prepare(name)
            else:context=builder.rebuild_context(name)
            if not {context['compute_gpu_uuid'],context['capture_gpu_uuid']}<=available:
                raise ValueError('An original rebuild GPU UUID is unavailable: '+name)
            affinity=self.state.get('compute_affinity',{}).get(name,{})
            if affinity.get('gpu_uuid')!=context['compute_gpu_uuid']:
                raise ValueError('Rebuild compute affinity changed: '+name)
            self.rebuild_capture_affinity[name]=context['capture_gpu_uuid']
            record=self.state['episodes'].get(name,{})
            if record.get('rebuild_generation_id')!=number:
                self.state['episodes'][name]=dict(status='pending',stage='plan',phase='plan',phases={},
                    rebuild_generation_id=number,rebuild_context_sha256=context['context_sha256'])
            previous.setdefault('contexts',{})[name]=context['context_sha256']
            self.publish()
        previous['status']='running';self.state['active_phase']=None;self.publish()

    def finish_rebuild_run(self):
        if self.rebuild_names is None:return
        request=self.state.get('rebuild_run',{})
        interrupted=self.state.get('status')=='interrupted'
        complete=all(self.state['episodes'].get(name,{}).get('status')=='complete' for name in self.rebuild_names)
        request.update(status='interrupted' if interrupted else 'complete' if complete else 'incomplete',
                       finished_unix=time.time())
        for name in self.rebuild_names:
            current=rebuild_state(self.job,name)
            if current is None or current[0]['generation_id']!=request.get('generations',{}).get(name):continue
            state,generation=current
            if state['status']=='preparing':continue
            passed=self.state['episodes'].get(name,{}).get('status')=='complete'
            state.update(status='complete' if passed else 'ready' if interrupted else 'failed',
                         finished_unix=time.time())
            save(generation/'state.json',state)

    def publish_timing(self,force=False):
        with self.mutex:
            if not force and (not self.timing_dirty or time.perf_counter()-self.timing_summary_updated<10.):return
            write_episode_timing_summary(self.job,self.args.start,self.args.count,self.state.get('episodes',{}))
            self.timing_dirty=False;self.timing_summary_updated=time.perf_counter()

    def publish(self):
        with self.mutex:
            episodes=self.state.get('episodes',{})
            dataset_configuration=self.dataset_configuration()
            self.state.update(updated_unix=time.time(),completed=sum(v.get('status')=='complete' for v in episodes.values()),
                failed=sum(v.get('status')=='failed' for v in episodes.values()),
                retry_pending=sum(v.get('status')=='retry_pending' for v in episodes.values()),
                completed_frames=sum(v.get('frames',0) for v in episodes.values() if v.get('status')=='complete'),
                phase_counts=phase_counts(episodes,self.args.count),claims=dict(self.claims),
                scenario_search_policy=resampling.policy(self.args,dataset_configuration),
                workers={w.id:{k:w.state.get(k) for k in ['worker_id','phase','gpu','port','current_episode','stage',
                    'stage_started_unix','child_pid','status','planning_round','radar_candidate_offset','joint_report',
                    'compute_device','gpu_uuid','planning_scenario_generation','planning_scenario_seed']}
                    for w in self.workers})
            coverage=(None if getattr(self.args,'production_root',None) is not None else
                resampling.coverage_summary(episodes,self.args.start,self.args.count,dataset_configuration))
            if coverage is not None:self.state['sampling_coverage']=coverage
            save(self.path,self.state)
            self.publish_timing()

    def claim(self,name,worker):
        with self.mutex:
            if name in self.claims:raise RuntimeError('Episode already claimed: '+name)
            folder=self.job/name;folder.mkdir(exist_ok=True)
            record=dict(run_id=self.run_id,pid=os.getpid(),worker_id=worker.id,phase=worker.phase,claimed_unix=time.time())
            if getattr(self,'shared_planning',False) and worker.phase=='plan':
                required=self.planning_task_affinity(int(name.removeprefix('episode_')))
                if required is not None and required!=worker.gpu['uuid']:
                    raise ValueError('Planning recovery must retain its original physical GPU: '+name)
                affinity=self.state.setdefault('compute_affinity',{})
                record['previous_compute_affinity']=copy.deepcopy(affinity.get(name))
                assignment=dict(gpu=worker.gpu['index'],gpu_uuid=worker.gpu['uuid'])
                affinity[name]=assignment;record['compute_affinity']=assignment
            self.claims[name]=record;save(folder/'claim.json',record);self.publish()

    def planning_task_affinity(self,number):
        """Pin only in-progress search/capture recovery; fresh work is movable.

        A completed attempt can leave route history as well as an RNG/CUDA
        checkpoint, so conservatively retain all active search evidence on its
        recorded GPU. Resampling creates a new active folder and frees the task.
        """
        name=f'episode_{number:06d}';folder=self.job/name
        journal=resampling.load(folder,name)
        active=resampling.active_folder(folder,journal)
        search_exists=any(any(active.glob(pattern)) for pattern in (
            'planning_state.json','joint_round_*.json','route_guidance_*.json',
            'inherited_route_history.json','checkpoint_source_transition.json'))
        candidate_exists=(_directory(ROOT,'plans')/(name+'.json')).exists()
        if not search_exists and not candidate_exists:return None
        required=self.state.get('compute_affinity',{}).get(name,{}).get('gpu_uuid')
        if not required:raise ValueError('Planning recovery lacks its original physical GPU: '+name)
        return required

    def release(self,name,worker):
        with self.mutex:
            record=self.claims.get(name)
            if record is None or record['worker_id']!=worker.id:raise RuntimeError('Episode claim owner mismatch: '+name)
            del self.claims[name]
            save(self.job/name/'claim.json',dict(record,released_unix=time.time()))
            self.publish()

    def record(self,name,result,*,publish_result=True):
        with self.mutex:
            previous=self.state['episodes'].get(name,{})
            combined=dict(previous)
            phase=result.get('phase') or result.get('stage')
            if phase in ('validate',):phase='capture'
            if phase in ('verify_echo',):phase='echo'
            if phase in PHASES:
                stages=dict(previous.get('phases',{}))
                stage_status='passed' if result.get('status')==SUCCESS_STATUS[phase] else result.get('status')
                stages[phase]=dict(status=stage_status,updated_unix=time.time())
                if result.get('error'):stages[phase]['error']=result['error']
                combined['phases']=stages
            if result.get('status') in ('planned','captured','complete'):
                for key in ('error','attempt','planning_rounds_completed','planning_resampling_exhausted'):combined.pop(key,None)
                assignment=combined.get('sampling_assignment')
                if assignment is None or not result.get('reused_phase_receipt'):
                    plan=read(_directory(ROOT,'plans')/(name+'.json'),{})
                    assignment=plan.get('metadata',{}).get('sampling_assignment')
                if assignment is not None:
                    combined.update(sampling_assignment=copy.deepcopy(assignment),coverage_status='assigned_cell_accepted')
            combined.update(result)
            if result.get('render_qualified') and result.get('status')=='planned':
                combined.setdefault('phases',{})['capture']=dict(status='passed',render_qualified=True,updated_unix=time.time())
            self.state['episodes'][name]=combined
            if publish_result:
                self.publish()
                print(json.dumps(dict(event='episode_result',episode=name,**result,completed=self.state['completed'],total=self.args.count)),flush=True)

    def blocked(self,name,phase,reason):
        with self.mutex:
            previous=self.state['episodes'].get(name,{})
            result=dict(previous)
            stages=dict(result.get('phases',{}));stages[phase]=dict(status='blocked',error=reason,updated_unix=time.time())
            result['phases']=stages
            result.update(status='failed',stage=phase,error=reason)
            self.state['episodes'][name]=result
            self.publish()

    def checked_episodes(self,phases,*,planning_resume=False):
        """Read-only bounded parallel checks; state/receipt writes stay on caller.

        Threads share process-local successful decode/geometry proofs across
        dispatch and barriers. Results retain episode order and GPU assignment.
        """
        numbers=[number for number in range(self.args.start,self.args.start+self.args.count)
                 if self.rebuild_names is None or f'episode_{number:06d}' in self.rebuild_names]
        receipts=Builder(self.args)
        contract=getattr(self.args,'production_contract',None)
        if contract and contract.get('render_qualified') and self.rebuild_names is None:
            # Capture provenance must never discover/verify downstream IQ.
            # The frozen RF binding was authenticated at production entry;
            # full phase_outputs and stat-bound cache invalidation stay intact.
            from build_dataset import _file_stamp
            rf_path=ROOT/'configs/echo_config.json';rf_stamp=_file_stamp(rf_path)
            if (small_file_identity(rf_path)!=contract['protected_files']['configs/echo_config.json']
                    or _file_stamp(rf_path)!=rf_stamp):
                raise ValueError('Frozen RF configuration changed before capture checking')
            class CaptureReader(Builder):
                def receipt_inputs(reader,name,stage):
                    if stage!='capture' or rebuild_state(reader.job,name) is not None:
                        return super().receipt_inputs(name,stage)
                    if _file_stamp(rf_path)!=rf_stamp:
                        raise ValueError('Frozen RF configuration changed during capture checking')
                    from render_planning import verify_qualification
                    verify_qualification(ROOT,name,reader.job/name,SOURCE_ROOT,allow_resume=True)
                    return restored_capture_inputs(ROOT,reader.job,name,contract['episodes'][name])
            receipts=CaptureReader(self.args)
        def check(number):
            if self.stop.is_set():raise KeyboardInterrupt()
            results={}
            for phase in phases:
                results[phase]=(receipts.planned_resume_candidate(number) if planning_resume and phase=='plan'
                                else receipts.phase_ready(number,phase))
                if not results[phase]:break
            return number,results
        workers=min(getattr(self.args,'validation_workers',4),max(1,len(numbers)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers,thread_name_prefix='capture-check') as pool:
            yield from pool.map(check,numbers)

    def phase_tasks(self,phase):
        pending=[];reused=0;last_publish=time.monotonic()
        progress=VerificationProgress(ROOT,'dispatch_'+phase,self.args.count)
        if (phase=='capture' and getattr(self,'_restored_qualified_capture',False)
                and self.rebuild_names is None):
            # production_contract + prepare_production_run already authenticated
            # these exact original captures. Do not scan them again to discover
            # that no rendering is needed. The ordinary barrier below is kept.
            for number in range(self.args.start,self.args.start+self.args.count):
                if self.stop.is_set():raise KeyboardInterrupt()
                name=f'episode_{number:06d}'
                inherited=self.args.production_contract['episodes'][name]
                self.record(name,dict(status=SUCCESS_STATUS[phase],stage=phase,phase=phase,
                    frames=inherited['frames'],reused_phase_receipt=True,
                    resume_check='authenticated_capture_pending_barrier'),publish_result=False)
                progress.update(number-self.args.start+1)
                if time.monotonic()-last_publish>=1.:
                    self.publish();last_publish=time.monotonic()
            self.publish()
            print(json.dumps(dict(event='phase_reuse_summary',phase=phase,reused=self.args.count,
                validation='restored_qualification_then_capture_barrier')),flush=True)
            return pending
        phases={'capture':('plan','capture'),'echo':('capture','echo')}.get(phase,(phase,))
        if phase=='echo' and getattr(self,'_capture_barrier_passed',False):
            # A successful barrier in THIS invocation already checked RGB.
            # Each IQ consumer still checks input identity before using it;
            # standalone --phase echo retains the normal prerequisite scan.
            phases=('echo',)
        for number,checks in self.checked_episodes(phases,planning_resume=(phase=='plan')):
            progress.update(number-self.args.start)
            name=f'episode_{number:06d}';record=self.state['episodes'].get(name,{})
            if self.rebuild_names is not None and name not in self.rebuild_names:continue
            if phase=='capture':
                if not checks.get('plan',False):
                    self.blocked(name,phase,'Capture requires a successfully planned trajectory; no implicit planning')
                    continue
            elif phase=='echo':
                if not (getattr(self,'_capture_barrier_passed',False) or checks.get('capture',False)):
                    self.blocked(name,phase,'Echo requires complete validated images; no implicit capture')
                    continue
            if checks.get(phase,False):
                receipt=read(self.job/name/'phase_state.json')[phase]
                self.record(name,dict(status=SUCCESS_STATUS[phase],stage=phase,phase=phase,
                    frames=receipt['frames'],reused_phase_receipt=True,
                    resume_check=('planning_manifests_only_full_check_at_barrier' if phase=='plan'
                                  and getattr(self.args,'render_qualified_planning',False) else 'complete')),
                    publish_result=False)
                reused+=1
                if time.monotonic()-last_publish>=1.:
                    self.publish();last_publish=time.monotonic()
                continue
            if phase=='plan':
                data=_directory(ROOT,'data')/name
                if data.exists() and not is_preview_only_output(data):
                    try:
                        if not getattr(self.args,'render_qualified_planning',False):
                            raise ValueError('Existing capture has no valid plan receipt')
                        from render_planning import candidate_recovery
                        action=candidate_recovery(ROOT,name,self.job/name,SOURCE_ROOT)
                    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
                        self.blocked(name,phase,'Captured candidate recovery refused; preserving data: '+str(exc))
                        continue
                    # Re-enter the normal worker with its original plan. The
                    # planner validates/reuses that file; qualify() validates a
                    # complete capture, preserves an interrupted one, or routes
                    # an explicit quality failure through the redraw journal.
                    print(json.dumps(dict(event='candidate_recovery_queued',episode=name,action=action)),flush=True)
            if getattr(self.args,'correct_reference_centers',False) and phase in ('plan','capture'):
                raise ValueError(f'{name}: corrected {phase} receipt changed; preserving original images and refusing implicit planning/capture')
            # Receipts are checked inside the phase; external changes never cause
            # a capture/echo request to silently invoke an earlier phase.
            pending.append(number)
        pending.sort(key=lambda i:self.state['episodes'].get(f'episode_{i:06d}',{}).get('status') not in ('failed','retry_pending'))
        progress.update(self.args.count)
        self.publish()
        if reused:print(json.dumps(dict(event='phase_reuse_summary',phase=phase,reused=reused)),flush=True)
        return pending

    def verify_phase_barrier(self,phase):
        """Every selected episode must still have a valid receipt and real payload."""
        if phase=='capture':self._capture_barrier_passed=False
        failed=[];checked=0
        progress=VerificationProgress(ROOT,'barrier_'+phase,self.args.count)
        for number,checks in self.checked_episodes((phase,)):
            progress.update(number-self.args.start)
            name=f'episode_{number:06d}'
            if self.rebuild_names is not None and name not in self.rebuild_names:continue
            checked+=1
            record=self.state['episodes'].get(name,{})
            if (record.get('phases',{}).get(phase,{}).get('status')!='passed'
                    or not checks.get(phase,False)):
                failed.append(name)
                self.blocked(name,phase,'Stage barrier rejected missing, changed, incomplete or failed stage outputs')
        if failed:
            raise RuntimeError(f'{phase} stage barrier failed for {len(failed)}/{checked} episodes; '
                'the next stage was not started: '+', '.join(failed[:8]))
        progress.update(self.args.count)
        if phase=='capture':self._capture_barrier_passed=True
        return checked

    def capture_signature(self,name):
        return capture_validation_identity(ROOT,name)['signature']

    def prefetch_validation(self,name):
        with self.mutex:
            if name not in self.echo_validations:
                self.echo_validations[name]=self.echo_validation_pool.submit(self._validate_capture_background,name)
            return self.echo_validations[name]

    def _validate_capture_background(self,name):
        folder=self.job/name;folder.mkdir(parents=True,exist_ok=True);started=time.time()
        signature=self.capture_signature(name);command=[PYTHON,'-u','scripts/validate_dataset.py','--episode',name,
            '--data-dir',str(_directory(ROOT,'data')),'--report-dir',str(folder/'validation'),'--no-progress','--no-preview']
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        result=dict(episode=name,started_unix=started,signature=signature,command=command,returncode=1)
        child=None
        try:
            if self.stop.is_set():raise KeyboardInterrupt()
            verifier=Builder(self.args)
            if verifier.reusable_capture_check(name):
                report=folder/'validation/dataset_validation.json'
                receipt=folder/'phase_state.json'
                report_sha=small_file_identity(report)['sha256']
                # Recheck the full dependency binding after reading provenance;
                # a mutation must fall through to ordinary validation.
                if verifier.reusable_capture_check(name) and self.capture_signature(name)==signature:
                    result.update(returncode=0,command=[],validation_execution='reused_process_full_capture',
                        source_receipt=str(receipt),source_report_sha256=report_sha,
                        source_finished_unix=None,source_full_decode_seconds=None)
                    return result
            if getattr(self.args,'correct_reference_centers',False):
                from reference_center_batch import _validated_capture_receipt
                previous=_validated_capture_receipt(ROOT,self.job,name)
                if previous is not None and previous['capture_signature']==signature:
                    result.update(returncode=0,command=[],validation_execution='reused_reference_center_full_decode',
                        source_receipt=str(folder/'reference_center_validation.json'),source_report_sha256=previous['report_sha256'],
                        source_finished_unix=previous['finished_unix'],source_full_decode_seconds=previous.get('full_decode_seconds'))
                    print(json.dumps(dict(event='reuse_full_capture_validation',**result)),flush=True)
                    return result
            with (folder/'validate_prefetch.log').open('ab') as output:
                child=subprocess.Popen(command,cwd=SOURCE_ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
                result['pid']=child.pid
                while child.poll() is None:
                    if self.stop.is_set():raise KeyboardInterrupt()
                    if time.time()-started>600:raise subprocess.TimeoutExpired(command,600)
                    time.sleep(.1)
                result['returncode']=child.returncode
            if self.capture_signature(name)!=signature:raise ValueError('Capture changed during full validation: '+name)
            return result
        except BaseException as exc:
            result['error']=repr(exc);raise
        finally:
            if child is not None and child.poll() is None:stop_child(child)
            result.update(finished_unix=time.time(),seconds=time.time()-started)
            previous=read(folder/'capture_prefetch.json',dict(attempts=[]))
            previous['attempts'].append(result);save(folder/'capture_prefetch.json',previous)

    def run_phase(self,phase):
        self.remember_phase_run(phase)
        self.state.setdefault('phase_runs',{})[phase]=dict(status='starting',started_unix=time.time(),queued=0,
            phase_run_id=self.run_id+':'+phase,rebuild_run_id=self.state.get('rebuild_run',{}).get('run_id') if self.rebuild_names else None)
        started=time.perf_counter()
        self.echo_validations={};self.echo_validation_pool=None
        if phase=='echo' and getattr(self.args,'echo_validation_workers',0)>0:
            self.echo_validation_pool=concurrent.futures.ThreadPoolExecutor(max_workers=self.args.echo_validation_workers)
        try:return self._run_phase(phase)
        finally:
            if self.echo_validation_pool is not None:
                self.echo_validation_pool.shutdown(wait=True,cancel_futures=True);self.echo_validation_pool=None
            run=self.state.setdefault('phase_runs',{}).setdefault(phase,{})
            run['duration_seconds']=time.perf_counter()-started
            if run.get('status') in ('starting','running'):run.update(status='interrupted',finished_unix=time.time())
            self.remember_phase_run(phase)
            self.publish_timing(force=True)

    def _run_phase(self,phase):
        self.state.update(stage=phase,active_phase=phase,phase_started_unix=time.time())
        pending=self.phase_tasks(phase)
        self.state['phase_runs'][phase].update(status='running',queued=len(pending))
        self.workers=[];affinity=None
        self.shared_planning=(phase=='plan' and getattr(self.args,'compute_backend','cpu')=='cuda'
            and self.rebuild_names is None and not getattr(self.args,'rebuild_all',False)
            and getattr(self.args,'production_root',None) is None)
        if pending:
            if phase=='capture':
                devices=discover_gpus([int(x) for x in self.args.gpus.split(',')])
                self.state['gpus']=devices
                if self.rebuild_names is None:
                    self.workers=[Worker(self.args,gpu,self,phase=phase) for gpu in devices[:len(pending)]]
                else:
                    by_uuid={gpu['uuid']:gpu for gpu in devices};affinity={}
                    for number in pending:
                        name=f'episode_{number:06d}';uid=self.rebuild_capture_affinity[name]
                        if uid not in by_uuid:raise ValueError('Original capture GPU is unavailable: '+name)
                        affinity[name]=dict(gpu_uuid=uid)
                    used={value['gpu_uuid'] for value in affinity.values()}
                    self.workers=[Worker(self.args,gpu,self,phase=phase) for gpu in devices if gpu['uuid'] in used]
            elif self.shared_planning:
                devices=discover_gpus([int(x) for x in self.args.gpus.split(',')])
                self.state['gpus']=devices
                # Keep every selected card available even at the tail: a pinned
                # retry may become portable after its next scenario redraw.
                per_device=getattr(self.args,'planning_workers_per_gpu',1)
                self.workers=[Worker(self.args,gpu,self,phase=phase,
                    worker_index=replica*len(devices)+index)
                    for replica in range(min(per_device,len(pending)))
                    for index,gpu in enumerate(devices)]
            elif getattr(self.args,'compute_backend','cpu')=='cuda':
                devices=discover_gpus([int(x) for x in self.args.gpus.split(',')])
                self.state['gpus']=devices;by_uuid={gpu['uuid']:gpu for gpu in devices}
                if phase=='echo':
                    ready=[]
                    for number in pending:
                        name=f'episode_{number:06d}'
                        required=self.state.get('echo_resume_bindings',{}).get(name,{}).get('gpu_uuid')
                        if required is not None and required not in by_uuid:
                            self.blocked(name,phase,'Existing IQ requires original physical GPU '+required+
                                '; not currently eligible. IQ preserved; resume when this GPU is available.')
                            print(json.dumps(dict(event='echo_resume_deferred',episode=name,
                                required_gpu_uuid=required,reason='original_gpu_unavailable')),flush=True)
                        else:ready.append(number)
                    pending=ready
                    self.state['phase_runs'][phase]['queued']=len(pending)
                affinity=self.state.setdefault('compute_affinity',{})
                for number in pending:
                    name=f'episode_{number:06d}'
                    previous=affinity.get(name)
                    if previous is None:
                        gpu=devices[(number-self.args.start)%len(devices)]
                    else:
                        gpu=by_uuid.get(previous.get('gpu_uuid'))
                        if gpu is None:raise ValueError('Frozen compute GPU is unavailable for '+name)
                    affinity[name]=dict(gpu=gpu['index'],gpu_uuid=gpu['uuid'])
                used={affinity[f'episode_{number:06d}']['gpu_uuid'] for number in pending}
                per_device=(getattr(self.args,'planning_workers_per_gpu',1) if phase=='plan'
                    else getattr(self.args,'echo_workers_per_gpu',1))
                counts={uid:sum(affinity[f'episode_{number:06d}']['gpu_uuid']==uid
                                for number in pending) for uid in used}
                # Independent CPU planning/detection processes share only the
                # queue for their original physical GPU. Each retains its own
                # configuration, child, claim and CUDA context; no route moves
                # between GPUs and capture/echo remain one worker per device.
                self.workers=[Worker(self.args,gpu,self,phase=phase,
                                    worker_index=replica*len(devices)+index)
                              for replica in range(per_device)
                              for index,gpu in enumerate(devices)
                              if counts.get(gpu['uuid'],0)>replica]
            else:
                count=self.args.planning_workers if phase=='plan' else self.args.echo_workers
                self.workers=[Worker(self.args,None,self,phase=phase,worker_index=i) for i in range(min(count,len(pending)))]
        self.state['phase_runs'][phase]['worker_count']=len(self.workers)
        self.state['phase_runs'][phase]['queue_policy']=(
            'shared_fresh_work_gpu_local_recovery' if self.shared_planning else
            'frozen_gpu_queues' if affinity is not None else 'shared_queue')
        self.publish()
        tasks=(PlanningTaskQueue(self.planning_task_affinity,[w.gpu['uuid'] for w in self.workers])
               if self.shared_planning else queue.Queue())
        per_gpu={uid:queue.Queue() for uid in dict.fromkeys(worker.gpu['uuid'] for worker in self.workers)} if affinity is not None else None
        for number in pending:
            target=per_gpu[affinity[f'episode_{number:06d}']['gpu_uuid']] if per_gpu is not None else tasks
            target.put(number)
        if self.workers:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
                futures=[pool.submit(w.run_queue,per_gpu[w.gpu['uuid']] if per_gpu is not None else tasks)
                         for w in self.workers]
                try:
                    while not all(f.done() for f in futures):
                        if self.stop.is_set():
                            if self.primary_worker_error is not None:raise self.primary_worker_error
                            raise KeyboardInterrupt()
                        for future in futures:
                            if future.done() and future.exception() is not None:future.result()
                        self.publish();time.sleep(.5)
                    if self.primary_worker_error is not None:raise self.primary_worker_error
                    for f in futures:f.result()
                except BaseException:
                    self.stop.set()
                    for worker in self.workers:
                        if worker.child is not None and worker.child.poll() is None:
                            try:worker.child.send_signal(signal.SIGINT)
                            except ProcessLookupError:pass
                    raise
        if self.stop.is_set():
            if self.primary_worker_error is not None:raise self.primary_worker_error
            raise KeyboardInterrupt()
        checked=self.verify_phase_barrier(phase)
        self.state['phase_runs'][phase].update(status='finished',finished_unix=time.time(),verified_episodes=checked)
        self.publish()
        # Every worker has joined and close_scene() has completed before the
        # caller advances to the next stage. This is the actual batch barrier.
        print(json.dumps(dict(event='phase_finished',phase=phase,counts=self.state['phase_counts'][phase])),flush=True)

    def run(self):
        lock=(_directory(ROOT,'reports/.dataset_build.lock')).open('a+')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close();raise SystemExit('A dataset builder is already running')
        old_handlers={}
        def interrupt(signum,frame):
            self.stop.set()
            for worker in self.workers:
                if worker.child is not None and worker.child.poll() is None:
                    try:worker.child.send_signal(signal.SIGINT)
                    except ProcessLookupError:pass
            if self.post_child is not None and self.post_child.poll() is None:
                try:self.post_child.send_signal(signal.SIGINT)
                except ProcessLookupError:pass
            raise KeyboardInterrupt()
        try:
            for signum in (signal.SIGINT,signal.SIGTERM):
                old_handlers[signum]=signal.getsignal(signum);signal.signal(signum,interrupt)
            if getattr(self.args,'correct_reference_centers',False):
                from reference_center_batch import prepare_correction_batch
                def correction_progress(**values):
                    self.state.update(values,pid=os.getpid(),status='running',
                        start=self.args.start,count=self.args.count)
                    self.publish()
                prepare_correction_batch(ROOT,self.job,self.args,correction_progress)
                self.state=read(self.path,{})
            self.prepare_production_run()
            self.prepare_whole_batch_run()
            self.prepare_rebuild_run()
            self.prepare_planning_restart_run()
            self.prepare_capture_runtime_restart()
            self.prepare_echo_runtime_restart()
            snapshot=self.job/'configuration_at_start.json'
            if not snapshot.exists() and not self.state.get('episodes'):
                if resampling.coverage_policy(read(ROOT/'configs/dataset_config.json')) is not None:
                    save(snapshot,prepared_batch_configuration(ROOT))
            balanced_batch=resampling.coverage_policy(self.dataset_configuration()) is not None
            if balanced_batch and self.dataset_configuration()!=read(ROOT/'configs/dataset_config.json'):
                raise ValueError('Frozen balanced-batch dataset configuration changed; refusing mixed-policy resume')
            if self.whole_batch_transaction is not None or balanced_batch:
                current_implementation=implementation_identity(SOURCE_ROOT)
                previous_implementation=self.state.get('implementation_identity')
                if previous_implementation is not None and previous_implementation!=current_implementation:
                    raise ValueError('Frozen new-batch implementation changed; refusing incompatible resume')
                self.state['implementation_identity']=current_implementation
            self.run_started=True
            names={f'episode_{i:06d}' for i in range(self.args.start,self.args.start+self.args.count)}
            self.state['episodes']={k:v for k,v in self.state.get('episodes',{}).items() if k in names}
            self.state.update(status='running',mode='staged_batch',pid=os.getpid(),start=self.args.start,count=self.args.count,
                resumed_unix=time.time(),requested_phase=self.args.phase,current_episode=None,stage='starting',child_pid=None,
                planning_workers=self.args.planning_workers,echo_workers=self.args.echo_workers,
                planning_workers_per_gpu=getattr(self.args,'planning_workers_per_gpu',1),
                compute_backend=getattr(self.args,'compute_backend','cpu'),
                search_strategy_revision=getattr(self.args,'search_strategy_revision',None))
            for key in ('command','attempt','error','stage_started_unix'):self.state.pop(key,None)
            self.publish()
            requested=(('capture','echo') if getattr(self.args,'production_root',None) is not None else PHASES) if self.args.phase=='all' else (self.args.phase,)
            for phase in requested:
                self.run_phase(phase)
            counts=self.state['phase_counts'][requested[-1] if requested else 'echo']
            all_passed=counts['passed']==self.args.count
            self.state.update(status='phase_complete' if self.args.phase!='all' and all_passed else 'incomplete',
                stage='finished',active_phase=None)
            if self.state['completed']==self.args.count:
                self.state['core_complete']=True
                if self.args.phase=='all':
                    self.state.update(status='complete',stage='finished',active_phase=None,
                        products=['rgb','mixed_iq'],completion_scope='Complete RGB and mixed complex IQ integrity',
                        processing=dict(status='not_requested',products=[],reason='Dataset construction stops after mixed IQ validation'))
        except BaseException as exc:
            if not self.run_started:
                if getattr(self.args,'correct_reference_centers',False):
                    self.state.update(status='interrupted',error=type(exc).__name__+': '+str(exc),
                        stage='reference_center_preparation_stopped',active_phase=None)
                    self.publish()
                raise
            if isinstance(exc,KeyboardInterrupt) and self.primary_worker_error is not None:exc=self.primary_worker_error
            self.stop.set();self.state.update(status='interrupted',error=type(exc).__name__+': '+str(exc),
                error_type=type(exc).__name__,stage='stopped',active_phase=None)
            print('[workflow] Stopped: '+self.state['error']+'; status: '+str(self.path),file=sys.stderr,flush=True)
            for phase,run in self.state.get('phase_runs',{}).items():
                if run.get('status')=='running':run.update(status='interrupted',finished_unix=time.time())
        finally:
            if self.run_started:
                self.finish_rebuild_run()
                self.publish()
                self.publish_timing(force=True)
            for signum,handler in old_handlers.items():signal.signal(signum,handler)
            lock.close()
        return 0 if self.state['status'] in ('complete','phase_complete') else 1


def validate_published(args):
    """Verify self-contained published data without reviving old source inputs."""
    import publish_dataset
    if read(Path(args.data_root)/'protocol.json',{}).get('schema')==publish_dataset.SCHEMA:
        return publish_dataset.validate(args.data_root,args.start,args.count,args.status)
    import generate_optical_center_dataset as optical
    from PIL import Image
    raw=Path(args.data_root).absolute();check_real_path(raw)
    protocol=optical.read(raw/'protocol.json');index=optical.read(raw/'dataset.json')
    checksum=optical.sha(raw/'protocol.json')
    if (protocol.get('schema')!=optical.SCHEMA or index.get('protocol_sha256')!=checksum
            or optical.read(raw/'splits.json')!=protocol['splits'] or index['counts']!=protocol['counts']):
        raise ValueError('Published dataset identity or split coverage differs')
    expected=sorted(protocol['episodes'])
    if sorted(path.name for path in raw.glob('episode_*') if path.is_dir())!=expected:
        raise ValueError('Published episode directory coverage differs')
    if sorted(name for part in protocol['splits'].values() for name in part)!=expected:
        raise ValueError('Published splits must cover each episode exactly once')
    if args.status:
        print(json.dumps(dict(status='published',counts=index['counts'],data_root=str(raw),
            verification='Inventory only; use --validate for full content validation'),ensure_ascii=False));return 0
    selected=[f'episode_{number:06d}' for number in range(args.start,args.start+args.count)]
    if not set(selected)<=set(expected):raise ValueError('Validation selection is outside the published dataset')
    indexed={record['episode_id']:record for record in index['episodes']}
    if len(indexed)!=len(expected) or sorted(indexed)!=expected:raise ValueError('Published index coverage differs')
    total=0
    for ordinal,name in enumerate(selected,1):
        record=optical.validate_episode(raw,raw,name,protocol,verify_source=False)
        if record!=indexed[name]:raise ValueError('Published episode index differs: '+name)
        capture=optical.read(raw/name/'metadata.json')
        for row in optical.rows(raw/name/'frames.jsonl'):
            path=raw/name/row['rgb_path'];check_real_path(path)
            if not path.is_relative_to(raw/name) or '..' in Path(row['rgb_path']).parts:raise ValueError('RGB path escaped episode')
            with Image.open(path) as picture:
                picture.load()
                if picture.size!=tuple(capture['resolution']):
                    raise ValueError('RGB resolution differs: '+str(path))
        total+=record['frames']
        if ordinal%25==0:print(json.dumps(dict(event='validation_progress',episodes=ordinal,total=len(selected))),flush=True)
    print(json.dumps(dict(status='complete' if selected==expected else 'selection_validated',
        episodes=len(selected),frames=total,data_root=str(raw),IQ_sha256_verified=True,RGB_decoded=True,
        source_capture_required=False,regenerated=False),ensure_ascii=False));return 0


def pipeline_arguments(arguments):
    result=[];skip=False
    values={'--output-root','--phase','--planning-root','--production-root','--data-root'}
    switches={'--background','--render-qualified-planning','--status','--validate','--overwrite'}
    for item in arguments:
        if skip:skip=False;continue
        key=item.split('=',1)[0]
        if key in values:
            skip='=' not in item;continue
        if key not in switches:result.append(item)
    return result


def pipeline_child(command):
    """Forward stop signals to the owned stage and wait for its cleanup."""
    child=subprocess.Popen(command,cwd=SOURCE_ROOT)
    handlers={}
    def stop(signum,frame):
        if child.poll() is None:
            try:child.send_signal(signum)
            except ProcessLookupError:pass
    try:
        for signum in (signal.SIGINT,signal.SIGTERM):
            handlers[signum]=signal.signal(signum,stop)
        return child.wait()
    finally:
        for signum,handler in handlers.items():signal.signal(signum,handler)


def run_pipeline(args,arguments):
    """One command for isolated planning, capture and mixed-IQ barriers."""
    root=Path(args.output_root).absolute();check_real_path(root);root=root.resolve()
    workspace=SOURCE_ROOT.parents[1]
    if (workspace.is_relative_to(root) or root.is_relative_to(workspace/'data')
            or root.is_relative_to(workspace/'code') or root.is_relative_to(workspace/'results/BS_echo')):
        raise ValueError('--output-root must be separate from source and the published data')
    if (args.phase!='all' or args.planning_root or args.production_root or args.rebuild_all
            or args.rebuild_failed or args.correct_reference_centers or args.render_qualified_planning
            or args.restart_unfinished_planning or args.validate):
        raise ValueError('--output-root runs the full pipeline; do not combine phase/root/rebuild modes')
    if args.compute_backend!='cuda':raise ValueError('The unified new-data pipeline requires --compute-backend cuda')
    if args.overwrite and (args.start!=1 or args.count!=1000 or args.observer_reference!='camera_optical_center'):
        raise ValueError('--overwrite requires all 1000 episodes and camera_optical_center IQ')
    publication=root/'publication.json'
    if publication.exists() and not args.overwrite:
        raise ValueError('This workspace has entered publication; resume with --overwrite')
    common=pipeline_arguments(arguments)
    script=str(Path(__file__).resolve())
    if args.status:
        if publication.exists():
            print(json.dumps(read(publication),ensure_ascii=False));return 0
        if not (root/'planning_workspace.json').exists():
            print(json.dumps(dict(status='not_started',output_root=str(root),overwrite=args.overwrite)));return 0
        marker='--production-root' if (root/'production_workspace.json').exists() else '--planning-root'
        return subprocess.call([PYTHON,'-u',script,*common,marker,str(root),'--phase','all' if marker=='--production-root' else 'plan','--status'])
    root.parent.mkdir(parents=True,exist_ok=True)
    if args.background:
        log=root.parent/(root.name+'.pipeline.log')
        with log.open('ab') as stream:
            child=subprocess.Popen([PYTHON,'-u',script,*[item for item in arguments if item!='--background']],
                cwd=SOURCE_ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid,log=str(log))));return 0
    with (root.parent/('.'+root.name+'.pipeline.lock')).open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.overwrite:
            import publish_dataset
            if publication.exists():
                if read(publication)['configuration_sha256']!=batch_digest(prepared_batch_configuration(SOURCE_ROOT)):
                    raise ValueError('Published replacement configuration changed; use a fresh --output-root with --overwrite')
                publish_dataset.publish(root,workspace)
                return 0
        if not (root/'production_workspace.json').exists():
            command=[PYTHON,'-u',script,*common,'--planning-root',str(root),'--phase','plan']
            if read(SOURCE_ROOT/'configs/dataset_config.json',{}).get('render_quality_policy',{}).get('enabled'):
                command.append('--render-qualified-planning')
            code=pipeline_child(command)
            if code:return code
        # A completed batch goes directly to publication. The publisher still
        # verifies every episode against its producer proof or full fallback.
        state = read(root/'reports/production_000001_1000/status.json', {})
        if (args.overwrite and state.get('status') == 'complete' and state.get('core_complete') is True
                and state.get('completed') == 1000
                and all(state.get('phase_counts', {}).get(p, {}).get('passed') == 1000
                        for p in ('plan', 'capture', 'echo'))):
            publish_dataset.publish(root, workspace, production_contract(root, resume=True),
                                    workers=args.validation_workers)
            return 0
        # Changed or incomplete episodes continue through their stage checks.
        code=pipeline_child([PYTHON,'-u',script,*common,'--production-root',str(root),'--phase','all'])
        if not code and args.overwrite:
            publish_dataset.publish(root,workspace,production_contract(root,resume=True),
                                    workers=args.validation_workers)
        return code


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int,default=1000)
    p.add_argument('--phase',choices=('all','plan','capture','echo'),default='all')
    p.add_argument('--output-root',type=Path,help='New isolated batch: automatically plan, capture, generate and validate mixed IQ; repeat the same command to resume')
    p.add_argument('--overwrite',action='store_true',help='Publish the fully validated 1000-episode batch over project data (RGB and mixed IQ); remove old data after commit (shell default)')
    p.add_argument('--validate',action='store_true',help='Read-only full validation of the published optical-center dataset (also the default without a build root)')
    p.add_argument('--data-root',type=Path,default=SOURCE_ROOT.parents[1]/'data',help='Published dataset to validate')
    p.add_argument('--observer-reference',choices=('camera_optical_center','body'),default='camera_optical_center',
                   help='Observer IQ scatter reference for production; body is only for explicit historical compatibility')
    p.add_argument('--planning-root',type=Path,
                   help='Independent plan-only output root; shared source code, isolated plans/configs/stations/reports/previews')
    p.add_argument('--render-qualified-planning',action='store_true',
                   help='New isolated plan workspace only: render every candidate frame before accepting plans, reuse passing RGB in production')
    p.add_argument('--production-root',type=Path,
                   help='Continue completed isolated plans: capture and mixed IQ; never replan or rewrite planning evidence')
    p.add_argument('--planning-workers',type=int,default=12,
                   help='CPU planning worker count; CUDA uses --planning-workers-per-gpu')
    p.add_argument('--echo-workers',type=int,default=2)
    p.add_argument('--validation-workers',type=int,default=4,
                   help='CPU threads for read-only per-episode stage checks (default: 4)')
    p.add_argument('--echo-workers-per-gpu',type=int,default=1,choices=(1,2))
    p.add_argument('--echo-validation-workers',type=int,default=2,choices=range(0,9))
    p.add_argument('--echo-write-batch-frames',type=int,default=8,choices=range(1,33))
    p.add_argument('--persistent-echo',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--persistent-planning',action=argparse.BooleanOptionalAction,default=True,
        help='Reuse one serial planner and readonly map/ground/mesh caches per worker')
    p.add_argument('--planning-workers-per-gpu',type=int,default=1,
                   help='CUDA planning processes per GPU (1-2); rendered planning requires exactly one')
    p.add_argument('--compute-backend',choices=('cpu','cuda'),default='cuda',
                   help='CUDA planning shares fresh tasks across GPUs and pins existing recovery cursors; echo/rebuild retain frozen GPU queues')
    p.add_argument('--gpus',default='0,1,2,3,4,5')
    p.add_argument('--rebuild-failed',default=None,metavar='IDS',
                   help='Explicit comma-separated failed episode IDs; archive and rebuild their full chain in this original job')
    p.add_argument('--resume-rebuild',action='store_true',
                   help='Resume the persisted rebuild generation, including an incomplete bounded search')
    p.add_argument('--rebuild-all',action='store_true',
                   help='Explicitly archive/replace the same complete 1000-episode batch; repeat to resume the same transaction')
    p.add_argument('--batch-generation',type=int,
                   help='With --rebuild-all: explicitly begin/resume a new whole-batch generation >=2; preserve preceding archives')
    p.add_argument('--correct-reference-centers',action='store_true',
                   help='Preserve existing RGB/depth and trajectories; correct centre labels, qualify fixed RF stations, regenerate IQ and FFT')
    p.add_argument('--restart-unfinished-planning',action='store_true',
                   help='Audit a source transition and create fresh search generations only for unfinished frozen scenarios')
    p.add_argument('--preserve-planning-cursors',action='store_true',
                   help='Explicit audited configuration-scope source transition retaining original attempts/RNG/history')
    p.add_argument('--planning-restart-baseline',type=Path,
                   help='First restart only: pre-edit project snapshot with scripts matching the old frozen implementation')
    p.add_argument('--capture-runtime-baseline',type=Path,
                   help='Explicit capture-only source transition after all original plans passed; preserve existing data')
    p.add_argument('--echo-runtime-baseline',type=Path,help='Explicit IO-only echo upgrade preserving existing IQ')
    p.add_argument('--attempts',type=int,default=1000000,
                   help='Absolute geometry-attempt limit; resumed searches continue from their committed checkpoint')
    p.add_argument('--capture-retries',type=int,default=2);p.add_argument('--reserve-gib',type=float,default=150.)
    p.add_argument('--planning-rounds',type=int,default=3,help='Persistent per-episode planning round limit; increase explicitly for more search')
    p.add_argument('--scenario-geometry-attempts',type=int,default=10000,
                   help='Maximum geometric proposals per scenario before a journaled redraw')
    p.add_argument('--scenario-route-candidates',type=int,default=8,
                   help='Maximum complete routes searched per scenario before a redraw')
    p.add_argument('--max-scenario-resamples',type=int,default=-1,
                   help='-1: use the frozen balanced-scene max_scene_draws limit (legacy: unlimited); 0 disables redraws')
    p.add_argument('--radar-candidates',type=int,default=8)
    p.add_argument('--station-candidates',type=int,default=1200);p.add_argument('--station-refinements',type=int,default=300)
    p.add_argument('--image-rpc-mode',choices=('serial','paired'),default='paired')
    p.add_argument('--render-max-fps',type=float,default=120.,help='Bounded capture render cap (1..120), independent of dataset motion')
    p.add_argument('--background',action='store_true');p.add_argument('--status',action='store_true')
    args=p.parse_args()
    if not 1<=args.validation_workers<=16:p.error('--validation-workers must be between 1 and 16')
    if args.start<1 or args.count<1:p.error('--start and --count must be positive')
    try:
        if args.overwrite and args.output_root is None:p.error('--overwrite requires --output-root (the shell supplies its default)')
        if args.output_root is not None:return run_pipeline(args,sys.argv[1:])
        legacy=any((args.planning_root,args.production_root,args.rebuild_all,args.rebuild_failed,args.correct_reference_centers))
        if args.validate or not legacy:
            if args.validate and legacy:p.error('--validate cannot combine build modes')
            if args.phase!='all' and not args.validate:p.error('Select --output-root or an existing --planning-root/--production-root for stage execution')
            return validate_published(args)
    except (ValueError,OSError,KeyError,TypeError) as exc:p.error(str(exc))
    quality=read(SOURCE_ROOT/'configs/dataset_config.json',{}).get('render_quality_policy',{})
    if (not args.status and args.phase in ('all','plan') and args.production_root is None
            and isinstance(quality,dict) and quality.get('enabled') and not args.render_qualified_planning):
        p.error('Enabled render_quality_policy requires new --planning-root --phase plan --render-qualified-planning; geometry alone is not acceptance')
    if args.render_qualified_planning and (args.planning_root is None or args.production_root is not None
            or args.phase!='plan' or args.compute_backend!='cuda' or args.planning_workers_per_gpu!=1):
        p.error('--render-qualified-planning requires a new --planning-root, --phase plan, --compute-backend cuda and --planning-workers-per-gpu 1')
    if args.correct_reference_centers and (args.start!=1 or args.count!=1000 or args.phase!='all'
            or args.rebuild_all or args.rebuild_failed is not None or args.resume_rebuild
            or args.restart_unfinished_planning or args.capture_runtime_baseline is not None
            or args.echo_runtime_baseline is not None):
        p.error('--correct-reference-centers requires the complete original 1..1000 batch and --phase all without rebuild/source-transition flags')
    if not 1<=args.render_max_fps<=120:p.error('--render-max-fps must be finite and between 1 and 120')
    if args.capture_runtime_baseline is not None and (not args.rebuild_all or args.phase not in ('all','capture')
            or args.restart_unfinished_planning or args.rebuild_failed is not None):
        p.error('--capture-runtime-baseline requires --rebuild-all --phase all/capture without planning/rebuild-failed transitions')
    if args.echo_runtime_baseline is not None and (not args.rebuild_all or args.phase not in ('all','echo') or args.capture_runtime_baseline is not None or args.restart_unfinished_planning or args.rebuild_failed is not None):
        p.error('--echo-runtime-baseline requires the original --rebuild-all batch without another source transition')
    try:resampling.policy(args)
    except ValueError as exc:p.error(str(exc))
    if args.rebuild_all and (args.start!=1 or args.count!=1000 or args.rebuild_failed or args.resume_rebuild):
        p.error('--rebuild-all requires --start 1 --count 1000 and cannot combine failed-rebuild flags')
    if args.batch_generation is not None and (not args.rebuild_all or args.batch_generation<2 or args.correct_reference_centers):
        p.error('--batch-generation requires --rebuild-all and an integer >=2; cannot combine correction mode')
    if args.restart_unfinished_planning and (not args.rebuild_all or args.phase not in ('all','plan')):
        p.error('--restart-unfinished-planning requires --rebuild-all and --phase all/plan')
    if args.preserve_planning_cursors and not args.restart_unfinished_planning:
        p.error('--preserve-planning-cursors requires --restart-unfinished-planning')
    if args.planning_restart_baseline is not None and not args.restart_unfinished_planning:
        p.error('--planning-restart-baseline requires --restart-unfinished-planning')
    if not 1<=args.planning_workers_per_gpu<=2:p.error('CUDA planning workers per GPU must be 1 or 2')
    args.rebuild_failed_ids=None
    if args.rebuild_failed is not None:
        try:args.rebuild_failed_ids=tuple(sorted(int(x) for x in args.rebuild_failed.split(',')))
        except ValueError:p.error('--rebuild-failed must contain comma-separated integer episode IDs')
        values=args.rebuild_failed_ids
        if not values or len(values)!=len(set(values)) or any(n<args.start or n>=args.start+args.count for n in values):
            p.error('--rebuild-failed IDs must be unique and inside the original job range')
        if args.phase!='all' or args.compute_backend!='cuda':
            p.error('--rebuild-failed requires --phase all --compute-backend cuda')
    if args.resume_rebuild and args.rebuild_failed_ids is None:p.error('--resume-rebuild requires --rebuild-failed')
    try:ids=[int(x) for x in args.gpus.split(',')]
    except ValueError:p.error('--gpus must be comma-separated integer indices')
    if (not ids or len(ids)!=len(set(ids)) or min(ids)<0 or min(args.start,args.count,args.attempts,args.capture_retries,
            args.planning_rounds,args.radar_candidates,args.station_candidates,args.planning_workers,args.echo_workers)<1
            or args.station_refinements<0 or args.reserve_gib<0):p.error('Invalid worker parameters')
    try:
        configure_planning_root(args)
        configure_production_root(args)
    except (ValueError,OSError) as exc:p.error(str(exc))
    args.search_strategy_revision=None
    if not args.status and args.phase in ('all','plan') and args.production_root is None:
        import joint_station_search
        args.search_strategy_revision=getattr(joint_station_search,'SEARCH_STRATEGY_REVISION','legacy_joint_v1')
    coordinator=Coordinator(args)
    if args.status:
        state=read(coordinator.path,{'status':'not_started'});state['process_alive']=alive(state['pid']) if 'pid' in state else False
        state.pop('episodes',None);print(json.dumps(state,indent=2,ensure_ascii=False));return 0
    if args.background:
        if args.rebuild_all:
            # Prepare before opening the new parallel.log. Otherwise its open
            # stdout inode would be moved into the old job archive mid-run.
            with (_directory(ROOT,'reports/.dataset_build.lock')).open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                prepare_whole_batch(ROOT,coordinator.job,args.start,args.count,args.phase,batch_generation=args.batch_generation)
        command=[PYTHON,'-u',str(Path(__file__).resolve()),*[x for x in sys.argv[1:] if x!='--background']]
        with (coordinator.job/'parallel.log').open('ab') as log:
            proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=SOURCE_ROOT)
        print(json.dumps(dict(pid=proc.pid,log=str(coordinator.job/'parallel.log'))));return 0
    return coordinator.run()
if __name__=='__main__':raise SystemExit(main())
