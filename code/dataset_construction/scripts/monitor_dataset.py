#!/usr/bin/env python3
"""Read-only live monitoring of the active dataset batch; never controls workers."""
import argparse,datetime,fcntl,json,os,shutil,subprocess,time
from pathlib import Path
from runtime_layout import directory
SOURCE_ROOT=Path(__file__).resolve().parents[1]
ROOT=SOURCE_ROOT
PLANNING_ONLY=False
TZ=datetime.timezone(datetime.timedelta(hours=8))

def configure_planning_root(path,start,count):
    """Select an existing isolated planning workspace without initializing it."""
    if path is None:return
    requested=Path(path).absolute()
    if any(item.is_symlink() for item in (requested,*requested.parents)):
        raise ValueError('Planning monitor root must not contain symbolic links')
    requested=requested.resolve();marker=requested/'planning_workspace.json'
    if marker.is_symlink() or not marker.is_file():
        raise ValueError('Planning monitor requires an existing planning_workspace.json')
    contract=read(marker)
    expected=dict(version=1,source_root=str(SOURCE_ROOT),output_root=str(requested),
        start=start,count=count)
    if (not isinstance(contract,dict) or any(contract.get(key)!=value for key,value in expected.items()) or
            contract.get('mode') not in ('isolated_plan_only','isolated_render_qualified_planning') or
            any(type(contract.get(key)) is not int for key in ('version','start','count')) or
            contract.get('status') not in ('preparing','ready')):
        raise ValueError('Planning workspace source/output root, episode range or manifest type differs')
    if (requested==SOURCE_ROOT or SOURCE_ROOT.is_relative_to(requested) or
            (requested.is_relative_to(SOURCE_ROOT) and not requested.is_relative_to(directory(SOURCE_ROOT,'batches')))):
        raise ValueError('Planning monitor root must be independent of protected source/data paths')
    global ROOT,PLANNING_ONLY
    ROOT=requested;PLANNING_ONLY=True

def configure_production_root(path,start,count):
    if path is None:return
    requested=Path(path).absolute()
    if any(item.is_symlink() for item in (requested,*requested.parents)):
        raise ValueError('Production monitor root must not contain symbolic links')
    requested=requested.resolve();marker=requested/'production_workspace.json'
    if marker.is_symlink():raise ValueError('Linked production manifest')
    contract=read(marker,{})
    if (contract.get('version')!=1 or contract.get('mode')!='isolated_production'
            or contract.get('status')!='ready' or contract.get('source_root')!=str(SOURCE_ROOT)
            or contract.get('output_root')!=str(requested)
            or any(type(contract.get(k)) is not int for k in ('start','count'))
            or start<contract['start'] or start+count>contract['start']+contract['count']):
        raise ValueError('Production monitor requires its original workspace and a valid batch selection')
    if requested==SOURCE_ROOT or SOURCE_ROOT.is_relative_to(requested):raise ValueError('Invalid production root')
    global ROOT,PLANNING_ONLY
    ROOT=requested;PLANNING_ONLY=False


def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default

def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def live(pid,expected=None):
    try:
        raw=Path(f'/proc/{int(pid)}/cmdline').read_bytes()
        stat=Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')',1)[1].split()
        return stat[0]!='Z' and (expected is None or expected.encode() in raw)
    except (OSError,ValueError,TypeError):return False

def frames(path):
    try:return sum(1 for line in path.open() if line.strip())
    except OSError:return 0

def joint_progress(job,name,worker):
    """Read the active episode's report, ignoring a previous worker assignment."""
    folder=job/name
    state=read(folder/'planning_state.json',{})
    report_path=worker.get('joint_report') or state.get('active_report')
    if report_path is None:return None
    path=Path(report_path)
    if path.parent.resolve()!=folder.resolve():
        report_path=state.get('active_report')
        if report_path is None:return None
        path=Path(report_path)
        if path.parent.resolve()!=folder.resolve():return None
    report=read(path,{})
    if report.get('episode') not in (None,name):return None
    if not report:return None
    offset=report.get('candidate_offset',0)
    next_offset=report.get('next_candidate_offset',offset)
    round_state=state if state.get('active_report')==str(path) else {}
    budget=round_state.get('round_budget',report.get('candidate_budget'))
    tested=report.get('candidates_tested',0)
    if budget is not None and report.get('candidate_budget') is not None:
        tested+=max(0,budget-report['candidate_budget'])
    return dict(round=round_state.get('active_round',worker.get('planning_round')),
        status=report.get('status'),active_candidate_index=report.get('active_candidate_index'),
        candidates_tested=tested,candidate_budget=budget,
        candidate_offset=offset,next_candidate_offset=next_offset,
        run_candidates_tested=report.get('candidates_tested',0),
        run_candidate_budget=report.get('candidate_budget'),report_path=str(path))

def snapshot(job,history):
    now=time.time();state=read(job/'status.json',{})
    completed=int(state.get('completed',0));total=int(state.get('count',1000))
    planning_only=PLANNING_ONLY;episodes=state.get('episodes',{})
    plan_counts=state.get('phase_counts',{}).get('plan',{})
    plan_passed=int(plan_counts.get('passed',sum(v.get('phases',{}).get('plan',{}).get('status')=='passed' for v in episodes.values())))
    progress_completed=plan_passed if planning_only else completed
    resumed=state.get('resumed_unix',state.get('started_unix'))
    cutoff=max(now-3600,float(resumed)) if resumed is not None else now-3600
    history.append((now,progress_completed));history[:]=[x for x in history if x[0]>=cutoff]
    if planning_only:
        phase_rows=[v.get('phases',{}).get('plan',{}) for v in episodes.values()]
        new_completed=sum(v.get('status')=='passed' and isinstance(v.get('updated_unix'),(int,float)) and
            resumed is not None and float(resumed)<=v['updated_unix']<=now for v in phase_rows)
    else:
        new_completed=sum(v.get('status')=='complete' and
            isinstance(v.get('completed_unix'),(int,float)) and resumed is not None and
            float(resumed)<=v['completed_unix']<=now for v in episodes.values())
    end=now if state.get('status')=='running' else min(now,float(state.get('updated_unix',now)))
    elapsed=max(0.,end-float(resumed)) if resumed is not None else None
    rate=None;window='waiting for at least 3 new completions'
    if new_completed>=3:
        rate=new_completed/max(1.,elapsed if planning_only else now-float(resumed));window='new completions since coordinator resume'
    earlier=[x for x in history if now-x[0]>=600]
    if earlier:
        old=earlier[0];count=progress_completed-old[1]
        if count>=3:rate=count/(now-old[0]);window='recent monitoring window'
    # Legacy records may lack completion timestamps; observed increases still
    # provide a valid estimate, unlike dividing all restored data by uptime.
    elif len(history)>1 and progress_completed-history[0][1]>=3:
        rate=(progress_completed-history[0][1])/max(1.,now-history[0][0]);window='new completions since monitoring began'
    eta=(total-progress_completed)/rate if rate is not None and rate>0 else None
    if planning_only and progress_completed>=total:eta=0.
    process_alive=live(state.get('pid'),'build_dataset_parallel.py')
    active={w.get('current_episode'):worker for worker,w in state.get('workers',{}).items()
        if state.get('status')=='running' and process_alive and w.get('current_episode') and
        w.get('status') not in ('stopped','interrupted') and w.get('stage')!='idle'}
    retrying={name:dict(worker=worker,previous_result=episodes[name]) for name,worker in active.items()
        if episodes.get(name,{}).get('status') in ('failed','retry_pending')}
    alerts=[]
    if state.get('status')=='running' and not process_alive:alerts.append('Coordinator process is no longer alive')
    age=now-float(state.get('updated_unix',now))
    if state.get('status')=='running' and age>120:alerts.append(f'Coordinator heartbeat stale: {age:.0f}s')
    free=shutil.disk_usage(ROOT).free
    if free<200*1024**3:alerts.append(f'Disk space low: {free/1024**3:.1f} GiB')
    workers=[]
    for worker,w in state.get('workers',{}).items():
        name=w.get('current_episode');stage=w.get('stage')
        stage_started=w.get('stage_started_unix')
        duration=now-float(now if stage_started is None else stage_started)
        row={k:w.get(k) for k in ['gpu','port','stage','phase','current_episode','status','child_pid']}
        row['worker_id']=worker
        row['stage_seconds']=round(duration)
        row['child_alive']=live(w.get('child_pid')) if w.get('child_pid') else False
        if name in retrying:row['episode_status']='retrying'
        count=None;expected=None;activity=None
        if name:
            data=directory(ROOT,'data')/name
            meta=read(data/'metadata.json',{})
            if stage=='capture':
                count=frames(data/'frames.jsonl');expected=meta.get('planned_frame_count')
                try:activity=(data/'frames.jsonl').stat().st_mtime
                except OSError:pass
            elif stage in ('echo','verify_echo'):
                paths=[directory(ROOT,'data')/name/'echoes/metadata.json',
                    job/'workers'/worker/'data'/name/'echoes/metadata.json',
                    job/'workers'/worker/'echoes'/name/'metadata.json',
                    ROOT/'echoes'/name/'metadata.json']
                for path in paths:
                    echo=read(path)
                    if echo:
                        count=echo.get('frame_count');expected=echo.get('planned_frame_count')
                        try:activity=path.stat().st_mtime
                        except OSError:pass
                        break
            if stage=='plan':
                row['joint_planning']=joint_progress(job,name,w)
                log=job/name/'plan.log'
                try:activity=log.stat().st_mtime
                except OSError:pass
        row.update(frame_count=count,planned_frames=expected)
        if stage in ('capture','echo','verify_echo') and duration>300 and (activity is None or now-activity>300):
            alerts.append(f'{worker} {name}: {stage} has had no committed frame activity for over 5 min')
        if stage=='plan' and duration>2700:alerts.append(f'{worker} {name}: planning exceeds 45 min; inspect constraints/site search')
        workers.append(row)
    recorded_failures={k:v for k,v in episodes.items() if v.get('status')=='failed'}
    failures={k:v for k,v in recorded_failures.items() if k not in retrying}
    retry_pending=sum(v.get('status')=='retry_pending' and k not in retrying for k,v in episodes.items())
    return dict(observed_unix=now,local_time=datetime.datetime.fromtimestamp(now,TZ).strftime('%Y-%m-%d %H:%M:%S +08:00'),
        status=state.get('status','unknown'),pid=state.get('pid'),process_alive=process_alive,
        source_root=str(SOURCE_ROOT),output_root=str(ROOT),
        planning_only=planning_only,progress_completed=progress_completed,
        planning_passed=plan_passed,planning_failed=int(plan_counts.get('failed',0)),
        planning_running=sum(w.get('stage')=='plan' and w.get('current_episode') in active for w in state.get('workers',{}).values()),
        run_elapsed_seconds=None if elapsed is None else round(elapsed,1),planning_eta_seconds=eta if planning_only else None,
        active_phase=state.get('active_phase'),phase_counts=state.get('phase_counts'),
        processing_status=state.get('processing',{}).get('status'),
        processing_stage=state.get('processing',{}).get('active_stage'),
        observer_qualified_complete=state.get('observer_qualified_complete'),
        completed=completed,total=total,percent=round(100*completed/max(total,1),2),
        completed_frames=state.get('completed_frames',0),failed=len(failures),failures=failures,
        retry_pending=retry_pending,retrying=len(retrying),retrying_episodes=retrying,
        recorded_failed=len(recorded_failures),completed_since_resume=new_completed,
        restored_completed=progress_completed-new_completed,
        heartbeat_age_seconds=round(age,1),free_gib=round(free/1024**3,1),
        estimated_groups_per_hour=round(rate*3600,2) if rate is not None else None,
        estimated_remaining_hours=round(eta/3600,1) if eta is not None else None,
        estimate_basis=window,workers=workers,alerts=alerts)

def render(s):
    rate=s.get('estimated_groups_per_hour')
    estimate=(f"Estimated {rate:.1f} groups/hour | Remaining ~{s['estimated_remaining_hours']} hours"
        if rate is not None else 'Estimate pending: collecting at least 3 new completions')
    if s.get('active_phase')=='processing':estimate='Core data finished; FFT/observer acceptance is still running (no ETA)'
    lines=[f"{s['local_time']}  {s['status']}  Coordinator alive: {s['process_alive']}",
        f"Core data complete {s['completed']}/{s['total']} ({s['percent']}%) | Frames {s['completed_frames']} | Failed {s['failed']} | Retrying {s.get('retrying',0)} | Retry pending {s.get('retry_pending',0)}",
        f"Free disk {s['free_gib']:.1f} GiB | {estimate}"]
    if s.get('planning_only'):
        def duration(value):
            if value is None:return 'unknown'
            seconds=max(0,int(round(value)));hours,remainder=divmod(seconds,3600);minutes,seconds=divmod(remainder,60)
            return f'{hours:02d}:{minutes:02d}:{seconds:02d}'
        lines=[f"{s['local_time']}  {s['status']} | Plans passed {s['planning_passed']}/{s['total']} "
            f"({100*s['planning_passed']/max(1,s['total']):.1f}%) | Failed {s['planning_failed']} | Running {s['planning_running']} "
            f"| Pending {max(0,s['total']-s['planning_passed']-s['planning_failed']-s['planning_running'])} "
            f"| Elapsed {duration(s.get('run_elapsed_seconds'))} | ETA {duration(s.get('planning_eta_seconds'))}",
            'Planning workspace: '+str(s['output_root']),
            'Data capture: not started. IQ generation: not started.',
            f"Coordinator alive: {s['process_alive']} | Free disk {s['free_gib']:.1f} GiB | "+
            ('Planning finished.' if s['planning_passed']>=s['total'] else
             f'Estimated {rate:.1f} plans/hour' if rate is not None else 'ETA unknown: need at least 3 new completed plans')]
    if not s.get('planning_only') and s.get('observer_qualified_complete') is not None:
        lines.append('All-frame observer acceptance: '+('passed' if s['observer_qualified_complete'] else
            'not yet certified; '+str(s.get('processing_status') or 'pending')+' / '+str(s.get('processing_stage') or 'pending')))
    if s.get('phase_counts') and not s.get('planning_only'):
        lines.append('Batch phase: '+str(s.get('active_phase') or 'finished')+' | '+
            ' | '.join(f"{phase}: passed {counts['passed']}, failed {counts['failed']}, blocked {counts['blocked']}, pending {counts['pending']}"
                       for phase,counts in s['phase_counts'].items()))
    for w in s['workers']:
        if s.get('planning_only') and not w.get('current_episode'):continue
        progress=f" {w['frame_count']}/{w['planned_frames']} frames" if w['frame_count'] is not None else ''
        if w.get('episode_status')=='retrying':progress+=' | retrying previous failure'
        joint=w.get('joint_planning')
        if joint:
            candidate=joint.get('active_candidate_index')
            if candidate is not None:route=f'route {candidate}'
            elif joint['status']=='searching':route=f"geometry search for route {joint['next_candidate_offset']+1}"
            else:route=f"through route {joint['next_candidate_offset']} ({joint['status']})"
            progress+=f" | round {joint['round']} | {route} | tested {joint['candidates_tested']}/{joint['candidate_budget']} (offset {joint['candidate_offset']})"
        label=f"GPU{w['gpu']}" if w['gpu'] is not None else str(w.get('worker_id','CPU'))
        lines.append(f"{label}  {str(w['current_episode']):16} {str(w['stage']):12} {w['stage_seconds']:5}s{progress}")
    lines.extend('ALERT: '+a for a in s['alerts'])
    for name,f in s['failures'].items():lines.append(f"FAILED: {name}: {f.get('stage')}: {f.get('error')}")
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start',type=int,default=1);p.add_argument('--count',type=int,default=1000)
    p.add_argument('--interval',type=float,default=10.);p.add_argument('--report-seconds',type=float,default=60.)
    p.add_argument('--once',action='store_true');p.add_argument('--json',action='store_true');p.add_argument('--background',action='store_true')
    p.add_argument('--planning-root',type=Path,help='Read an existing isolated plan-only workspace; never initialize or run it')
    p.add_argument('--production-root',type=Path,help='Read an existing isolated production workspace')
    p.add_argument('--output-root',type=Path,help='Monitor the unified pipeline, automatically selecting its current stage')
    a=p.parse_args()
    if a.start<1 or a.count<1:p.error('Episode start and count must be positive')
    if a.interval<1 or a.report_seconds<1:p.error('Monitoring intervals must be positive')
    if a.output_root is not None:
        if a.planning_root is not None or a.production_root is not None:p.error('Choose only one output root')
        if (a.output_root/'production_workspace.json').exists():a.production_root=a.output_root
        else:a.planning_root=a.output_root
    if a.planning_root is not None and a.production_root is not None:p.error('Choose only one isolated root')
    try:
        configure_planning_root(a.planning_root,a.start,a.count)
        configure_production_root(a.production_root,a.start,a.count)
    except (ValueError,OSError) as exc:p.error(str(exc))
    prefix='production' if a.production_root is not None else 'build'
    job=directory(ROOT,'reports')/f'{prefix}_{a.start:06d}_{a.count}'
    if (a.planning_root is not None or a.production_root is not None) and any(item.is_symlink() for item in (job,*job.parents,directory(ROOT,'data'))):
        p.error('Planning monitor reports/data paths must not contain symbolic links')
    if not a.once or a.background:job.mkdir(parents=True,exist_ok=True)
    if a.background:
        command=[os.sys.executable,'-u',str(Path(__file__).resolve()),*[x for x in os.sys.argv[1:] if x!='--background']]
        with (job/'monitor.log').open('ab') as log:
            proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=SOURCE_ROOT)
        print(json.dumps(dict(pid=proc.pid,log=str(job/'monitor.log'))));return 0
    if a.once:
        s=snapshot(job,[]);print(json.dumps(s,ensure_ascii=False) if a.json else render(s),flush=True);return 0
    lock=(job/'.monitor.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A monitor is already running')
    save(job/'monitor_process.json',dict(pid=os.getpid(),started_unix=time.time(),interval_seconds=a.interval,report_seconds=a.report_seconds))
    history=[];previous=None;last_report=0
    while True:
        s=snapshot(job,history);now=time.time()
        save(job/'monitor_latest.json',s)
        (job/'progress.txt').write_text(render(s))
        key=(s['status'],s.get('progress_completed',s['completed']),s['failed'],s.get('retry_pending',0),s.get('retrying',0),tuple(s['alerts']),
             s.get('active_phase'),json.dumps(s.get('phase_counts'),sort_keys=True))
        if key!=previous:
            with (job/'monitor_events.jsonl').open('a') as f:f.write(json.dumps(s,ensure_ascii=False)+'\n')
        new_alert=previous is not None and (key[2:]!=previous[2:])
        if now-last_report>=a.report_seconds or new_alert or s['status'] in ('complete','phase_complete','incomplete','interrupted'):
            print(json.dumps(s,ensure_ascii=False),flush=True);last_report=now
        previous=key
        if s['status'] in ('complete','phase_complete','incomplete','interrupted') or not s['process_alive']:break
        time.sleep(a.interval)
if __name__=='__main__':raise SystemExit(main())
