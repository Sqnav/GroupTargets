"""Shared launch-time GPU selection for project shell entrypoints.

Select by free memory, optionally filter utilization; keep UUID locks for the child
lifetime so cooperating project launchers cannot claim the same GPU at once.
"""
import argparse
import csv
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parent.parent
VALUE_FLAGS = {'--gpus', '--gpu-count', '--gpu-max-util', '--gpu-min-free-gib', '--gpu-timeout', '--gpu-poll-seconds'}


def option(args, name, default=None):
    values=[]
    for i,item in enumerate(args):
        if item == name and i+1<len(args): values.append(args[i+1])
        elif item.startswith(name+'='): values.append(item.split('=',1)[1])
    return values[-1] if values else default


def remove(args, names):
    result=[];i=0
    while i<len(args):
        key=args[i].split('=',1)[0]
        if key in names:
            if '=' not in args[i]:
                if i+1==len(args):raise ValueError(key+' requires a value')
                i+=1
        else:result.append(args[i])
        i+=1
    return result


def query():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.free,memory.total',
                                 '--format=csv,noheader,nounits'],text=True,timeout=15)
    rows=[]
    for row in csv.reader(raw.splitlines()):
        if len(row)!=5:raise ValueError('Unexpected nvidia-smi GPU query response')
        index,uuid,util,free,total=(v.strip() for v in row)
        rows.append(dict(index=int(index),uuid=uuid,util=float(util),free_mib=float(free),total_mib=float(total)))
    return rows


def sampled_query():
    snapshots=[]
    for i in range(3):
        snapshots.append(query())
        if i<2:time.sleep(.3)
    last={r['uuid']:dict(r) for r in snapshots[-1]}
    for uuid,row in last.items():
        samples=[r for group in snapshots for r in group if r['uuid']==uuid]
        row['util']=max(r['util'] for r in samples)
        row['free_mib']=min(r['free_mib'] for r in samples)
    return list(last.values())


def utilization_limit(value):
    if value is None or str(value).strip().lower() in ('none', 'off', 'disabled'):
        return None
    limit=float(value)
    if not math.isfinite(limit) or not 0<=limit<=100:
        raise ValueError('--gpu-max-util must be none or a finite value in 0..100')
    return limit


def choose(rows, requested='auto', count='auto', max_util=None, min_free_gib=20., excluded=(), visible=None):
    if count!='auto' and (not count.isdigit() or int(count)<1):raise ValueError('--gpu-count must be auto or a positive integer')
    by_id={str(r['index']):r['uuid'] for r in rows};known={r['uuid'] for r in rows}
    pinned=None
    if requested!='auto':
        tokens=requested.split(',')
        pinned=[by_id.get(t.strip(),t.strip()) for t in tokens]
        if len(set(pinned))!=len(pinned) or not set(pinned)<=known:raise ValueError('Requested GPU indices/UUIDs are missing or duplicated')
        if count!='auto' and int(count)>len(pinned):raise ValueError('--gpu-count exceeds the explicitly selected GPUs')
    allowed=None
    if visible is not None:
        allowed={by_id.get(t.strip(),t.strip()) for t in visible.split(',') if t.strip()}
    candidates=[r for r in rows if r['uuid'] not in excluded and (pinned is None or r['uuid'] in pinned)
                and (allowed is None or r['uuid'] in allowed)
                and (max_util is None or r['util']<max_util) and r['free_mib']>min_free_gib*1024]
    candidates.sort(key=lambda r:(r['util'],-r['free_mib'],r['index']))
    needed=(len(pinned) if pinned is not None else None) if count=='auto' else int(count)
    if needed is not None and len(candidates)<needed:return []
    return candidates if needed is None else candidates[:needed]


def dataset_publication_only(command):
    """Resource hint only; the publisher still verifies actual episode proofs."""
    replacement = option(command, '--output-root')
    if '--overwrite' not in command or not replacement:
        return False
    root = Path(replacement)
    if (root / 'publication.json').is_file():
        return True
    try:
        state = json.loads((root / 'reports/production_000001_1000/status.json').read_text())
    except (OSError, ValueError):
        return False
    return (state.get('status') == 'complete' and state.get('core_complete') is True
            and state.get('completed') == 1000
            and all(state.get('phase_counts', {}).get(p, {}).get('passed') == 1000
                    for p in ('plan', 'capture', 'echo')))


def is_cpu(kind, command):
    if kind=='cpu':return True
    if any(x in command for x in ('--help','-h','--monitor','--status','--prepare','--validate','--report-only','--temporal-only')):return True
    if option(command,'--device')=='cpu':return True
    if kind=='dataset':
        if dataset_publication_only(command):
            return True  # Resume/verify publication; no generation or GPU work remains.
        building=any(option(command,k) is not None for k in ('--output-root','--planning-root','--production-root'))
        building=building or any(item.split('=',1)[0] in ('--rebuild-all','--correct-reference-centers','--rebuild-failed') for item in command)
        if not building:return True
        if option(command,'--compute-backend')=='cpu' and option(command,'--phase') in ('plan','echo'):return True
    return False


def frozen_dataset_gpus(kind, command):
    if kind!='dataset':return None
    value=next((option(command,k) for k in ('--output-root','--production-root','--planning-root') if option(command,k)),None)
    if value is None:return None
    root=Path(value).resolve()
    production=option(command,'--production-root') is not None or (root/'production_workspace.json').exists()
    prefix='production' if production else 'build'
    start=int(option(command,'--start','1'));count=int(option(command,'--count','1000'))
    path=root/'reports'/f'{prefix}_{start:06d}_{count}'/'status.json'
    if not path.is_file():return None
    state=json.loads(path.read_text())
    if state.get('status') in ('complete','phase_complete'):return None
    uuids={row['gpu_uuid'] for row in state.get('compute_affinity',{}).values() if row.get('gpu_uuid')}
    if uuids:uuids.update(row['uuid'] for row in state.get('gpus',[]) if row.get('uuid'))
    return ','.join(sorted(uuids)) if uuids else None


def run(kind, command):
    requested=option(command,'--gpus','auto')
    count=option(command,'--gpu-count','auto')
    maximum=utilization_limit(option(command,'--gpu-max-util',os.environ.get('CGT_GPU_MAX_UTIL','none')))
    minimum=float(option(command,'--gpu-min-free-gib',os.environ.get('CGT_GPU_MIN_FREE_GIB','20')))
    timeout=float(option(command,'--gpu-timeout','0'))
    poll=float(option(command,'--gpu-poll-seconds','5'))
    plan='--resource-plan' in command
    if not all(math.isfinite(v) for v in (minimum,timeout,poll)) or minimum<0 or timeout<0 or poll<.1:
        raise ValueError('Invalid GPU selection thresholds')
    utilization_text='利用率不限制' if maximum is None else f'利用率 < {maximum:g}%'
    clean=remove(command,VALUE_FLAGS)
    clean=[x for x in clean if x!='--resource-plan']
    if is_cpu(kind,command):
        print('[resources] CPU task; GPU allocation is unnecessary.',flush=True)
        if plan:print(json.dumps(dict(mode='cpu',command=clean)));return 0
        if (kind == 'dataset' and dataset_publication_only(command)
                and not any(flag in command for flag in ('--help', '-h', '--status', '--validate'))):
            from dataset_construction import runtime_schedule, runtime_update
            root = runtime_schedule.workspace(command)
            if root is not None:
                with runtime_schedule.launch_guard(root):
                    runtime_update.apply_pending(root)
                    return child_run(clean, dict(os.environ))
        return child_run(clean,dict(os.environ))
    if '--background' in command and not plan:
        log_root=PROJECT/'results/joint_processing/.runtime/launches';log_root.mkdir(parents=True,exist_ok=True)
        log=log_root/(str(time.time_ns())+'.log')
        with log.open('ab') as stream:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--kind',kind,'--',
                *[a for a in command if a!='--background']],stdin=subprocess.DEVNULL,stdout=stream,
                stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid,log=str(log))));return 0
    explicit_device=option(command,'--device')
    if requested=='auto' and explicit_device and explicit_device.startswith('cuda:'):
        requested=explicit_device.split(':',1)[1]
    dataset_schedule=None;dataset_root=None
    if kind=='dataset':
        from dataset_construction import runtime_schedule as dataset_schedule
        dataset_root=dataset_schedule.workspace(command)
    # Training and ordinary dataset resumes select all currently eligible GPUs.
    # Only explicit historical dataset repair contracts retain fixed affinity.
    pinned=frozen_dataset_gpus(kind,command) if dataset_root is None else None
    if pinned:
        if count!='auto' and int(count)!=len(pinned.split(',')):
            raise ValueError('GPU count is frozen for this resume; use a new output directory to change it')
        explicit_pinned=requested
        requested=pinned;count=str(len(pinned.split(',')))
        print('[resources] Resume keeps its frozen GPU identities and count.',flush=True)
    evaluating=kind=='training' and '--evaluate' in command
    if evaluating:
        if count not in ('auto','1'):raise ValueError('Standalone evaluation supports one GPU; use --gpu-count 1 or auto')
        count='1'
    started=time.monotonic();handles=[];last_message=0;launch_locks=ExitStack()
    lock_root=PROJECT/'results/joint_processing/.runtime/gpu_locks'
    try:
        if dataset_root is not None and not plan:
            launch_locks.enter_context(dataset_schedule.launch_guard(dataset_root))
        if requested=='auto' and count=='auto':
            print(f'[resources] 使用全部合格 GPU，不固定卡数；{utilization_text}，空闲显存 > {minimum:g} GiB；续跑重新选卡。',flush=True)
        while True:
            rows=sampled_query();excluded=set();candidates=[]
            if pinned and explicit_pinned!='auto':
                by_id={str(r['index']):r['uuid'] for r in rows}
                if {by_id.get(s.strip(),s.strip()) for s in explicit_pinned.split(',')}!=set(pinned.split(',')):
                    raise ValueError('GPU identities are frozen for this resume; use a new output directory to change them')
            while True:
                candidates=choose(rows,requested,count,maximum,minimum,excluded,os.environ.get('CUDA_VISIBLE_DEVICES'))
                if not candidates:break
                lock_root.mkdir(parents=True,exist_ok=True)
                handles=[];blocked=None
                for row in sorted(candidates,key=lambda r:r['uuid']):
                    handle=(lock_root/(row['uuid']+'.lock')).open('a+')
                    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:handle.close();blocked=row['uuid'];break
                    handles.append(handle)
                if blocked is None:break
                for handle in handles:handle.close()
                handles=[];excluded.add(blocked)
            if candidates and (plan or len(handles)==len(candidates)):break
            if plan:
                print(json.dumps(dict(mode='gpu',selected=[],available=rows,max_util=maximum,min_free_gib=minimum),ensure_ascii=False));return 0
            if timeout and time.monotonic()-started>=timeout:raise RuntimeError('No GPUs meet the requested utilization, memory and count requirements')
            if time.monotonic()-last_message>10 or last_message==0:
                amount='all eligible (at least 1)' if count=='auto' and requested=='auto' else count
                utilization_wait='utilization unrestricted' if maximum is None else f'utilization < {maximum:g}%'
                print(f'[resources] Waiting for GPUs: {utilization_wait}, free > {minimum:g} GiB, count={amount}.',flush=True)
                last_message=time.monotonic()
            time.sleep(poll)
        if pinned:
            order={uuid:i for i,uuid in enumerate(pinned.split(','))}
            candidates.sort(key=lambda r:order[r['uuid']])
        indices=','.join(str(r['index']) for r in candidates);uuids=','.join(r['uuid'] for r in candidates)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuids,CGT_SELECTED_GPUS=indices,CGT_SELECTED_GPU_UUIDS=uuids,CGT_GPU_LEASED='1')
        env['CGT_RESOURCE_SELECTION']=json.dumps(dict(selected=candidates,max_util=maximum,min_free_gib=minimum))
        clean=remove(clean,{'--device'}) if kind=='detection' or evaluating else clean
        if kind=='detection':clean+=['--gpus',','.join(str(i) for i in range(len(candidates)))]
        elif evaluating:clean+=['--device','cuda:0']
        elif kind=='training':clean+=['--gpus',uuids]
        else:clean+=['--gpus',indices]
        print('[resources] Selected physical GPU(s): '+indices+'; '+str(len(candidates))+' GPU(s).',flush=True)
        if plan:print(json.dumps(dict(mode='gpu',selected=candidates,command=clean),ensure_ascii=False));return 0
        if dataset_root is not None:
            dataset_schedule.prepare(dataset_root,command,candidates)
        return child_run(clean,env)
    finally:
        for handle in handles:handle.close()
        launch_locks.close()


def child_run(command, env):
    child=subprocess.Popen(command,env=env,start_new_session=True)
    old={}
    def forward(signum,frame):
        if child.poll() is None:
            try:os.killpg(child.pid,signum)
            except ProcessLookupError:pass
    try:
        for sig in (signal.SIGINT,signal.SIGTERM):old[sig]=signal.signal(sig,forward)
        result=child.wait()
        return 128-result if result<0 else result
    finally:
        for sig,handler in old.items():signal.signal(sig,handler)


def main():
    if '--' not in sys.argv:raise SystemExit('Expected --kind KIND -- command ...')
    i=sys.argv.index('--');p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['detection','training','dataset','cpu'],required=True)
    a=p.parse_args(sys.argv[1:i])
    if not sys.argv[i+1:]:p.error('Missing child command')
    try:return run(a.kind,sys.argv[i+1:])
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        print('[resources] '+str(error),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
