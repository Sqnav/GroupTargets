"""Terminal presentation only; generation sources and frozen cursors stay intact.

Launch mode preserves the resource scheduler and forwards stop signals to it.
Watch mode only reads receipts, including when attached to an existing run.
"""
import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

from tqdm import tqdm

SOURCE = Path(__file__).resolve().parent
DEFAULT_ROOT = SOURCE.parents[1] / 'results/joint_processing/dataset_construction/replacement_fixed_speed5_30_60'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def option(arguments, name, default=None):
    result = default
    for i, argument in enumerate(arguments):
        if argument == name and i + 1 < len(arguments):
            result = arguments[i + 1]
        elif argument.startswith(name + '='):
            result = argument.split('=', 1)[1]
    return result


def worker_stage(value):
    # A worker publishes its episode before the first stage starts. That
    # legitimate transition can contain an explicit JSON null, not just a
    # missing key; keep all display keys comparable.
    return value if isinstance(value, str) and value else 'starting'


def failure_time(row):
    return max([row.get('updated_unix', 0)] + [phase.get('updated_unix', 0)
               for phase in row.get('phases', {}).values() if phase.get('status') == 'failed'])


def snapshot(root, *, start=1, count=1000, publish=True, planning_only=False, since=None):
    root = Path(root)
    production = (root / 'production_workspace.json').is_file()
    prefix = 'production' if production else 'build'
    job = root / 'reports' / f'{prefix}_{start:06d}_{count}'
    state = read(job / 'status.json')
    counts = state.get('phase_counts', {})
    active = Counter(worker_stage(w.get('stage')) for w in state.get('workers', {}).values()
                     if w.get('current_episode') and w.get('status') not in ('stopped', 'interrupted')
                     and w.get('stage') != 'idle')
    if state.get('status') != 'running':
        active.clear()
    phase = state.get('active_phase') or ('capture' if production else 'plan')
    stage = state.get('stage', '')
    status = state.get('status', 'not_started')
    phase_labels = dict(plan='1/4 规划＋RGB采集验收', capture='2/4 采集完整性验收', echo='3/4 混合 IQ')
    label = phase_labels.get(phase, '等待后续阶段')
    total = int(state.get('count', count))
    completed = int(counts.get(phase, {}).get('passed', 0))
    episode_total,episode_passed=total,completed
    unit, key = '段', prefix + ':' + phase
    done = False
    if phase == 'processing':
        window = 'rectangular'
        verifying = 'verify' in stage
        folder = 'radar_spectra'
        summary = read(root / 'results/BS_echo' / folder / 'summary.json')
        label = '历史雷达谱：' + ('完整性核验' if verifying else '生成')
        completed = int(summary.get('completed_frames', 0))
        total = int(summary.get('frames', state.get('completed_frames', 0))) or None
        unit, key = '帧', stage
    elif not production and status == 'phase_complete':
        label, key = '1/4 规划已通过，准备采集验收', 'plan_complete'
        completed = int(counts.get('plan', {}).get('passed', 0))
        done = planning_only
    elif production and status == 'complete':
        if publish:
            label, key, completed, total, unit = '4/4 发布前完整验收', 'publication_verify', 0, 1, '批'
        else:
            label, key, completed, total, unit, done = '全流程完成', 'complete', 1, 1, '批', True
    publication = read(root / 'publication.json')
    if publication:
        done = publication.get('status') == 'complete'
        label = '4/4 已发布，覆盖完成' if done else '4/4 发布与旧数据清理'
        key, completed, total, unit = 'publication', int(done), 1, '批'
        status = publication.get('status', status)
    resumed = state.get('resumed_unix', state.get('updated_unix', 0))
    current_run = since is None or resumed >= since
    error_since = max(since or 0, state.get('resumed_unix', 0))
    failures = [(name, row) for name, row in state.get('episodes', {}).items()
                if current_run and row.get('status') == 'failed' and failure_time(row) >= error_since]
    failures.sort(key=lambda pair: failure_time(pair[1]))
    error, error_log = state.get('error'), str(job / 'status.json')
    # A coordinator failure takes precedence over individual episode failures.
    # Resume retains old failed rows; those are history, not new exceptions.
    if not current_run:
        error = None
        active.clear()
        if not done:
            status = 'waiting'
    elif failures and not error:
        name, row = failures[-1]
        error = row.get('error', '未知阶段错误')
        failed_stage = 'capture' if 'capture failed' in error else 'plan' if 'plan failed' in error else row.get('stage', 'plan')
        path = Path(error.rsplit('; see ', 1)[1]) if '; see ' in error else job / name / (worker_stage(failed_stage) + '.log')
        error_log = str(path)
        try:
            if path.stat().st_mtime < error_since:
                raise OSError('Log belongs to a previous run')
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 8192))
                tail = stream.read().decode(errors='replace').strip().splitlines()
            if tail:
                error = tail[-1]
        except OSError:
            pass
    verification=read(root/'reports/verification_progress.json')
    verification_active=False
    if (not publication and verification.get('status')=='running'
            and verification.get('started_unix',0)>=(since or 0)
            and (verification.get('updated_unix',0)>=state.get('updated_unix',0)
                 or (state.get('status')=='running' and state.get('pid')==verification.get('pid')))):
        try:
            os.kill(int(verification['pid']),0)
            verification_active=True
        except (OSError,ValueError,KeyError):pass
    operation=None
    if verification_active:
        labels={'authenticate':'来源复核', 'resume_authenticate':'续跑快检', 'restore':'恢复凭证',
            'dispatch_plan':'续跑索引','dispatch_capture':'采集输入核验',
            'barrier_plan':'规划收尾验收','barrier_capture':'采集收尾汇总',
            'dispatch_echo':'IQ输入核验','barrier_echo':'IQ收尾验收'}
        operation=dict(label=labels.get(verification['stage'],verification['stage']),
                       completed=verification['completed'],total=verification['total'])
        # Keep the main bar on passed episodes. Scanning 916 manifests does not
        # mean 916 episodes passed, and is never a replacement percentage.
        status='running';done=False
        if production and state.get('status') == 'complete' and publish:
            label, key = '4/4 发布来源索引', 'publication_sources'
            completed, total, unit = verification['completed'], verification['total'], '段'
    publication_counts = None
    publication_progress = read(root/'reports/publication_progress.json')
    if (not publication and production and state.get('status') == 'complete' and publish
            and publication_progress.get('started_unix', 0) >= (since or 0)
            and publication_progress.get('updated_unix', 0) >= state.get('updated_unix', 0)):
        progress = publication_progress
        label = {'verify': '4/4 发布前验收', 'finalize': '4/4 汇总发布清单',
                 'flush': '4/4 数据落盘', 'prepared': '4/4 准备覆盖'}.get(progress.get('stage'), '4/4 发布前验收')
        key, unit = 'publication_verify', '段'
        completed, total = progress.get('completed', 0), progress.get('total', count)
        status = 'incomplete' if progress.get('status') == 'failed' else 'running'
        active = Counter({'publication': progress.get('workers', 1) if progress.get('stage') == 'verify' else 1})
        operation = None
        publication_counts = {key: progress.get(key, 0) for key in ('reused', 'full_checks')}
        if progress.get('error'):
            error, error_log = progress['error'], str(root/'reports/publication_progress.json')
        verification = progress
        verification_active = True
    return dict(key=key, label=label, n=completed, total=total, unit=unit, status=status, done=done,
                episode_total=episode_total,episode_passed=episode_passed,
                publication_counts=publication_counts,
                unfinished=max(0,episode_total-episode_passed),operation=operation,
                failed=int(state.get('failed', 0)), retry=int(state.get('retry_pending', 0)),
                active=dict(active), error=error, error_log=error_log, job=str(job),
                heartbeat_age_s=max(0., time.time() - (verification['updated_unix'] if verification_active
                    else state.get('updated_unix', time.time()))))


class Display:
    def __init__(self):
        self.bar = None
        self.key = None
        self.last_notice = None

    def update(self, value):
        key = (value['key'], value['total'], value['unit'])
        if self.key != key or (self.bar is not None and value['n'] < self.bar.n):
            self.close()
            self.bar = tqdm(total=value['total'], initial=value['n'], desc=value['label'],
                            unit=value['unit'], dynamic_ncols=True, mininterval=.5,
                            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
                                       '[{elapsed}<{remaining}, {rate_fmt}{postfix}]')
            self.key = key
        self.bar.set_description_str(value['label'], refresh=False)
        workers = Counter()
        for stage, number in value['active'].items():
            workers[worker_stage(stage)] += number
        parts = [f"已通过={value['episode_passed']}", f"未完成={value['unfinished']}",
                 f"运行中={sum(workers.values())}"]
        if value.get('publication_counts') is not None:
            counts = value['publication_counts']
            parts = [f"凭证复用={counts['reused']}", f"完整检查={counts['full_checks']}"]
        if value['operation']:
            operation=value['operation']
            parts.append(f"{operation['label']}={operation['completed']}/{operation['total']}")
        if value['failed']:parts.append(f"失败待处理={value['failed']}")
        if workers:
            names = dict(starting='准备', plan='规划', capture='采图', validate='核验',
                         wait_validation='等待核验', prepare_echo='准备IQ配置', echo='IQ', verify_echo='IQ核验',
                         publication='发布处理')
            parts.append('/'.join(f'{names.get(k,k)}{n}' for k, n in sorted(workers.items())))
        if value['status'] in ('interrupted', 'incomplete'):
            parts.append('已停止')
        elif value['status'] == 'waiting':
            parts.append('等待资源调度与任务恢复')
        elif value['heartbeat_age_s'] > 120 and value['status'] == 'running':
            parts.append('状态心跳已过期')
        self.bar.set_postfix_str(' | '.join(parts), refresh=False)
        if value['n'] > self.bar.n:
            self.bar.update(value['n'] - self.bar.n)
        self.bar.refresh()
        # The same systematic failure should be visible without flooding the
        # terminal on every episode; all original events stay in console.log.
        error = value.get('error')
        if error and error != self.last_notice:
            self.message('[异常] ' + error + '\n详细日志：' + value['error_log'])
            self.last_notice = error

    def message(self, text):
        tqdm.write(text, file=sys.stderr)

    def close(self):
        if self.bar is not None:
            self.bar.close()
            self.bar = None


def watch(arguments):
    parser = argparse.ArgumentParser(description='Read-only combined progress; Ctrl+C only closes this monitor')
    paths = parser.add_mutually_exclusive_group()
    for name in ('output-root', 'planning-root', 'production-root'):
        paths.add_argument('--' + name, type=Path)
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--interval', type=float, default=1.)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(arguments)
    if args.interval < .2 or args.count < 1 or args.start < 1:
        parser.error('Positive start/count and interval >= 0.2s required')
    root = args.output_root or args.planning_root or args.production_root or DEFAULT_ROOT
    display = Display()
    try:
        while True:
            value = snapshot(root, start=args.start, count=args.count,
                             publish=root.absolute() == DEFAULT_ROOT, planning_only=args.planning_root is not None)
            if args.json:
                print(json.dumps(value, ensure_ascii=False), flush=True)
            else:
                display.update(value)
            if args.once or value['done'] or value['status'] in ('interrupted', 'incomplete'):
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        display.message('已退出进度监控；生成任务未收到停止信号。')
        return 0
    finally:
        display.close()


def launch(command):
    root = next((option(command, flag) for flag in ('--output-root', '--production-root', '--planning-root')
                 if option(command, flag)), None)
    bypass = ('--help', '-h', '--status', '--validate', '--resource-plan', '--background')
    if root is None or any(flag in command for flag in bypass):
        os.execv(command[0], command)
    root = Path(root).absolute()
    start, count = int(option(command, '--start', 1)), int(option(command, '--count', 1000))
    # Outside the staging root: a new builder must still see an empty workspace.
    root.parent.mkdir(parents=True, exist_ok=True)
    logfile = root.parent / (root.name + '.console.log')
    display = Display()
    display.message('统一进度按验收通过数量统计；完整终端日志：' + str(logfile))
    log = logfile.open('a', buffering=1)
    launched_unix = time.time()
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors='replace', bufsize=1, start_new_session=True)
    except BaseException:
        log.close()
        raise
    messages = queue.SimpleQueue()
    recent = deque(maxlen=12)
    def drain():
        try:
            for line in child.stdout:
                log.write(line)
                messages.put(line)
        finally:
            log.close()
            messages.put(None)
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    handlers = {}
    display_enabled = True
    def refresh():
        nonlocal display_enabled
        if not display_enabled:
            return
        try:
            value = snapshot(root, start=start, count=count, publish='--overwrite' in command,
                             planning_only=option(command, '--planning-root') is not None,
                             since=launched_unix)
            display.update(value)
        except Exception as exc:
            # Presentation errors must not interrupt healthy generation. The
            # independent reader continues draining every event to the logfile.
            display_enabled = False
            try:
                display.close()
            except Exception:
                pass
            print(f'[进度显示] 已停用进度条：{type(exc).__name__}: {exc}。'
                  f'生成任务继续运行，完整日志：{logfile}', file=sys.stderr, flush=True)
    def stop(signum, frame):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, stop)
        stream_done, refreshed = False, 0.
        while not stream_done or child.poll() is None:
            try:
                line = messages.get(timeout=.2)
            except queue.Empty:
                line = ''
            if line is None:
                stream_done = True
            elif line.strip():
                text = line.rstrip()
                recent.append(text)
                # Coordinator JSON and subprocess tqdm belong in the logfile;
                # resource/error messages remain directly visible.
                if text.startswith(('[resources]', '[workflow]', '[publication]')):
                    display.message(text)
            if time.monotonic() - refreshed >= 1:
                refresh()
                refreshed = time.monotonic()
        result = child.wait()
        reader.join()
        refresh()
        if result:
            display.message(f'任务退出，返回码 {result}。最近输出：\n' + '\n'.join(recent))
        return 128 - result if result < 0 else result
    except BaseException:
        # A display failure must not orphan a generator holding GPU leases.
        stop(signal.SIGTERM, None)
        child.wait()
        raise
    finally:
        display.close()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def main():
    if sys.argv[1:2] == ['--watch']:
        return watch(sys.argv[2:])
    if sys.argv[1:2] == ['--'] and len(sys.argv) > 2:
        return launch(sys.argv[2:])
    raise SystemExit('Use --watch [options] or -- command ...')


if __name__ == '__main__':
    raise SystemExit(main())
