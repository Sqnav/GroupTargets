"""Identity-checked reusable City10 lifecycle for one worker's settings/port."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from runtime_paths import ROOT,SOURCE_ROOT,log_dir,settings_path


class SceneOwnershipError(RuntimeError):
    pass


def _read(path):
    return json.loads(path.read_text()) if path.exists() else None


def _write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def process_info(pid):
    proc = Path('/proc') / str(pid)
    try:
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        command = [os.fsdecode(x) for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
        return dict(pid=int(pid), state=fields[0], group=int(fields[2]),
                    start_ticks=int(fields[19]), uid=proc.stat().st_uid, command=command)
    except (FileNotFoundError, ProcessLookupError):
        return None


def listening_inodes(port):
    result = set()
    for name in ('tcp', 'tcp6'):
        for line in (Path('/proc/net') / name).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
                result.add(fields[9])
    return result


def owns_listener(processes, inodes):
    expected = {'socket:[' + inode + ']' for inode in inodes}
    found = set()
    for info in processes:
        try:
            for fd in (Path('/proc') / str(info['pid']) / 'fd').iterdir():
                try:
                    link = os.readlink(fd)
                    if link in expected:
                        found.add(link)
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except (FileNotFoundError, ProcessLookupError):
            pass
    return bool(expected) and found == expected


def launch_process(command):
    """Finish/reap the launcher before inspecting its final ownership record."""
    process = subprocess.Popen(command)
    try:
        return process.wait(timeout=150)
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        raise


def probe_settings(port, expected):
    import airsim
    client = airsim.MultirotorClient(ip='127.0.0.1', port=port, timeout_value=3)
    try:
        if not client.ping():
            return False
        actual = json.loads(client.getSettingsString())
        if actual != expected:
            raise SceneOwnershipError('Live AirSim settings differ from this worker settings file')
        return True
    finally:
        client.client.close()


def identity(record):
    return {key: record.get(key) for key in ('pid', 'process_group_id', 'created', 'settings', 'port')}


class OwnedScene:
    def __init__(self, root, port):
        self.root = Path(root).resolve()
        self.port = int(port)
        self.setting = settings_path(self.root).resolve()
        self.expected = _read(self.setting)
        if self.expected['ApiServerPort'] != self.port:
            raise SceneOwnershipError('Requested port differs from this worker settings')
        self.record_path = log_dir(self.root) / 'owned_sim.json'
        self.lease_path = log_dir(self.root) / 'reusable_scene.json'
        self.record = None
        self.lock = None

    def acquire(self):
        if self.lock is not None:
            return
        self.lease_path.parent.mkdir(parents=True, exist_ok=True)
        handle = (self.lease_path.parent / 'reusable_scene.lock').open('a+')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise SceneOwnershipError('Another capture owns this worker scene lease')
        self.lock = handle

    def release(self):
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def validate_record(self, record):
        if (Path(record['settings']).resolve() != self.setting or record['port'] != self.port or
                int(record['pid']) <= 1 or record['process_group_id'] != record['pid']):
            raise SceneOwnershipError('Scene owner settings, port or process group differ from this worker')
        token = '-settings=' + str(self.setting)
        if token not in record.get('command', []) or not any('City_10' in s for s in record['command']):
            raise SceneOwnershipError('Scene owner command is not this worker City10 launch')
        if not Path(record['ue_log']).resolve().is_relative_to(log_dir(self.root).resolve()):
            raise SceneOwnershipError('Scene log does not belong to this worker')

    def processes(self, record):
        """Verify the launcher PID and recover only its matching engine children."""
        self.validate_record(record)
        boot = next(float(x.split()[1]) for x in Path('/proc/stat').read_text().splitlines()
                    if x.startswith('btime '))
        hz = os.sysconf('SC_CLK_TCK')
        token = '-settings=' + str(self.setting)
        owner = process_info(record['pid'])
        if owner is not None and owner['state'] != 'Z':
            if (owner['group'] != record['pid'] or owner['uid'] != os.getuid() or
                    abs(boot + owner['start_ticks'] / hz - record['created']) > 3 or
                    token not in owner['command'] or not any('City_10' in s for s in owner['command'])):
                raise SceneOwnershipError('Scene launcher PID identity changed; refusing reuse or cleanup')
        matched = []
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            try:
                info = process_info(int(path.name))
            except (PermissionError, OSError):
                continue
            if (info is not None and info['state'] != 'Z' and info['uid'] == os.getuid() and
                    info['group'] == record['pid'] and token in info['command'] and
                    any('City_10' in s for s in info['command']) and
                    boot + info['start_ticks'] / hz >= record['created'] - 3):
                matched.append(info)
        return matched

    def claim(self, record):
        self.record = record
        _write(self.lease_path, dict(identity=identity(record), claimed_unix=time.time(),
                                     status='managed', capture_state='dirty'))

    def mark_clean(self):
        """Called only after every selected collector reports successful cleanup."""
        current = _read(self.record_path)
        if self.record is None or current is None or identity(current) != identity(self.record):
            raise SceneOwnershipError('Scene identity changed before marking capture clean')
        _write(self.lease_path, dict(identity=identity(current), status='managed',
                                     capture_state='clean', cleaned_unix=time.time()))

    def stop(self):
        if self.record is None:
            return
        current = _read(self.record_path)
        if current is None or identity(current) != identity(self.record):
            raise SceneOwnershipError('Scene record changed after acquisition; cleanup refused')
        processes = self.processes(current)
        for info in processes:
            now = process_info(info['pid'])
            if now is None or now['start_ticks'] != info['start_ticks'] or now['command'] != info['command']:
                continue
            try:
                os.kill(info['pid'], signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 2
        while processes and time.monotonic() < deadline:
            processes = [p for p in processes if (now := process_info(p['pid'])) is not None
                         and now['state'] != 'Z' and now['start_ticks'] == p['start_ticks']]
            if processes:
                time.sleep(.05)
        for info in processes:
            now = process_info(info['pid'])
            if now is not None and now['start_ticks'] == info['start_ticks'] and now['command'] == info['command']:
                try:
                    os.kill(info['pid'], signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if current.get('xvfb'):
            from stop_owned_sim import stop_private_display
            stop_private_display(current,self.root)
        current.update(status='stopped', stopped_unix_s=time.time())
        _write(self.record_path, current)
        _write(self.lease_path, dict(identity=identity(current), status='stopped'))
        print(json.dumps(dict(event='owned_scene_stopped', port=self.port, pid=current['pid'])), flush=True)

    def ensure(self, no_progress=False):
        self.acquire()
        record = _read(self.record_path)
        processes = self.processes(record) if record is not None else []
        listeners = listening_inodes(self.port)
        if listeners and not owns_listener(processes, listeners):
            raise SceneOwnershipError('RPC port is occupied by an unowned process; refusing takeover')
        if processes:
            lease = _read(self.lease_path)
            clean = bool(lease and lease.get('identity') == identity(record) and
                         lease.get('status') == 'managed' and lease.get('capture_state') == 'clean')
            try:
                healthy = clean and bool(listeners) and probe_settings(self.port, self.expected)
            except SceneOwnershipError:
                raise
            except Exception:
                healthy = False
            self.claim(record)
            if healthy:
                print(json.dumps(dict(event='owned_scene_reused', port=self.port, pid=record['pid'])), flush=True)
                return record
            self.stop()
        elif record is not None:
            # The previously owned process has already exited. Clean only its
            # verified private display and retain its failure logs.
            self.claim(record)
            self.stop()
        command = [sys.executable,'-B',str(SOURCE_ROOT / 'scripts/launch_city10.py')]
        if no_progress:
            command.append('--no-progress')
        previous = identity(record) if record is not None else None
        try:
            returncode = launch_process(command)
        finally:
            # Even an interrupted launcher can already have spawned a renderer
            # in its own session. Capture its final record before propagating.
            new = _read(self.record_path)
            if new is not None and identity(new) != previous:
                self.validate_record(new)
                self.claim(new)
        if returncode:
            raise RuntimeError(f'City10 launch failed ({returncode})')
        if self.record is None or not self.processes(self.record):
            raise RuntimeError('City10 launcher did not publish a live owned scene')
        if not owns_listener(self.processes(self.record), listening_inodes(self.port)):
            raise SceneOwnershipError('New RPC listener is not owned by this City10 launch')
        if not probe_settings(self.port, self.expected):
            raise RuntimeError('New City10 RPC is not healthy')
        return self.record


def stop_managed(root, port):
    scene = OwnedScene(root, port)
    scene.acquire()
    try:
        lease = _read(scene.lease_path)
        if not lease or lease.get('status') != 'managed':
            return
        record = _read(scene.record_path)
        if not record or lease['identity'] != identity(record):
            raise SceneOwnershipError('Managed scene lease no longer matches; cleanup refused')
        scene.record = record
        scene.stop()
    finally:
        scene.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--stop-managed', action='store_true', required=True)
    args = parser.parse_args()
    stop_managed(args.root, args.port)


if __name__ == '__main__':
    main()
