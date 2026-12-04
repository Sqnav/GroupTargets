#!/usr/bin/env python3
"""Stop this project's scene and identity-checked private Xvfb."""
import argparse,json,os,pwd,signal,time
from pathlib import Path
from runtime_paths import ROOT,log_dir

root=ROOT

def process_info(pid):
    proc=Path("/proc")/str(pid)
    try:
        stat=(proc/"stat").read_text().rsplit(")",1)[1].split()
        command=(proc/"cmdline").read_bytes().split(bytes([0]))
        while command and not command[-1]:command.pop()
        return dict(start_ticks=int(stat[19]),process_group_id=int(stat[2]),
                    command=[arg.decode(errors="replace") for arg in command],owner_uid=proc.stat().st_uid)
    except (OSError,ValueError,IndexError):return None

def display_matches(expected,actual):
    if not actual:return False
    command=expected.get("command",[])
    return bool(command and command[0]=="/usr/bin/Xvfb" and
        command[1:2]==[expected.get("display")] and
        expected.get("owner_uid")==pwd.getpwnam("ysq").pw_uid and
        all(actual.get(key)==expected.get(key) for key in
            ("start_ticks","process_group_id","command","owner_uid")) and
        expected.get("process_group_id")==expected.get("pid"))

def stop_private_display(record,runtime_root=None):
    display=record.get("xvfb")
    if not isinstance(display,dict):return []
    try:
        pid=int(display["pid"])
        log=Path(display["log"]).resolve()
        if pid<=1 or not log.is_relative_to((log_dir(root if runtime_root is None else runtime_root)).resolve()):return []
    except (ValueError,KeyError,TypeError):return []
    info=process_info(pid)
    if info is None:return []
    if not display_matches(display,info):
        print("Refused private Xvfb cleanup: PID identity differs",flush=True)
        return []
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:return []
    deadline=time.monotonic()+1
    while time.monotonic()<deadline and display_matches(display,process_info(pid)):
        time.sleep(.05)
    if display_matches(display,process_info(pid)):
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:pass
    return [pid]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--display-only",action="store_true",
                        help="Only clean the recorded private Xvfb, with PID/starttime/argv checks")
    args=parser.parse_args()
    path=log_dir(root)/"owned_sim.json"
    if not path.exists():return 0
    record=json.loads(path.read_text())
    setting=Path(record["settings"]).resolve()
    if not setting.is_relative_to(root/"configs"):raise SystemExit("Invalid settings ownership")
    matched=[]
    if not args.display_only:
        token=("-settings="+str(setting)).encode()
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():continue
            try:
                command=(proc/"cmdline").read_bytes().split(bytes([0]))
                if token in command and any(b"City_10" in arg for arg in command):
                    pid=int(proc.name);os.kill(pid,signal.SIGTERM);matched.append(pid)
            except (ProcessLookupError,FileNotFoundError,PermissionError):pass
        time.sleep(2)
        for pid in matched:
            proc=Path("/proc")/str(pid)/"cmdline"
            try:
                if token in proc.read_bytes().split(bytes([0])):os.kill(pid,signal.SIGKILL)
            except (ProcessLookupError,FileNotFoundError):pass
        record["status"]="stopped";record["stopped_unix_s"]=time.time()
        print("Stopped task-owned City10 PIDs",matched,flush=True)
    displays=stop_private_display(record)
    if record.get("xvfb"):
        record["xvfb"]["status"]="stopped" if not process_info(record["xvfb"]["pid"]) else "identity_check_or_exit_pending"
        record["xvfb"]["stop_checked_unix_s"]=time.time()
    path.write_text(json.dumps(record,indent=2))
    print("Stopped task-owned private Xvfb PIDs",displays,flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
