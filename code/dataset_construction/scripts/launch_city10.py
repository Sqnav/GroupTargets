#!/usr/bin/env python3
"""Launch the isolated City10 scene; optional project-owned Xvfb, no port takeover."""
import argparse,atexit,json,os,pwd,socket,subprocess,time
from pathlib import Path
from tqdm import tqdm
from uav_appearance import load_appearance
from runtime_paths import ROOT,log_dir,settings_path,user_dir

def start_ticks(pid):
    return int((Path("/proc")/str(pid)/"stat").read_text().rsplit(")",1)[1].split()[19])

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--graphics-adapter",type=int,default=int(os.environ.get("CGT_GRAPHICS_ADAPTER","1")),help="A100 host Vulkan ordinal 1 is physical GPU3; verified by UUID")
p.add_argument("--timeout",type=float,default=120)
p.add_argument("--xvfb",action="store_true",help="Use a private Xvfb/X11 display and private Unreal user directory")
p.add_argument("--no-progress",action="store_true",help="Disable the scene-startup progress display")
args=p.parse_args()
root=ROOT
appearance=load_appearance()
scene_script=appearance['scene_script'] if appearance.get('scene_script') else "/data7/ysq/OurVLN/Env/City_10/LinuxNoEditor/City_10.sh"
setting=settings_path(root)
settings=json.loads(setting.read_text())
port=settings["ApiServerPort"]
capture=settings["Vehicles"]["Drone_1"]["Cameras"]["0"]["CaptureSettings"][0]
render_width,render_height=int(capture["Width"]),int(capture["Height"])
with socket.socket() as s:
    try:s.bind(("0.0.0.0",port))
    except OSError:raise SystemExit(f"Port {port} is occupied; no process was changed")
deadline=time.monotonic()+args.timeout
stamp=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
logdir=log_dir(root)
logdir.mkdir(parents=True,exist_ok=True)
identity=pwd.getpwnam("ysq")
if os.geteuid()==0:
    os.chown(logdir,identity.pw_uid,identity.pw_gid)
    os.chown(setting,identity.pw_uid,identity.pw_gid)
logpath=logdir/f"owned_sim_{stamp}.log"
uepath=logdir/f"owned_sim_{stamp}.ue.log"
xproc=None
xrecord=None
display_handed_off=False

def stop_unhanded_display():
    # The Popen child is ours; never search or kill another X server.
    if xproc is None or display_handed_off or xproc.poll() is not None:return
    xproc.terminate()
    try:xproc.wait(timeout=1)
    except subprocess.TimeoutExpired:xproc.kill();xproc.wait(timeout=1)

atexit.register(stop_unhanded_display)
extra_env=[]
extra_args=[]
if not args.xvfb:
    userdir=user_dir(root)
    userdir.mkdir(parents=True,exist_ok=True)
    extra_args.append('-userdir='+str(userdir)+'/')
if args.xvfb:
    binary=Path("/usr/bin/Xvfb")
    if not binary.is_file():raise SystemExit("/usr/bin/Xvfb is unavailable")
    display=next((n for n in range(119,200)
        if not Path(f"/tmp/.X11-unix/X{n}").exists() and not Path(f"/tmp/.X{n}-lock").exists()),None)
    if display is None:raise SystemExit("No unused private X display available")
    xcommand=[str(binary),f":{display}","-screen","0",f"{render_width}x{render_height}x24","-nolisten","tcp","-ac"]
    xpath=logdir/f"owned_sim_{stamp}.xvfb.log"
    child_identity=dict(user=identity.pw_uid,group=identity.pw_gid) if os.geteuid()==0 else {}
    with xpath.open("w") as xlog:
        xproc=subprocess.Popen(xcommand,stdin=subprocess.DEVNULL,stdout=xlog,
            stderr=subprocess.STDOUT,start_new_session=True,cwd=root,**child_identity)
    if os.geteuid()==0:os.chown(xpath,identity.pw_uid,identity.pw_gid)
    xrecord=dict(pid=xproc.pid,process_group_id=xproc.pid,start_ticks=start_ticks(xproc.pid),
        command=xcommand,display=f":{display}",log=str(xpath),owner_uid=identity.pw_uid,created=time.time())
    ready_by=min(deadline,time.monotonic()+5)
    while not Path(f"/tmp/.X11-unix/X{display}").exists():
        if xproc.poll() is not None:raise SystemExit(f"Private Xvfb exited; see {xpath}")
        if time.monotonic()>=ready_by:raise SystemExit(f"Private Xvfb did not become ready; see {xpath}")
        time.sleep(.1)
    userdir=user_dir(root)
    userdir.mkdir(parents=True,exist_ok=True)
    if os.geteuid()==0:
        os.chown(userdir.parent,identity.pw_uid,identity.pw_gid)
        os.chown(userdir,identity.pw_uid,identity.pw_gid)
    extra_env=[f"DISPLAY=:{display}","SDL_VIDEODRIVER=x11"]
    extra_args=["-userdir="+str(userdir)+"/"]
command=["env","HOME="+identity.pw_dir,"CUDA_VISIBLE_DEVICES="+os.environ.get("CGT_GPU","3"),
         "MESA_VK_DEVICE_SELECT="+os.environ.get("CGT_GPU_PCI","0000:98:00.0"),"VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json",
         *extra_env,"bash",scene_script,
         "-RenderOffscreen","-NoSound","-NoVSync","-NoHMD","-norhithread",
         f"-GraphicsAdapter={args.graphics_adapter}",
         f"-ResX={render_width}",f"-ResY={render_height}","-ExecCmds=t.MaxFPS 30",
         "-settings="+str(setting),"-abslog="+str(uepath),*extra_args]
if os.geteuid()==0:command=["runuser","-u","ysq","--"]+command
with logpath.open("w") as log:
    proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                          start_new_session=True,cwd=root)
record=dict(pid=proc.pid,process_group_id=proc.pid,start_ticks=start_ticks(proc.pid),owner_uid=identity.pw_uid,
            port=port,command=command,created=time.time(),
            settings=str(setting),log=str(logpath),ue_log=str(uepath),gpu=int(os.environ.get("CGT_GPU","3")),graphics_adapter=args.graphics_adapter,
            gpu_uuid=os.environ.get("CGT_GPU_UUID","GPU-b598aa7d-d4f8-c01b-4aa7-91c3b59003bb"))
record['appearance_profile']=appearance.get('profile')
if xrecord:record["xvfb"]=xrecord
(logdir/"owned_sim.json").write_text(json.dumps(record,indent=2))
(logdir/f"owned_sim_{stamp}.json").write_text(json.dumps(record,indent=2))
with tqdm(desc="City10 startup (waiting for RPC)",unit="probe",dynamic_ncols=True,
          disable=args.no_progress) as progress:
    while time.monotonic()<deadline:
        if proc.poll() is not None:raise SystemExit(f"Scene exited with {proc.returncode}; see {logpath}")
        if xproc is not None and xproc.poll() is not None:raise SystemExit("Private Xvfb exited during scene startup")
        try:
            with socket.create_connection(("127.0.0.1",port),timeout=1):
                display_handed_off=True
                progress.set_postfix(status="ready",refresh=False)
                tqdm.write(json.dumps(record,indent=2))
                break
        except OSError:
            progress.update(1)
            time.sleep(1)
    else:raise SystemExit(f"Scene still starting PID={proc.pid}; see {logpath}; no scene process killed")
