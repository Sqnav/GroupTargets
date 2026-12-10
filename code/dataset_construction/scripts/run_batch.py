#!/usr/bin/env python3
"""Execute pre-generated trajectories; never generate or replace plans."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tqdm import tqdm
from plan_validation import validate_plan, validated_plan_receipt, sealed_plan_receipt
from runtime_paths import ROOT as RUNTIME_ROOT,SOURCE_ROOT,log_dir,settings_path,require_batch_path
from runtime_layout import directory
from plan_preview_paths import PREVIEW_NAME, is_preview_only_output, png_digest
from capture_output_paths import archive_capture_output
from owned_scene import SceneOwnershipError


def read_metadata(out):
    try:
        metadata = json.loads((out / "metadata.json").read_text())
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json must contain an object")
        return metadata, None
    except (OSError, ValueError) as exc:
        return {}, str(exc)


def has_symlink_ancestor(path):
    return any(item.is_symlink() for item in (path, *path.parents))


def is_empty_failed_output(out, metadata):
    """Only recognize failed episodes with no images or actual frame records."""
    if (out.is_symlink() or not out.is_dir() or metadata.get("status") != "failed" or
            type(metadata.get("frame_count")) is not int or metadata["frame_count"] != 0):
        return False
    for key in ("transition_count", "track_frame_count", "actual_tracking_transition_count", "navigation_action_count"):
        if key in metadata and (type(metadata[key]) is not int or metadata[key] != 0):
            return False
    try:
        for child in out.iterdir():
            if child.is_symlink():
                return False
            if child.name == "metadata.json" and child.is_file():
                continue
            if child.name == "frames.jsonl" and child.is_file():
                if child.read_text().strip():
                    return False
                continue
            if child.name == PREVIEW_NAME and child.is_file():
                png_digest(child)
                continue
            if child.name in ("rgb", "depth", "depth_preview") and child.is_dir():
                if any(child.iterdir()):
                    return False
                continue
            return False
        return (out / "metadata.json").is_file()
    except (OSError, UnicodeError, ValueError):
        return False


def active_project_executions(root):
    """Do not move outputs while another project collector or runner is alive."""
    active = []
    scripts = SOURCE_ROOT / "scripts"
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            tokens = (proc / "cmdline").read_bytes().split(b"\0")
            for token in tokens[1:]:
                path = Path(os.fsdecode(token))
                if path.name not in ("collect_group.py", "run_batch.py"):
                    continue
                path = path if path.is_absolute() else (proc / "cwd").resolve() / path
                if path.resolve().parent == scripts:
                    active.append(int(proc.name))
                    break
        except (OSError, ValueError):
            continue
    return active


def archive_empty_failures(root, selected, data_dir):
    """Preserve verified zero-frame failures before a new run; never delete data."""
    candidates = [item for item in selected if item["status"] == "ready_after_archive"]
    if not candidates:
        return []
    parent = directory(root, "reports/failed_runs")
    if has_symlink_ancestor(data_dir) or has_symlink_ancestor(parent):
        raise ValueError("Refusing to archive through a symbolic-link data or archive path")
    active = active_project_executions(root)
    if active:
        raise RuntimeError(f"Project execution is still active (PID {active}); wait before retrying")
    # Recheck every candidate before moving any, after the full plan preflight.
    for item in candidates:
        out = data_dir / item["episode"]
        metadata, error = read_metadata(out)
        if error or not is_empty_failed_output(out, metadata):
            raise FileExistsError(f"Output changed or contains data; refusing to archive {out}")
    archives = []
    for item in candidates:
        out = data_dir / item["episode"]
        raw = (out / "metadata.json").read_bytes()
        metadata = json.loads(raw)
        if not is_empty_failed_output(out, metadata):
            raise FileExistsError(f"Output changed; refusing to archive {out}")
        if has_symlink_ancestor(parent):
            raise ValueError(f"Refusing a symlink archive directory: {parent}")
        parent.mkdir(parents=True, exist_ok=True)
        created = metadata.get("created_unix_ns")
        label = str(created) if type(created) is int and created > 0 else "unknown"
        archived = archive_capture_output(out, parent, prefix=f"{out.name}_{label}_")
        if archived['archive'] is None:
            raise FileExistsError(f"Output changed during archival: {out}")
        destination = Path(archived['archive'])
        record = dict(action="archive_verified_zero_frame_failed_episode", source=str(out),
                      archive=str(destination), frame_count=0, previous_failure=metadata.get("failure"),
                      original_metadata_sha256=hashlib.sha256(raw).hexdigest(),
                      original_metadata_preserved=True,
                      preview_restored=archived['preview_restored'],
                      preview_sha256=archived['preview_sha256'])
        (destination / "archive_record.json").write_text(json.dumps(record, indent=2) + "\n")
        archives.append(record)
        item.update(status="ready", archived_previous_failure=str(destination))
        print(f"Archived previous zero-frame failure: {out.name} -> {destination}", flush=True)
    return archives


def frame_summary(plan_path, out):
    """Count actual saved observations; no fixed episode length is assumed."""
    try:
        plan = json.loads(plan_path.read_text())
        planned = plan["frames"]
        plan_meta = plan.get("metadata", {})
    except (OSError, ValueError, KeyError, TypeError):
        planned = []
        plan_meta = {}
    actual = []
    frame_file = out / "frames.jsonl"
    try:
        with frame_file.open() as handle:
            for line in handle:
                if line.strip():
                    actual.append(json.loads(line))
    except (OSError, ValueError):
        pass
    phase = lambda row: row.get("phase", row.get("stage", row.get("planned_phase")))
    return dict(
        planned_frame_count=len(planned),
        planned_navigation_path_length_m=plan_meta.get("navigation_path_length_m"),
        planned_tracking_path_length_m=plan_meta.get("tracking_path_length_m"),
        following_camera_distance_m=plan_meta.get("following_camera_distance_m"),
        actual_frame_count=len(actual),
        navigation_frame_count=sum(phase(row) in ("navigation", "approach", "navigate") for row in actual),
        track_frame_count=sum(phase(row) in ("track", "tracking") for row in actual),
        motion_unit="metres_per_frame",
        target_step_m=plan_meta.get('target_step_m'),
        navigation_step_m=plan_meta.get('navigation_step_m'),
        tracking_step_m=plan_meta.get('tracking_step_m'),
    )


def preflight(a, plan_dir, data_dir, settings=None):
    """Check the entire selection before launching a scene or writing outputs."""
    selected = []
    a._validated_plans = {}
    for number in range(a.start, a.start + a.count):
        name = f"episode_{number:06d}"
        plan_path = plan_dir / (name + ".json")
        if not plan_path.is_file():
            raise FileNotFoundError(f"Missing trajectory {plan_path}; finish planning with build_dataset.sh first")
        try:
            plan, receipt = validated_plan_receipt(plan_path)
            a._validated_plans[name] = receipt
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"Invalid trajectory {plan_path}: {exc}") from exc
        if settings is not None:
            camera = settings["Vehicles"]["Drone_1"]["Cameras"]["0"]
            for capture in camera["CaptureSettings"]:
                if (capture["Width"] != plan["metadata"].get("image_width") or
                        capture["Height"] != plan["metadata"].get("image_height") or
                        abs(capture["FOV_Degrees"] - plan["metadata"].get("hfov_deg", 90.)) > 1e-6):
                    raise ValueError(f"Trajectory camera settings differ from airsim_settings.json: {plan_path}")
        out = data_dir / name
        status = "ready"
        if (out.exists() or out.is_symlink()) and not is_preview_only_output(out):
            metadata, error = read_metadata(out)
            complete = metadata.get("status") == "complete" and (out / "frames.jsonl").is_file()
            if complete:
                status = "skipped_complete"
            elif not error and is_empty_failed_output(out, metadata):
                status = "ready_after_archive"
            else:
                raise FileExistsError(f"Refusing incomplete existing output {out}: "
                                      f"previous failure: {error or metadata.get('failure') or 'inspect it before retrying'}; "
                                      "previous output contains data or cannot be verified empty")
        selected.append(dict(episode=name, planned_frames=len(plan["frames"]),
                             status=status))
    return selected


def stream_collection(command, log_path, pass_fds=()):
    """Tee child output, including carriage-return progress bars, to the terminal."""
    with log_path.open("xb") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              bufsize=0, start_new_session=True, pass_fds=pass_fds) as process:
            try:
                while True:
                    chunk = process.stdout.read(4096)
                    if not chunk:
                        break
                    log.write(chunk)
                    log.flush()
                    terminal = getattr(sys.stderr, "buffer", None)
                    if terminal is not None:
                        terminal.write(chunk)
                        terminal.flush()
                    else:
                        sys.stderr.write(chunk.decode("utf-8", errors="replace"))
                        sys.stderr.flush()
                return process.wait()
            except BaseException:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                raise


def collect_batch(a, root, plan_dir, data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    (log_dir(root)).mkdir(parents=True, exist_ok=True)
    directory(root, "reports").mkdir(parents=True, exist_ok=True)
    # Timestamp is an output-log identifier only; it never controls motion.
    run_id = str(time.time_ns())
    results = []
    exit_code = 0

    def record(item):
        results.append(item)
        payload = json.dumps(results, indent=2)
        for filename in ("batch_status.json", f"batch_status_{run_id}.json"):
            destination = directory(root, "reports") / filename
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(payload)
            temporary.replace(destination)
        tqdm.write(json.dumps(item))

    with tqdm(total=a.count, desc="Execute trajectories", unit="episode", dynamic_ncols=True,
              disable=a.no_progress) as progress:
        for number in range(a.start, a.start + a.count):
            name = f"episode_{number:06d}"
            plan_path = plan_dir / (name + ".json")
            out = data_dir / name
            progress.set_postfix(episode=name, refresh=False)
            if (out.exists() or out.is_symlink()) and not is_preview_only_output(out):
                metadata, metadata_error = read_metadata(out)
                complete = metadata.get("status") == "complete" and (out / "frames.jsonl").is_file()
                if complete:
                    record(dict(episode=name, status="skipped_complete",
                                **frame_summary(plan_path, out)))
                    progress.update(1)
                    continue
                record(dict(episode=name, status="failed_existing", returncode=1,
                            collection_status=metadata.get("status"),
                            error=metadata_error or "Existing episode is incomplete; inspect it before retrying",
                            **frame_summary(plan_path, out)))
                exit_code = 1
                break

            command = [sys.executable, "-B", "-u", str(SOURCE_ROOT / "scripts/collect_group.py"),
                       "--plan", str(plan_path), "--output", str(out),
                       "--port", str(a.port), "--render-ticks", str(a.render_ticks),
                       "--render-max-fps",str(a.render_max_fps),
                       "--progress-position", "1"]
            if a.no_progress:
                command.append("--no-progress")
            command.extend(("--image-rpc-mode", getattr(a, "image_rpc_mode", "serial")))
            log_path = log_dir(root) / f"{name}_{run_id}.log"
            tqdm.write(f"Starting {name}; log={log_path}")
            native_checkpoint = scene_log_checkpoint(root, a.port) if getattr(a, "reuse_scene", False) else None
            receipt=getattr(a,'_validated_plans',{}).get(name)
            if receipt is None:raise RuntimeError('Capture requires this runner preflight receipt')
            fd=sealed_plan_receipt(receipt)
            try:
                returncode = stream_collection(command+['--validated-plan-fd',str(fd)],log_path,pass_fds=(fd,))
            finally:os.close(fd)
            metadata, metadata_error = read_metadata(out)
            complete = (returncode == 0 and metadata.get("status") == "complete"
                        and (out / "frames.jsonl").is_file())
            cleanup = metadata.get("cleanup", {})
            cleanup_failed = bool(getattr(a, "reuse_scene", False) and complete and
                                  (cleanup.get("status") != "complete" or cleanup.get("remaining_actors")))
            if cleanup_failed:
                complete = False
            record(dict(episode=name, returncode=returncode,
                        status="complete" if complete else "failed",
                        collection_status=metadata.get("status"),
                        error=("Scene actor cleanup was incomplete; the owned scene must restart" if cleanup_failed
                               else failure_message(root, metadata, metadata_error, a.port, native_checkpoint)),
                        scene_log_checkpoint=native_checkpoint,
                        log=str(log_path), **frame_summary(plan_path, out)))
            if not complete:
                tqdm.write("Stopping after failure so it can be inspected.")
                exit_code = returncode if returncode > 0 else 1
                break
            progress.update(1)
    print("Batch failed" if exit_code else "Batch finished", flush=True)
    return exit_code


def scene_log_checkpoint(root, port):
    """Snapshot this owned scene's native log before the next collector starts."""
    try:
        owner = json.loads((log_dir(root) / "owned_sim.json").read_text())
        log = Path(owner["ue_log"]).resolve()
        if (int(owner['port']) != port or Path(owner['settings']).resolve() != settings_path(root).resolve() or
                not log.is_relative_to(log_dir(root).resolve())):
            return None
        stat = log.stat()
        return dict(port=port, created=owner['created'], settings=owner['settings'],
                    ue_log=str(log), offset=stat.st_size, inode=stat.st_ino, device=stat.st_dev)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def failure_message(root, metadata, fallback, port, checkpoint=None):
    """Report a matching native cause while retaining the failed image request."""
    message = fallback or metadata.get("failure")
    if "timed out" not in str(message).lower():
        return message
    try:
        record = json.loads((log_dir(root) / "owned_sim.json").read_text())
        started = int(metadata["created_unix_ns"]) / 1e9
        log = Path(record["ue_log"]).resolve()
        stat = log.stat()
        age = started - float(record["created"])
        if (int(record["port"]) != port or
                age < 0 or (checkpoint is None and age > 300) or
                not log.is_relative_to((log_dir(root)).resolve()) or
                stat.st_mtime < started):
            return message
        offset = 0
        if checkpoint is not None:
            # A reused scene may be hours old. Only inspect bytes appended for
            # this capture, from the same owned file and settings identity.
            if (checkpoint['port'] != port or checkpoint['created'] != record['created'] or
                    Path(record['settings']).resolve() != settings_path(root).resolve() or
                    Path(checkpoint['settings']).resolve() != settings_path(root).resolve() or
                    checkpoint['ue_log'] != str(log) or checkpoint['inode'] != stat.st_ino or
                    checkpoint['device'] != stat.st_dev or not 0 <= checkpoint['offset'] <= stat.st_size):
                return message
            offset = checkpoint['offset']
        with log.open("rb") as handle:
            handle.seek(max(offset, stat.st_size - 65536))
            tail = handle.read().decode("utf-8", errors="replace")
        # A Vulkan fatal error can itself lead to SIGSEGV in the crash handler.
        # Preserve the earlier device error rather than reporting only that signal.
        for cause, tokens in (("VK_ERROR_DEVICE_LOST", ("VK_ERROR_DEVICE_LOST",)),
                              ("SIGSEGV", ("SIGSEGV", "Signal 11 caught"))):
            if any(token in tail for token in tokens):
                return f"City10 crashed ({cause}) during image capture; {message}; see {log}"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return message


def file_bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def stop_new_scene(root, previous_record, launch_started):
    """Never clean an unchanged/old owner record, including occupied-port refusal."""
    record_path = log_dir(root) / "owned_sim.json"
    raw = file_bytes(record_path)
    if raw is None or raw == previous_record:
        return
    try:
        record = json.loads(raw)
        expected_settings = (settings_path(root)).resolve()
        if Path(record["settings"]).resolve() != expected_settings:
            raise ValueError("settings path does not belong to this run")
        created = float(record["created"])
        if created < launch_started - 1:
            raise ValueError("scene owner record predates this launch")
        pid = int(record["pid"])
        proc = Path("/proc") / str(pid)
        # /proc stat's comm field may include spaces; fields after its final ')'
        # start with state (3), ppid (4), pgrp (5), and starttime is field 22.
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        if int(stat[2]) != int(record["process_group_id"]) or int(stat[2]) != pid:
            raise ValueError("owner process group does not match")
        boot_time = next(float(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                         if line.startswith("btime "))
        process_started = boot_time + float(stat[19]) / os.sysconf("SC_CLK_TCK")
        if abs(process_started - created) > 3:
            raise ValueError("owner PID start time does not match; PID may have been reused")
        command = (proc / "cmdline").read_bytes().split(bytes([0]))
        setting_token = ("-settings=" + str(expected_settings)).encode()
        if setting_token not in command or not any(b"City_10" in token for token in command):
            raise ValueError("owner PID command does not match")
    except FileNotFoundError:
        # The scene may have crashed but its private display can still be alive.
        # The helper checks the display's exact PID/starttime/argv before signaling.
        if record.get("xvfb"):
            subprocess.run([sys.executable, '-B', str(SOURCE_ROOT / "scripts/stop_owned_sim.py"),
                            "--display-only"])
        print("Scene launcher has already exited; no unrelated process was stopped", flush=True)
        return
    except (OSError, ValueError, KeyError, StopIteration, TypeError) as exc:
        print(f"Scene cleanup ownership check refused: {exc}", file=sys.stderr, flush=True)
        return
    result = subprocess.run([sys.executable, '-B', str(SOURCE_ROOT / "scripts/stop_owned_sim.py")])
    if result.returncode:
        print(f"Scene cleanup returned {result.returncode}", file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RUNTIME_ROOT)
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--port", type=int, default=42110)
    p.add_argument("--plan-dir", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--launch-scene", action="store_true",
                   help="Start the project scene and stop only this launch on exit")
    p.add_argument("--reuse-scene", action="store_true",
                   help="Reuse the healthy owned scene after successful collection or verified clean quality rejection")
    p.add_argument("--image-rpc-mode", choices=("serial", "paired"), default="paired",
                   help="Formal-frame image requests; camera warmup remains serial")
    p.add_argument("--validate", action="store_true",
                   help="Validate saved data after a successful batch")
    p.add_argument("--render-ticks", type=int, default=3,
                   help="UE rendering ticks after assigning a frame pose; not motion steps")
    p.add_argument("--render-max-fps",type=float,default=120.,
                   help="Bounded Unreal render cap (1..120); does not change dataset motion steps")
    p.add_argument("--check-only", action="store_true",
                   help="Check selected plans and output directories without starting AirSim or writing data")
    p.add_argument("--no-progress", action="store_true", help="Disable progress bars")
    a = p.parse_args()
    if a.start < 1 or a.count < 1 or a.render_ticks < 1:
        p.error("--start, --count and --render-ticks must be positive")
    if not 1<=a.render_max_fps<=120:p.error("--render-max-fps must be finite and between 1 and 120")
    if a.reuse_scene and not a.launch_scene:
        p.error("--reuse-scene requires --launch-scene so ownership can be verified")
    root = a.root.resolve()
    if root!=RUNTIME_ROOT:p.error('--root must match the validated CGT_DATASET_ROOT (or the default source root)')
    plan_dir = (a.plan_dir or directory(root, "plans")).resolve()
    data_path = a.data_dir or directory(root, "data")
    if has_symlink_ancestor(data_path):
        p.error("--data-dir must use real directories without symbolic-link ancestors")
    data_dir = data_path.resolve()
    require_batch_path(plan_dir,'plans');require_batch_path(data_dir,'data')
    names = [f"episode_{number:06d}" for number in range(a.start, a.start + a.count)]
    settings = None
    if a.launch_scene:
        settings = json.loads((settings_path(root)).read_text())
        if a.port != settings["ApiServerPort"]:
            p.error("--port must match configs/airsim_settings.json when launching the scene")
    try:
        selected = preflight(a, plan_dir, data_dir, settings)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr, flush=True)
        return 1
    if a.check_only:
        print(json.dumps(dict(status="preflight_passed", episodes=selected), indent=2))
        return 0
    try:
        archive_empty_failures(root, selected, data_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Retry preparation failed: {exc}", file=sys.stderr, flush=True)
        return 1
    pending = sum(item["status"] == "ready" for item in selected)
    print(f"Preflight passed: {len(selected)} trajectories, {pending} pending; "
          "execution uses existing plans only", flush=True)

    previous_record = file_bytes(log_dir(root) / "owned_sim.json")
    launch_started = None
    reusable_scene = None
    retained_rejection = False
    exit_code = 0
    capture_started = False
    try:
        if a.launch_scene and pending:
            if a.reuse_scene:
                from owned_scene import OwnedScene
                reusable_scene = OwnedScene(root, a.port)
                reusable_scene.ensure(no_progress=a.no_progress)
            else:
                launch_started = time.time()
                command = [sys.executable, '-B', str(SOURCE_ROOT / "scripts/launch_city10.py")]
                if a.no_progress:
                    command.append("--no-progress")
                launched = subprocess.run(command)
                exit_code = launched.returncode if launched.returncode >= 0 else 128 - launched.returncode
                if exit_code not in (0, 130):
                    print(f"Capture infrastructure error: City10 launch failed ({exit_code})", file=sys.stderr, flush=True)
                    exit_code = 78
        if not exit_code:
            capture_started = True
            exit_code = collect_batch(a, root, plan_dir, data_dir)
        if not exit_code and a.validate:
            command = [sys.executable, '-B', str(SOURCE_ROOT / "scripts/validate_dataset.py"),
                       "--data-dir", str(data_dir),
                       "--report-dir", str(directory(root, "reports"))]
            for name in names:
                command.extend(("--episode", name))
            if a.no_progress:
                command.append("--no-progress")
            result = subprocess.run(command)
            exit_code = result.returncode if result.returncode >= 0 else 128 - result.returncode
        if reusable_scene is not None and not exit_code:
            reusable_scene.mark_clean()
        elif reusable_scene is not None and capture_started and exit_code == 1 and len(names) == 1:
            # Quality rejection remains a failed candidate. Reuse only after
            # its actors are gone and the owned, paused RPC scene is healthy.
            retained_rejection = reusable_scene.retain_rejected_capture(data_dir / names[0] / 'metadata.json')
    except KeyboardInterrupt:
        print("Interrupted; retaining saved frames.", flush=True)
        exit_code = 130
    except Exception as exc:
        print(f"Batch error: {exc}", file=sys.stderr, flush=True)
        # A shared scene/ownership failure cannot improve by trying the next
        # trajectory. Let the coordinator stop all workers immediately.
        exit_code = 78 if not capture_started or isinstance(exc, SceneOwnershipError) else 1
    finally:
        if reusable_scene is not None and exit_code and not retained_rejection:
            try:
                reusable_scene.stop()
            except (Exception, KeyboardInterrupt) as exc:
                print(f"Reusable scene cleanup did not finish: {exc}", file=sys.stderr, flush=True)
        if reusable_scene is not None:
            reusable_scene.release()
        if launch_started is not None:
            try:
                stop_new_scene(root, previous_record, launch_started)
            except (Exception, KeyboardInterrupt) as exc:
                print(f"Scene cleanup did not finish: {exc}", file=sys.stderr, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
