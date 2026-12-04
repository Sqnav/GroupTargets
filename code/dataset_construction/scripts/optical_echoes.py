#!/usr/bin/env python3
"""Use captured camera centres with the unchanged mixed-IQ numerical kernels.

This adapter has its own source-bound schema. It never adopts a body-reference
or historical branch output. One process owns one GPU and synthesizes serially;
the existing producer retains its durable writer, locks and resume checks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np

import generate_observer_echoes as producer
import observer_detectability as shared
import plan_validation
from runtime_layout import SOURCE, directory

MODEL = "group_plus_observer_camera_optical_center_pipeline_v1"
POSITION_REFERENCE = "reported camera optical center"
_PATCH_LOCK = threading.RLock()
_LOCAL = threading.local()


def adapter_identity():
    return dict(schema=MODEL, position_reference=POSITION_REFERENCE,
                capture_position_field="camera.camera_position_ned",
                velocity="outgoing camera-position difference; final previous segment",
                body_navigation_relabelled=False, RGB_rendered=False,
                adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


@contextmanager
def installed():
    """Temporarily adapt the producer inside an isolated synthesis/verifier child.

    Main/serve keep this context active throughout their serial RF work. The
    threaded coordinator invokes a separate verifier process and never enters
    this context. The lock protects nested calls in each isolated process.
    """
    with _PATCH_LOCK:
        if getattr(_LOCAL, "installed", False):
            yield
            return
        originals = []

        def replace(module, name, value):
            original = getattr(module, name)
            originals.append((module, name, original))
            setattr(module, name, value)
            return original

        original_trajectory = shared.trajectory_from_frames
        original_sources = shared.source_provenance
        original_response = producer.observer_response
        original_mixed = shared.mixed_frame
        original_prepare = producer.prepare_episode
        original_preserve = producer.preserve_io_compatible_provenance
        original_metadata = producer._metadata
        original_verify_row = producer._verify_row
        original_geometry = plan_validation.validate_observer_detectability_geometry

        def trajectory_from_frames(frames, **kwargs):
            if kwargs.get("source", "actual") != "actual":
                raise ValueError("Optical IQ requires measured camera poses, not planned poses")
            trajectory = original_trajectory(frames, **kwargs)
            try:
                positions = np.asarray([row["camera"]["camera_position_ned"] for row in frames], float)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Every captured frame must contain a measured camera centre") from exc
            if positions.shape != (len(frames), 3) or not np.isfinite(positions).all():
                raise ValueError("Captured camera centres must be finite three-vectors")
            trajectory["observer_body_positions"] = trajectory["observer_positions"].copy()
            trajectory["observer_positions"] = positions
            _LOCAL.body_positions = trajectory["observer_body_positions"]
            return trajectory

        def source_provenance(target_reference=None):
            result = copy.deepcopy(original_sources(target_reference))
            result["code_sha256"]["dataset_construction/scripts/optical_echoes.py"] = adapter_identity()["adapter_sha256"]
            result["fingerprint"] = producer.sha(producer.canonical(result["code_sha256"]).encode())
            result["observer_reference_adapter"] = adapter_identity()
            return result

        def observer_response(*args, **kwargs):
            response, reference = original_response(*args, **kwargs)
            reference["position_reference"] = POSITION_REFERENCE
            return response, reference

        def mixed_frame(trajectory, frame_index, *args, **kwargs):
            mixed, row, timings = original_mixed(trajectory, frame_index, *args, **kwargs)
            row["observer_reference"].update(
                position_reference=POSITION_REFERENCE,
                body_position_ned_m=trajectory["observer_body_positions"][frame_index].tolist(),
                body_navigation_relabelled=False)
            row["compute_backend"]["backend"] = MODEL
            return mixed, row, timings

        def validate_geometry(group, observer, metadata, **kwargs):
            body = getattr(_LOCAL, "body_positions", None)
            if body is None:
                raise ValueError("Optical validation has no authenticated captured body trajectory")
            # Keep the capture's frozen body contract intact, and independently
            # apply exactly the same all-CPI physical checks to the camera point.
            body_result = original_geometry(group, body, metadata, **kwargs)
            result = original_geometry(group, observer, metadata, **kwargs)
            if result is not None:
                result.update(position_reference=POSITION_REFERENCE,
                              source_body_geometry=body_result,
                              body_navigation_relabelled=False)
            return result

        def enhance(provenance):
            result = copy.deepcopy(provenance)
            result["observer_reference_adapter"] = adapter_identity()
            return result

        def preserve(current, previous):
            return original_preserve(enhance(current), previous)

        def prepare_episode(*args, **kwargs):
            try:
                prepared = original_prepare(*args, **kwargs)
                prepared["provenance"] = enhance(prepared["provenance"])
                prepared["fingerprint"] = producer.sha(producer.canonical(prepared["provenance"]).encode())
                return prepared
            finally:
                if hasattr(_LOCAL, "body_positions"):
                    del _LOCAL.body_positions

        def metadata(prepared):
            result = original_metadata(prepared)
            result["observer_reference"].update(position_reference=POSITION_REFERENCE,
                                                body_navigation_relabelled=False)
            result["observer_reference_adapter"] = adapter_identity()
            result["signal_model"] = "noisy group channel plus clean observer response at the measured camera optical centre"
            return result

        def verify_row(prepared, row, index):
            original_verify_row(prepared, row, index)
            reference = row.get("observer_reference", {})
            if (reference.get("position_reference") != POSITION_REFERENCE
                    or reference.get("body_navigation_relabelled") is not False
                    or reference.get("body_position_ned_m") != prepared["trajectory"]["observer_body_positions"][index].tolist()):
                raise ValueError(prepared["name"] + ": optical/body reference contract differs")

        try:
            replace(producer, "MODEL", MODEL)
            replace(shared, "trajectory_from_frames", trajectory_from_frames)
            replace(shared, "source_provenance", source_provenance)
            replace(producer, "observer_response", observer_response)
            replace(shared, "mixed_frame", mixed_frame)
            replace(plan_validation, "validate_observer_detectability_geometry", validate_geometry)
            replace(producer, "preserve_io_compatible_provenance", preserve)
            replace(producer, "prepare_episode", prepare_episode)
            replace(producer, "_metadata", metadata)
            replace(producer, "_verify_row", verify_row)
            _LOCAL.installed = True
            yield
        finally:
            producer._PREPARED_CACHE = None
            _LOCAL.installed = False
            for module, name, value in reversed(originals):
                setattr(module, name, value)


def verify_existing_echo_metadata(root, name, output, metadata, per_episode):
    """Check provenance in a child without patching the threaded coordinator."""
    payload = dict(root=str(root), name=name, output=str(output),
                   metadata=metadata, per_episode=per_episode)
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--verify-provenance"],
        input=json.dumps(payload, allow_nan=False), text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=240)
    if result.returncode:
        raise ValueError("Optical IQ provenance verification failed: " +
                         (result.stderr.strip() or result.stdout.strip()))
    try:
        response = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("Optical IQ verifier returned an invalid response") from exc
    if response != {"status": "passed"}:
        raise ValueError("Optical IQ verifier did not confirm provenance")


def _verify_provenance_from_stdin():
    payload = json.load(sys.stdin)
    if (not isinstance(payload, dict)
            or set(payload) != {"root", "name", "output", "metadata", "per_episode"}
            or any(not isinstance(payload[key], str) for key in ("root", "name", "output"))
            or any(not isinstance(payload[key], dict) for key in ("metadata", "per_episode"))):
        raise ValueError("Invalid optical IQ provenance request")
    # Call the original verifier directly. Calling the public coordinator API
    # here would recursively create verifier children.
    with installed():
        producer.verify_existing_echo_metadata(
            payload["root"], payload["name"], payload["output"],
            payload["metadata"], payload["per_episode"])
    print(json.dumps(dict(status="passed")), flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # The frozen numerical producer is always given real runtime paths.
    supplied = {item.split("=", 1)[0] for item in argv}
    for option, path in (("--data-dir", directory(SOURCE, "data")),
                         ("--report-dir", directory(SOURCE, "reports"))):
        if option not in supplied:
            argv.extend((option, str(path)))
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workers", type=int, default=1)
    options, _ = parser.parse_known_args(argv)
    if options.workers != 1:
        parser.error("Optical IQ uses one synthesis process per GPU; select multiple GPUs through build_dataset.sh")
    with installed():
        return producer.main(argv)


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-provenance"]:
        _verify_provenance_from_stdin()
    elif len(sys.argv) > 1 and sys.argv[1] == "--serve":
        parser = argparse.ArgumentParser()
        parser.add_argument("--serve", type=Path, required=True)
        parser.add_argument("--owner-pid", type=int, required=True)
        options = parser.parse_args()
        with installed():
            producer.serve(options.serve, options.owner_pid)
    else:
        raise SystemExit(main())
