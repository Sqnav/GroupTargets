"""Publish a source-bound optical-reference IQ dataset using existing captures."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[3]
RF_SCRIPTS = WORKSPACE / "code/dataset_construction/scripts"
FROZEN_CODE = WORKSPACE / "code/experiment_snapshots/dataset_construction/camera_center_branch_20261126/code"
RF_FILES = ("generate_echoes.py", "range_separation.py", "radar_signal/processor.py",
            "generate_observer_echoes.py", "observer_detectability.py", "generate_echoes_fast.py",
            "echo_acceleration.py")
SOURCE_FILES = ("metadata.json", "frames.jsonl", "echoes/metadata.json", "echoes/frames.jsonl")
SCHEMA = "optical_center_dataset_v1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def lock(path, *, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def copy_verified(source, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    require(sha(source) == expected, f"Source changed: {source}")
    if not target.exists():
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        shutil.copy2(source, temporary)
        require(sha(temporary) == expected, f"Copy differs: {source}")
        temporary.replace(target)
    require(sha(target) == expected, f"Conflicting output: {target}")


def capture_identity(source_root, episode):
    directory = source_root / "data" / episode
    capture = rows(directory / "frames.jsonl")
    echoes = rows(directory / "echoes/frames.jsonl")
    metadata, echo_metadata = read(directory / "metadata.json"), read(directory / "echoes/metadata.json")
    require(metadata.get("status") == echo_metadata.get("status") == "complete", f"Incomplete source: {episode}")
    require(len(capture) >= 2, f"Optical velocity requires two recorded poses: {episode}")
    require(len(capture) == len(echoes) == metadata["frame_count"] == echo_metadata["frame_count"],
            f"Source frame inventory differs: {episode}")
    require([r["frame_idx"] for r in capture] == [r["frame_idx"] for r in echoes] == list(range(len(capture))),
            f"Nonconsecutive source frames: {episode}")
    require(all(row["iq_path"] == f"iq/frame_{index:05d}.npy" for index, row in enumerate(echoes)),
            f"Unexpected source IQ paths: {episode}")
    rgb = []
    for row in capture:
        path = directory / row["rgb_path"]
        require(path.resolve().is_relative_to(directory.resolve()) and path.is_file(), f"Invalid RGB path: {path}")
        info = path.stat()
        rgb.append(dict(path=row["rgb_path"], size=info.st_size, inode=info.st_ino,
                        device=info.st_dev, mtime_ns=info.st_mtime_ns))
    return dict(frames=len(capture), files={name: sha(directory / name) for name in SOURCE_FILES},
                plan_sha256=sha(source_root / "plans" / (episode + ".json")), rgb=rgb)


def initialize(args):
    source, run = args.source_root.resolve(), args.run_root.resolve()
    require(not run.is_relative_to(source) and not source.is_relative_to(run), "Source and run roots must be independent")
    require(args.count > 0 and args.start > 0 and args.shards > 0 and 0 <= args.rank < args.shards,
            "Invalid start/count/rank/shards")
    require(args.limit is None or args.limit > 0, "Limit must be positive")
    episodes = [f"episode_{number:06d}" for number in range(args.start, args.start + args.count)]
    inventory = {episode: capture_identity(source, episode) for episode in episodes}
    roster = read(args.splits_manifest)
    splits = {role: [episode for episode in episodes if episode in part["episode_ids"]]
              for role, part in roster["splits"].items()}
    require(sorted(e for values in splits.values() for e in values) == episodes, "Split membership must cover each source once")
    protocol = dict(schema=SCHEMA, source_root=str(source), request=dict(start=args.start, count=args.count),
        authorization="User requested all existing 1000 capture specifications, including TEST, with reused RGB and observer IQ reference at the existing camera optical center",
        policy=dict(RGB="immutable original pixels and poses", observer_reference="reported camera optical center",
                    body_navigation="original recorded body poses", RF="original source kernels and per-frame noise seeds",
                    original_IQ_replay="bitwise original mixture replay before regeneration or certified inherited replay with source and output IQ hash verification",
                    TEST_generation_authorized=True, training=False, recapture=False),
        counts=dict(episodes=len(episodes), frames=sum(value["frames"] for value in inventory.values())),
        episodes=inventory, splits=splits, splits_source=dict(path=str(args.splits_manifest.resolve()), sha256=sha(args.splits_manifest)),
        code=dict(wrapper_sha256=sha(__file__), frozen_generator_sha256=sha(FROZEN_CODE / "camera_center_branch/generate.py"),
                  frozen_common_sha256=sha(FROZEN_CODE / "camera_center_branch/common.py"),
                  RF={name: sha(RF_SCRIPTS / name) for name in RF_FILES}))
    if args.reuse_branch:
        reuse_root = args.reuse_branch.resolve()
        if args.reuse_receipts_root:
            receipts = args.reuse_receipts_root.resolve()
        else:
            receipts = WORKSPACE / "results" / reuse_root.relative_to(WORKSPACE / "data")
        protocol["reuse"] = dict(branch_root=str(reuse_root), receipts_root=str(receipts),
                                protocol_sha256=sha(receipts / "protocol.json"))
    run.mkdir(parents=True, exist_ok=True)
    with lock(run / ".initialization.lock"):
        protocol_path = run / "protocol.json"
        if protocol_path.exists():
            require(read(protocol_path) == protocol, "Existing run protocol/source/code differs")
        else:
            write(protocol_path, protocol)
        view = run / "source"
        view.mkdir(exist_ok=True)
        for name, target in (("data", source / "data"), ("scripts", RF_SCRIPTS)):
            path = view / name
            if not os.path.lexists(path):
                path.symlink_to(target, target_is_directory=True)
            require(path.is_symlink() and path.resolve() == target.resolve(), f"Wrong source view: {path}")
        copy_verified(protocol_path, run / "data/protocol.json", sha(protocol_path))
    return source, run, protocol


def legacy_generator(run):
    sys.path.insert(0, str(FROZEN_CODE))
    common = importlib.import_module("camera_center_branch.common")
    common.DATA, common.BRANCH = run / "source", run
    sys.path.insert(0, str(RF_SCRIPTS))
    generate = importlib.import_module("camera_center_branch.generate")
    generate.DATA, generate.BRANCH = run / "source", run
    return generate


def final_metadata(base_text, episode, protocol, protocol_sha, method):
    metadata = json.loads(base_text)
    metadata["source_path"] = f"{episode}/frames.jsonl"
    metadata["dataset_derivation"] = dict(schema=SCHEMA, protocol_sha256=protocol_sha,
        observer_reference="existing reported camera optical center", body_navigation_relabelled=False,
        RGB_rendered=False, method=method, source_identity=protocol["episodes"][episode]["files"])
    return metadata


def validate_episode(run, raw, episode, protocol, *, verify_source):
    expected = protocol["episodes"][episode]
    folder = raw / episode
    receipt = read(folder / "derivation.json")
    require(receipt["protocol_sha256"] == sha(run / "protocol.json") and receipt["source"] == expected,
            f"Derivation identity differs: {episode}")
    require(receipt["original_replays_exact"] is True and receipt["frames"] == expected["frames"],
            f"Original replay is incomplete: {episode}")
    proof = receipt["proof"]
    if proof["method"] == "certified_existing_optical_IQ":
        inherited = proof["inherited_receipt"]
        require(hashlib.sha256(proof["inherited_receipt_text"].encode()).hexdigest() == proof["inherited_receipt_sha256"] and
                json.loads(proof["inherited_receipt_text"]) == inherited, "Inherited receipt identity differs")
        frozen_protocol = json.loads(proof["inherited_protocol_text"])
        require(hashlib.sha256(proof["inherited_protocol_text"].encode()).hexdigest() ==
                protocol["reuse"]["protocol_sha256"] == proof["inherited_protocol_sha256"], "Inherited protocol identity differs")
        for name, checksum in protocol["code"]["RF"].items():
            require([value for path, value in frozen_protocol["protected"].items() if path.endswith("/scripts/" + name)] == [checksum],
                    f"Inherited RF differs: {name}")
        expected_protocol = proof["inherited_protocol_sha256"]
    elif proof["method"] == "original_kernel_bitwise_replay_and_optical_regeneration":
        inherited = proof["generation_receipt"]
        expected_protocol = receipt["protocol_sha256"]
    else:
        raise ValueError(f"Unknown derivation method: {episode}")
    require(inherited["all_original_replays_exact"] is True and
            inherited["bitwise_original_replays"] == inherited["frames"] == expected["frames"], "Replay receipt count differs")
    identity = inherited["identity"]
    require(identity["protocol_sha256"] == expected_protocol and
            identity["source_sha256"] == protocol["code"]["frozen_generator_sha256"], "Replay generator identity differs")
    for key, name in (("capture_sha256", "frames.jsonl"), ("capture_metadata_sha256", "metadata.json"),
                      ("old_echo_metadata_sha256", "echoes/metadata.json"), ("old_echo_frames_sha256", "echoes/frames.jsonl")):
        require(identity[key] == expected["files"][name], f"Replay source identity differs: {episode}/{name}")
    base_text = proof["base_echo_metadata_text"]
    require(hashlib.sha256(base_text.encode()).hexdigest() == inherited["output_echo_metadata_sha256"], "Base echo metadata identity differs")
    if verify_source:
        require(capture_identity(Path(protocol["source_root"]), episode) == expected, f"Source changed: {episode}")
    for name in ("metadata.json", "frames.jsonl"):
        require(sha(folder / name) == expected["files"][name], f"Capture copy changed: {episode}/{name}")
    require(sha(raw / "plans" / (episode + ".json")) == expected["plan_sha256"], f"Plan changed: {episode}")
    for name, checksum in receipt["outputs"].items():
        require(name in ("echoes/metadata.json", "echoes/frames.jsonl"), "Unknown output checksum")
        require(sha(folder / name) == checksum, f"Output metadata changed: {episode}/{name}")
    require(set(receipt["outputs"]) == {"echoes/metadata.json", "echoes/frames.jsonl"}, "Missing output checksums")
    metadata = read(folder / "echoes/metadata.json")
    require(metadata == final_metadata(base_text, episode, protocol, receipt["protocol_sha256"], proof["method"]),
            f"Final echo derivation differs: {episode}")
    capture, echoes = rows(folder / "frames.jsonl"), rows(folder / "echoes/frames.jsonl")
    require(metadata["status"] == "complete" and metadata["schema_version"] == "group_plus_observer_camera_optical_center_v1",
            f"Wrong output reference: {episode}")
    require(len(capture) == len(echoes) == expected["frames"] == metadata["frame_count"], f"Output frame count differs: {episode}")
    require(metadata["frames_sha256"] == sha(folder / "echoes/frames.jsonl"), f"Echo manifest changed: {episode}")
    require(inherited["output_echo_frames_sha256"] == metadata["frames_sha256"], "Replay output manifest differs")
    original_rows = rows(Path(protocol["source_root"]) / "data" / episode / "echoes/frames.jsonl") if verify_source else None
    for index, (cap, echo, rgb) in enumerate(zip(capture, echoes, expected["rgb"])):
        require(cap["frame_idx"] == echo["frame_idx"] == index, f"Output frame order differs: {episode}")
        require(echo["observer_reference"]["position_ned_m"] == cap["camera"]["camera_position_ned"],
                f"Optical reference differs: {episode}/{index}")
        require(echo["observer_reference"]["body_position_ned_m"] == cap["observer"]["position_ned"],
                f"Body navigation differs: {episode}/{index}")
        info = (folder / rgb["path"]).stat()
        require([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] ==
                [rgb["device"], rgb["inode"], rgb["size"], rgb["mtime_ns"]], f"RGB identity differs: {episode}/{index}")
        path = folder / "echoes" / echo["iq_path"]
        require(echo["iq_path"] == f"iq/frame_{index:05d}.npy", f"Unexpected output IQ path: {episode}/{index}")
        require(path.resolve().is_relative_to((folder / "echoes/iq").resolve()) and path.is_file(), f"Invalid output IQ path: {path}")
        require(sha(path) == echo["iq_sha256"], f"Output IQ changed: {episode}/{index}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        require(array.dtype == np.complex64 and list(array.shape) == metadata["provenance"]["config"]["iq_shape"],
                f"Output IQ shape/dtype differs: {episode}/{index}")
        del array
        require(echo["original_mixture_bitwise_replayed"] is True, "Frame replay proof missing")
        if original_rows is not None:
            original = original_rows[index]
            require(echo["original_iq_sha256"] == original["iq_sha256"], "Parent IQ identity differs")
            source_iq = Path(protocol["source_root"]) / "data" / episode / "echoes" / original["iq_path"]
            require(sha(source_iq) == original["iq_sha256"], f"Original source IQ changed: {episode}/{index}")
            for key in ("noise_rms", "group_component_noise_rms", "group_component_seed_entropy", "target_positions_ned_m",
                        "target_velocities_ned_m_s", "complex_amplitude_real", "complex_amplitude_imag"):
                require(echo[key] == original[key], f"Group/noise changed: {episode}/{index}/{key}")
    require(len(list((folder / "echoes/iq").glob("*.npy"))) == expected["frames"], f"Unexpected IQ files: {episode}")
    return dict(episode_id=episode, frames=expected["frames"], derivation_path=f"{episode}/derivation.json",
                derivation_sha256=sha(folder / "derivation.json"), plan_path=f"plans/{episode}.json",
                plan_sha256=expected["plan_sha256"])


def reuse_episode(run, episode, protocol, generate):
    reuse = protocol.get("reuse")
    if not reuse or not (Path(reuse["branch_root"]) / "data" / episode).is_dir():
        return None
    receipts = Path(reuse["receipts_root"])
    require(sha(receipts / "protocol.json") == reuse["protocol_sha256"], "Inherited protocol changed")
    old_protocol = read(receipts / "protocol.json")
    for name, checksum in protocol["code"]["RF"].items():
        frozen = [value for path, value in old_protocol["protected"].items() if path.endswith("/scripts/" + name)]
        require(frozen == [checksum], f"Inherited RF source differs: {name}")
    old = Path(reuse["branch_root"]) / "data" / episode
    old_receipt_path = receipts / "generation_receipts" / (episode + ".json")
    receipt = read(old_receipt_path)
    expected = protocol["episodes"][episode]
    old_identity = receipt["identity"]
    identity_names = {"capture_sha256": "frames.jsonl", "capture_metadata_sha256": "metadata.json",
                      "old_echo_metadata_sha256": "echoes/metadata.json", "old_echo_frames_sha256": "echoes/frames.jsonl"}
    require(all(old_identity[key] == expected["files"][name] for key, name in identity_names.items()),
            f"Inherited source differs: {episode}")
    require(old_identity["protocol_sha256"] == reuse["protocol_sha256"] and
            old_identity["source_sha256"] == protocol["code"]["frozen_generator_sha256"], f"Inherited generator differs: {episode}")
    require(receipt["all_original_replays_exact"] is True and receipt["bitwise_original_replays"] == expected["frames"],
            f"Inherited replay incomplete: {episode}")
    require(sha(old / "echoes/metadata.json") == receipt["output_echo_metadata_sha256"] and
            sha(old / "echoes/frames.jsonl") == receipt["output_echo_frames_sha256"], f"Inherited output changed: {episode}")
    metadata = read(old / "echoes/metadata.json")
    require(metadata["schema_version"] == "group_plus_observer_camera_optical_center_v1" and metadata["status"] == "complete",
            f"Wrong inherited reference: {episode}")
    output = generate.clone_capture(episode)
    capture, inherited = rows(output / "frames.jsonl"), rows(old / "echoes/frames.jsonl")
    require(len(capture) == len(inherited) == expected["frames"], f"Inherited frame count differs: {episode}")
    for index, (cap, row) in enumerate(zip(capture, inherited)):
        require(row["frame_idx"] == index and row["observer_reference"]["position_ned_m"] == cap["camera"]["camera_position_ned"],
                f"Inherited optical pose differs: {episode}/{index}")
        require(row["iq_path"] == f"iq/frame_{index:05d}.npy", f"Invalid inherited IQ path: {episode}/{index}")
        copy_verified(old / "echoes" / row["iq_path"], output / "echoes" / row["iq_path"], row["iq_sha256"])
    copy_verified(old / "echoes/frames.jsonl", output / "echoes/frames.jsonl", receipt["output_echo_frames_sha256"])
    base_text = (old / "echoes/metadata.json").read_text()
    metadata_path = output / "echoes/metadata.json"
    if metadata_path.exists():
        require(read(metadata_path) in (metadata, final_metadata(base_text, episode, protocol, sha(run / "protocol.json"),
                                                               "certified_existing_optical_IQ")), "Conflicting inherited metadata")
    else:
        copy_verified(old / "echoes/metadata.json", metadata_path, receipt["output_echo_metadata_sha256"])
    return dict(method="certified_existing_optical_IQ", inherited_protocol_sha256=reuse["protocol_sha256"],
                inherited_receipt_sha256=sha(old_receipt_path), inherited_receipt=receipt,
                inherited_receipt_text=old_receipt_path.read_text(),
                inherited_protocol_text=(receipts / "protocol.json").read_text(), base_echo_metadata_text=base_text)


def generate_episode(run, episode, protocol, generate):
    source = Path(protocol["source_root"])
    expected = protocol["episodes"][episode]
    require(capture_identity(source, episode) == expected, f"Source changed: {episode}")
    output = run / "data" / episode
    if (output / "derivation.json").exists():
        return validate_episode(run, run / "data", episode, protocol, verify_source=True)
    for row in rows(source / "data" / episode / "echoes/frames.jsonl"):
        require(sha(source / "data" / episode / "echoes" / row["iq_path"]) == row["iq_sha256"],
                f"Original IQ changed: {episode}/{row['frame_idx']}")
    proof = reuse_episode(run, episode, protocol, generate)
    if proof is None:
        generate.generate_episode(episode)
        original = read(run / "generation_receipts" / (episode + ".json"))
        require(original["all_original_replays_exact"] is True and original["frames"] == expected["frames"],
                f"Original replay incomplete: {episode}")
        base_path = run / "base_metadata" / (episode + ".json")
        if not base_path.exists():
            copy_verified(output / "echoes/metadata.json", base_path, original["output_echo_metadata_sha256"])
        require(sha(base_path) == original["output_echo_metadata_sha256"], "Regenerated base metadata changed")
        proof = dict(method="original_kernel_bitwise_replay_and_optical_regeneration", generation_receipt=original,
                     base_echo_metadata_text=base_path.read_text())
    copy_verified(source / "plans" / (episode + ".json"), run / "data/plans" / (episode + ".json"), expected["plan_sha256"])
    metadata_path = output / "echoes/metadata.json"
    base_text = proof["base_echo_metadata_text"]
    finalized = final_metadata(base_text, episode, protocol, sha(run / "protocol.json"), proof["method"])
    require(read(metadata_path) in (json.loads(base_text), finalized), "Conflicting regenerated metadata")
    write(metadata_path, finalized)
    write(output / "derivation.json", dict(schema=SCHEMA, episode_id=episode, source=expected,
        protocol_sha256=sha(run / "protocol.json"), frames=expected["frames"], original_replays_exact=True,
        proof=proof, outputs={name: sha(output / name) for name in ("echoes/metadata.json", "echoes/frames.jsonl")}))
    return validate_episode(run, run / "data", episode, protocol, verify_source=True)


def validate_dataset(run_root, raw_root=None, verify_source=True):
    """Read-only full validation, supporting the dataset's final renamed root."""
    run = Path(run_root).resolve()
    raw = Path(raw_root).resolve() if raw_root is not None else run / "data"
    protocol = read(run / "protocol.json")
    require(protocol["schema"] == SCHEMA and sha(raw / "protocol.json") == sha(run / "protocol.json"), "Dataset protocol differs")
    index, splits = read(raw / "dataset.json"), read(raw / "splits.json")
    require(index["protocol_sha256"] == sha(run / "protocol.json") and splits == protocol["splits"], "Dataset binding differs")
    episodes = sorted(protocol["episodes"])
    require(sorted(path.name for path in raw.glob("episode_*") if path.is_dir()) == episodes, "Dataset episode coverage differs")
    records = [validate_episode(run, raw, episode, protocol, verify_source=verify_source) for episode in episodes]
    require(index["episodes"] == records and index["counts"] == protocol["counts"], "Dataset index differs")
    return dict(status="complete", schema=SCHEMA, counts=protocol["counts"],
                protocol_sha256=sha(run / "protocol.json"), index_sha256=sha(raw / "dataset.json"),
                splits_sha256=sha(raw / "splits.json"), verified_source=verify_source,
                raw_root=str(raw), verified_unix=time.time())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=WORKSPACE / "data/dataset_construction")
    parser.add_argument("--run-root", type=Path, default=WORKSPACE / "results/joint_processing/dataset_construction/co_center_32mhz_20261130")
    parser.add_argument("--splits-manifest", type=Path,
                        default=WORKSPACE / "results/joint_processing/dataset_construction/batches/dinov3_error_repair/current_inventory.json")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reuse-branch", type=Path)
    parser.add_argument("--reuse-receipts-root", type=Path)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--skip-source-check", action="store_true")
    args = parser.parse_args()
    if args.validate:
        print(json.dumps(validate_dataset(args.run_root, args.raw_root, verify_source=not args.skip_source_check)))
        return
    source, run, protocol = initialize(args)
    episodes = sorted(protocol["episodes"])[args.rank::args.shards]
    pending = episodes[:args.limit] if args.limit else episodes
    status_path = run / f"status_rank{args.rank}.json"
    with lock(run / f".generation_rank{args.rank}.lock", blocking=False):
        state = dict(status="running", rank=args.rank, shards=args.shards, total=len(episodes), completed=0,
                     frames=0, started_unix=time.time(), pid=os.getpid(), protocol_sha256=sha(run / "protocol.json"))
        write(status_path, state)
        try:
            generate = legacy_generator(run)
            for episode in pending:
                state.update(current_episode=episode, updated_unix=time.time())
                write(status_path, state)
                with lock(run / ".episode_locks" / (episode + ".lock")):
                    record = generate_episode(run, episode, protocol, generate)
                state.update(completed=state["completed"] + 1, frames=state["frames"] + record["frames"], updated_unix=time.time())
                write(status_path, state)
                print(json.dumps(state), flush=True)
            state["status"] = "shard_complete" if len(pending) == len(episodes) else "pilot_complete"
            write(status_path, state)
            with lock(run / ".completion.lock"):
                all_episodes = sorted(protocol["episodes"])
                if all((run / "data" / ep / "derivation.json").is_file() for ep in all_episodes):
                    records = [dict(episode_id=ep, frames=protocol["episodes"][ep]["frames"],
                                    derivation_path=f"{ep}/derivation.json", derivation_sha256=sha(run / "data" / ep / "derivation.json"),
                                    plan_path=f"plans/{ep}.json", plan_sha256=protocol["episodes"][ep]["plan_sha256"])
                               for ep in all_episodes]
                    write(run / "data/splits.json", protocol["splits"])
                    write(run / "data/dataset.json", dict(schema=SCHEMA, protocol_sha256=sha(run / "protocol.json"),
                                                         counts=protocol["counts"], episodes=records))
                    completion = validate_dataset(run)
                    write(run / "completion.json", completion)
                    state.update(status="complete", dataset_counts=completion["counts"])
                    write(status_path, state)
        except BaseException as error:
            state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                         error=str(error), traceback=traceback.format_exc(), updated_unix=time.time())
            write(status_path, state)
            raise


if __name__ == "__main__":
    main()
