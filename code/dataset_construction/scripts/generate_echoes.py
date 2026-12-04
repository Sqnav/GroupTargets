#!/usr/bin/env python3
"""Shared single-site RF mathematics and immutable-source utilities.

Group responses are returned in memory for mixed synthesis and planning. There
is no standalone group-only output loop or command-line generation entry point.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from radar_signal import RadarConfig, synthesize_iq
from radar_signal.processor import C
from range_separation import policy as range_policy, choose_station, audit as range_audit, measured_profile, qualify

MODEL = "single_site_point_scatterer_channel_iq"


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_text(path, content):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_trajectories(root, source):
    folder = root / ("data" if source == "actual" else "plans")
    paths = sorted(folder.glob("episode_*/frames.jsonl") if source == "actual"
                   else folder.glob("episode_*.json"))
    if not paths:
        raise ValueError(f"No {source} trajectories in {folder}")
    trajectories = []
    for path in paths:
        name = path.parent.name if source == "actual" else path.stem
        if not re.fullmatch(r"episode_[0-9]{6}", name):
            raise ValueError(f"Invalid episode name: {name}")
        if source == "actual":
            meta_path = path.parent / "metadata.json"
            meta = json.loads(meta_path.read_text())
            if meta.get("status") != "complete":
                raise ValueError(f"{name}: actual collection is incomplete; use --source plans explicitly if intended")
            frames = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if meta.get("frame_count") != len(frames):
                raise ValueError(f"{name}: metadata/frame count mismatch")
            ids = frames[0]["group"]["ids"] if frames else []
            if any(f["group"]["ids"] != ids for f in frames):
                raise ValueError(f"{name}: target identities/order changed")
            positions = [f["group"]["positions_ned"] for f in frames]
            times = [f.get("sim_timestamp_ns") for f in frames]
            metadata_hash = digest_file(meta_path)
        else:
            plan = json.loads(path.read_text())
            frames = plan["frames"]
            ids = plan["metadata"]["member_ids"]
            positions = [f["group_positions_ned"] for f in frames]
            times = [None] * len(frames)
            metadata_hash = None
        pos = np.asarray(positions, dtype=np.float64)
        if (len(frames) < 2 or not ids or len(set(ids)) != len(ids) or
                pos.shape != (len(frames), len(ids), 3) or not np.isfinite(pos).all()):
            raise ValueError(f"{name}: require at least two finite, consistently identified trajectory frames")
        if [f["frame_idx"] for f in frames] != list(range(len(frames))):
            raise ValueError(f"{name}: frame indices must be contiguous from zero")
        trajectories.append(dict(name=name, number=int(name[8:]), ids=ids, positions=pos,
            source=source, source_path=str(path.resolve()), source_sha256=digest_file(path),
            metadata_sha256=metadata_hash, source_timestamps=times,
            phases=[f.get("phase") for f in frames]))
    return trajectories


def resolve_config(config, trajectories):
    config = json.loads(json.dumps(config))
    for key in ("frame_interval_s", "reference_range_m", "relative_rcs"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not np.isfinite(config["snr_db"]) or not -60 <= config["snr_db"] <= 120:
        raise ValueError("snr_db must be in [-60,120]")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    shape = config["iq_shape"]
    if (len(shape) != 4 or any(type(n) is not int or n < 4 for n in shape)
            or math.prod(shape) > 8_000_000 or shape[2] * shape[3] > 65536):
        raise ValueError("iq_shape must satisfy bs_signal's four-axis sample limits")
    radar = RadarConfig(config["carrier_hz"], config["bandwidth_hz"], config["pulse_interval_s"])
    if shape[0] * radar.pulse_interval_s > config["frame_interval_s"]:
        raise ValueError("A CPI must fit inside one assigned trajectory-frame interval")
    if "station" in config:
        raise ValueError("Use station_defaults and stations keyed by episode; a shared station is no longer supported")
    stations = config.setdefault("stations", {})
    for trajectory in trajectories:
        name = trajectory["name"]
        station = dict(config["station_defaults"], **stations.get(name, {}))
        if range_policy(config) and station["position_ned_m"] is None:
            station = choose_station(trajectory,config,station,radar,geometry)
        resolve_station(station, trajectory)
        stations[name] = station
        if range_policy(config):
            per_episode=episode_config(config,trajectory)
            result=range_audit(per_episode,geometry(trajectory,per_episode,radar),radar)
            if not result["passed"]:
                raise ValueError(f"{name}: fixed station fails two-range-peak check at frames {result['failed_frames']}; "
                                 "set this station position_ned_m=null to search a new fixed site")
    return config, radar


def resolve_station(station, trajectory):
    if not np.isfinite(station["heading_deg"]):
        raise ValueError("Station heading must be finite")
    if station["position_ned_m"] is None:
        if (not np.isfinite([station["auto_margin_m"], station["auto_height_m"]]).all()
                or station["auto_margin_m"] <= 0):
            raise ValueError("Automatic station margin must be positive and height finite")
        if station["heading_deg"] != 0:
            raise ValueError("Automatic placement requires heading_deg=0; set explicit position for another heading")
        points = trajectory["positions"].reshape(-1, 3)
        station["position_ned_m"] = [float(points[:, 0].min() - station["auto_margin_m"]),
            float((points[:, 1].min() + points[:, 1].max()) / 2), -float(station["auto_height_m"])]
        station["placement"] = "fixed site selected independently for this episode; no map LOS validation"
    position = np.asarray(station["position_ned_m"], dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("station.position_ned_m must be a finite three-vector")


def episode_config(config, trajectory):
    """Fingerprint only this episode's site, so editing another site is independent."""
    result = {k: v for k, v in config.items() if k not in ("station_defaults", "stations")}
    result["station"] = config["stations"][trajectory["name"]]
    return result


def geometry(trajectory, config, radar):
    pos = trajectory["positions"]
    velocity = np.empty_like(pos)
    velocity[:-1] = np.diff(pos, axis=0) / config["frame_interval_s"]
    velocity[-1] = velocity[-2]  # Last CPI extrapolates the final measured segment.
    heading = math.radians(config["station"]["heading_deg"])
    c, s = math.cos(heading), math.sin(heading)
    # Columns map local forward/lateral/up coordinates to NED. This follows
    # bs_signal's +up elevation convention; it is a basis, not a NED quaternion.
    basis = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., -1.]])
    relative = pos - np.asarray(config["station"]["position_ned_m"])
    local = relative @ basis
    ranges = np.linalg.norm(relative, axis=-1)
    if np.any(local[..., 0] <= 0) or np.any(ranges <= 0):
        raise ValueError(f"{trajectory['name']}: a target is outside the fixed array's forward hemisphere")
    radial = np.sum(relative * velocity, axis=-1) / ranges
    range_limit = C * config["iq_shape"][1] / (2 * radar.bandwidth_hz)
    velocity_limit = radar.wavelength / (4 * radar.pulse_interval_s)
    if np.any(ranges >= range_limit) or np.any(np.abs(radial) >= velocity_limit):
        raise ValueError(f"{trajectory['name']}: range/Doppler aliasing; change subcarrier count or PRI explicitly")
    # bs_signal assumes approximately stationary direction/range bin during a CPI.
    cpi_span = (config["iq_shape"][0] - 1) * radar.pulse_interval_s
    travel = np.linalg.norm(velocity, axis=-1) * cpi_span
    range_fraction = np.max(np.abs(radial) * cpi_span) / (C / (2 * radar.bandwidth_hz))
    angular_fraction = np.max(travel / ranges) / min(2 / config["iq_shape"][2], 2 / config["iq_shape"][3])
    if range_fraction > .25 or angular_fraction > .25:
        raise ValueError(f"{trajectory['name']}: motion within CPI exceeds the point-model approximation; shorten CPI")
    return dict(local=local, ranges=ranges, velocity=velocity, radial=radial, basis=basis,
        range_limit=range_limit, velocity_limit=velocity_limit,
        range_migration_resolution_fraction=float(range_fraction),
        direction_change_resolution_fraction=float(angular_fraction))


def frame_signal(trajectory, frame_index, config, radar, geo):
    ranges = geo["ranges"][frame_index]
    amplitudes = (config["reference_range_m"] / ranges)**2 * math.sqrt(config["relative_rcs"])
    amplitudes = amplitudes * np.exp(-4j * np.pi * ranges / radar.wavelength)
    clean = synthesize_iq(radar, tuple(config["iq_shape"]),
        list(zip(geo["local"][frame_index], geo["radial"][frame_index], amplitudes))).astype(np.complex64)
    clean_power = float(np.mean(np.abs(clean)**2, dtype=np.float64))
    if not np.isfinite(clean_power) or clean_power <= 0:
        raise ValueError("Nonpositive/nonfinite total echo power")
    noise_rms = math.sqrt(clean_power / 10**(config["snr_db"] / 10))
    entropy = [config["seed"], trajectory["number"], frame_index]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    noise = (rng.standard_normal(clean.shape, dtype=np.float32) +
             1j * rng.standard_normal(clean.shape, dtype=np.float32)) * np.float32(noise_rms / math.sqrt(2))
    noise_power = float(np.mean(np.abs(noise)**2, dtype=np.float64))
    iq = clean + noise
    if not np.isfinite(iq).all():
        raise ValueError("Nonfinite generated IQ")
    local = geo["local"][frame_index]
    labels = dict(frame_idx=frame_index, physical_time_s=frame_index * config["frame_interval_s"],
        station_position_ned_m=config["station"]["position_ned_m"],
        station_velocity_ned_m_s=[0., 0., 0.], station_heading_deg=config["station"]["heading_deg"],
        phase=trajectory["phases"][frame_index], target_ids=trajectory["ids"],
        target_positions_ned_m=trajectory["positions"][frame_index].tolist(),
        target_velocities_ned_m_s=geo["velocity"][frame_index].tolist(),
        target_positions_array_m=local.tolist(), range_m=ranges.tolist(),
        azimuth_rad=np.arctan2(local[:, 1], local[:, 0]).tolist(),
        elevation_rad=np.arcsin(np.clip(local[:, 2] / ranges, -1, 1)).tolist(),
        radial_velocity_m_s=geo["radial"][frame_index].tolist(),
        doppler_hz=(-2 * geo["radial"][frame_index] / radar.wavelength).tolist(),
        complex_amplitude_real=amplitudes.real.tolist(), complex_amplitude_imag=amplitudes.imag.tolist(),
        clean_power=clean_power, noise_rms=noise_rms, realized_snr_db=10 * math.log10(clean_power / noise_power),
        seed_entropy=entropy, velocity_extrapolated=frame_index == len(trajectory["positions"]) - 1,
        source_sim_timestamp_ns=trajectory["source_timestamps"][frame_index])
    if range_policy(config):
        check=qualify(measured_profile(iq,range_policy(config)["range_oversampling"]),ranges,config)
        labels["range_separation"]=check
        if not check["passed"]:
            raise ValueError(f"{trajectory['name']} frame {frame_index}: noisy IQ failed two-range-peak gate; "
                             "frame not committed; station/trajectory must be reconsidered")
    return iq, labels


def provenance(trajectory, config):
    value = dict(model=MODEL, config=config, source=trajectory["source"],
        source_sha256=trajectory["source_sha256"], metadata_sha256=trajectory["metadata_sha256"],
        generator_sha256=digest_file(__file__),
        range_separation_sha256=digest_file(ROOT / "scripts/range_separation.py"),
        bs_signal_sha256=digest_file(ROOT / "scripts/radar_signal/processor.py"), numpy_version=np.__version__)
    return hashlib.sha256(canonical(value).encode()).hexdigest(), value








