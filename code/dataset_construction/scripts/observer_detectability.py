"""Formal observer-mixture FFT qualification for planned or measured paths.

RF samples and FFT candidates are produced before observer/group labels enter
the post-hoc qualification. Nothing is written, plotted, reseeded or rescaled.
Risk indices only change evaluation order; a pass always covers every frame.
"""
from __future__ import annotations

from collections import Counter
import copy
from functools import lru_cache
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ECHO_ROOT = ROOT.parent / "echo_processing"
VERSION = "observer_fft_physical_match_v1"
CUDA_PRECHECK_BACKEND = "torch_cuda_complex128_rd_numpy_bartlett_precheck_v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy_from_config(config, override=None):
    """Normalize a frozen policy, retaining the planner's geometry sub-object.

    Missing/disabled is the legacy path. Processing options are frozen from the
    production configuration, not adjusted to make a candidate pass.
    """
    raw = copy.deepcopy(config.get("observer_detectability") if override is None else override)
    if raw is None:
        return None
    if not isinstance(raw, dict) or type(raw.get("enabled", False)) is not bool:
        raise ValueError("observer_detectability must be an object with a boolean enabled")
    if not raw.get("enabled", False):
        return None
    options = json.loads((ROOT / "configs/observer_fft_reference.json").read_text())
    defaults = dict(enabled=True, version=VERSION, position_gate_m=5., doppler_gate_hz=10.,
                    front_policy="ideal_two_sided", motion_model="exact_constant_velocity_cpi",
                    require_all_frames=True, require_single_fixed_station=True,
                    require_forward_observer=True, require_unambiguous_observer_range=True,
                    planning_margin_m=.05, processing_options=options)
    defaults.update(raw)
    required=defaults.get('required',True)
    if type(required) is not bool:
        raise ValueError('Observer detection required must be boolean')
    if not required and defaults.get('mode')!='diagnostic_all_frames':
        raise ValueError('Non-required observer detection must declare diagnostic_all_frames')
    if defaults["version"] != VERSION:
        raise ValueError("Unsupported observer detectability policy version")
    for key in ("require_all_frames", "require_single_fixed_station", "require_forward_observer",
                "require_unambiguous_observer_range"):
        if defaults[key] is not True:
            raise ValueError("The physical observer qualification requires " + key)
    for key, required in (("position_gate_m", 5.), ("doppler_gate_hz", 10.)):
        value = float(defaults[key])
        if not math.isfinite(value) or value != required:
            raise ValueError(key + " must retain the declared physical qualification threshold")
        defaults[key] = value
    margin = float(defaults["planning_margin_m"])
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("planning_margin_m must be finite and nonnegative")
    defaults["planning_margin_m"] = margin
    if defaults["front_policy"] != "ideal_two_sided" or defaults["motion_model"] != "exact_constant_velocity_cpi":
        raise ValueError("Observer qualification must use the formal observer response model")
    if defaults["processing_options"] != options or options.get("evaluation_gate_m") != defaults["position_gate_m"]:
        raise ValueError("Frozen detector options differ from the formal FFT processing configuration")
    if "geometry" in defaults and not isinstance(defaults["geometry"], dict):
        raise ValueError("observer_detectability.geometry must be an object")
    if any(key in defaults for key in ("observer_relative_rcs", "relative_rcs", "snr_db", "seed")):
        raise ValueError("Observer qualification cannot override RF amplitude, noise or seed")
    _json(defaults)  # A frozen policy must contain finite, JSON-safe values.
    return defaults


resolve_policy = policy_from_config


def source_provenance(target_reference=None):
    """Independent functional sources; exclude the calling process/CLI source."""
    paths = [Path(__file__), ROOT / "scripts/generate_echoes.py", ROOT / "scripts/range_separation.py",
             ROOT / "scripts/radar_signal/processor.py", ROOT / "scripts/generate_echoes_fast.py",
             ROOT / "scripts/echo_acceleration.py", ROOT / "scripts/planning_range_fast.py",
             ROOT / "scripts/generate_observer_echoes.py", ROOT / "scripts/uav_assets.py", ROOT / "scripts/observer_fft_reference.py", ROOT / "scripts/observer_fft_evaluation.py"]
    reference_table=ROOT/'configs/uav_reference_centers.json'
    if target_reference is not None:paths.append(reference_table)
    hashes = {str(path.relative_to(ROOT.parent)): _sha(path) for path in paths}
    return dict(version=VERSION, code_sha256=hashes,
                fingerprint=hashlib.sha256(_json(hashes).encode()).hexdigest())


@lru_cache(maxsize=1)
def _modules():
    # Lazy imports avoid planner/validation import cycles. The RF wrapper owns
    # CUDA context selection. Bartlett/refinement and the final NumPy reference
    # remain CPU work; qualification may first screen RD transforms on CUDA.
    import generate_echoes_fast as fast
    import generate_observer_echoes as observer
    from radar_signal import RadarConfig
    import echo_acceleration
    import observer_fft_reference as estimator
    import observer_fft_evaluation as evaluator
    return fast, observer, RadarConfig, echo_acceleration, estimator, evaluator


def trajectory_from_frames(frames, *, name, ids=None, source="actual"):
    """Adapt existing plan or capture rows; actual uses measured body origins."""
    if source not in ("actual", "plans") or len(frames) < 2:
        raise ValueError("Require an actual/plans trajectory with at least two frames")
    if [row["frame_idx"] for row in frames] != list(range(len(frames))):
        raise ValueError("Trajectory frame indices must be contiguous")
    if source == "actual":
        ids = list(frames[0]["group"]["ids"])
        if any(row["group"]["ids"] != ids for row in frames):
            raise ValueError("Actual group identity/order changed")
        positions = [row["group"]["positions_ned"] for row in frames]
        observer = [row["observer"]["position_ned"] for row in frames]
    else:
        positions = [row["group_positions_ned"] for row in frames]
        observer = [row["observer_reference_ned"] for row in frames]
        ids = list(ids) if ids is not None else [f"member_{i:02d}" for i in range(len(positions[0]))]
    return dict(name=name, number=int(name[8:]), ids=ids, positions=np.asarray(positions, float),
                observer_positions=np.asarray(observer, float), source=source,
                phases=[row.get("phase") for row in frames],
                source_timestamps=[row.get("sim_timestamp_ns") for row in frames])


def _configuration(config, trajectory, station):
    per = copy.deepcopy({key: value for key, value in config.items() if key not in ("stations", "station_defaults")})
    if station is None:
        station = config.get("station")
    if station is None:
        station = dict(config.get("station_defaults", {}), **config.get("stations", {}).get(trajectory["name"], {}))
    if not isinstance(station, dict) or station.get("position_ned_m") is None or station.get("handover") is not None:
        raise ValueError("Observer FFT qualification requires one explicit, fixed station")
    per["station"] = copy.deepcopy(station)
    return per


def _trajectory(trajectory, fast):
    value = dict(trajectory)
    if not re.fullmatch(r"episode_[0-9]{6}", value.get("name", "")):
        raise ValueError("A formal episode name is required to preserve the noise stream")
    value["positions"] = np.asarray(value["positions"], float)
    value["observer_positions"] = np.asarray(value["observer_positions"], float)
    group = value["positions"]
    if (group.ndim != 3 or group.shape[0] < 2 or group.shape[2] != 3 or
            value["observer_positions"].shape != (group.shape[0], 3) or
            not np.isfinite(group).all() or not np.isfinite(value["observer_positions"]).all()):
        raise ValueError("Require finite group[F,N,3] and observer body[F,3] trajectories")
    return fast._signal_trajectory(value)


def evaluate_detections(detections, label, config, policy=None):
    """Post-hoc physical joint association; never selects or alters FFT peaks."""
    frozen = policy_from_config(config, override=policy)
    if frozen is None:
        raise ValueError("Physical observer evaluation requires an enabled frozen policy")
    _, _, _, _, _, evaluator = _modules()
    reference = label["observer_reference"]
    errors = np.linalg.norm(np.asarray([row["position_ned_m"] for row in detections], float).reshape(-1, 3)
                            - np.asarray(reference["position_ned_m"], float), axis=1)
    evaluation = evaluator.evaluate_mixture(detections, label, frozen["position_gate_m"], config)
    observer = evaluation["evaluation_observer"]
    matches = observer.get("physical_matches", [])
    selected = next((row for row in detections if matches and row["candidate_id"] == matches[0]["candidate_id"]), None)
    reasons = []
    if not reference.get("included_in_iq"):
        reasons.append("observer_not_in_iq")
    if reference.get("in_forward_hemisphere") is not True or reference.get("forward_pulse_fraction") != 1.:
        reasons.append("observer_not_forward_entire_cpi")
    if reference.get("range_aliased") is not False or reference.get("range_alias_within_cpi") is not False:
        reasons.append("observer_range_alias_within_cpi")
    if selected is None:
        reasons.append("observer_physical_position_unmatched")
    fd_error = None
    if selected is not None:
        prf = 1/float(config["pulse_interval_s"])
        fd_error = abs((float(selected["doppler_hz"])-float(reference["physical_doppler_hz"])+prf/2) % prf-prf/2)
        if fd_error > frozen["doppler_gate_hz"]:
            reasons.append("observer_wrapped_doppler_inconsistent")
    result=dict(passed=not reasons, failure_reasons=reasons,
                physical_match_position_error_m=matches[0]["position_error_m"] if matches else None,
                candidate_id=selected["candidate_id"] if selected is not None else None,
                wrappedfd_error=fd_error, wrapped_doppler_error_hz=fd_error,
                nearest_candidate_position_error_m=float(errors.min()) if len(errors) else None,
                physical_joint_matched_count=int(observer.get("physical_matched_count", 0)),
                candidate_count=len(detections),
                matched_candidate_periodic_ambiguity=selected.get("angle_periodic_ambiguity") if selected else None,
                interpretation="Post-hoc physical position and wrapped-Doppler consistency, not online observer identity")
    if not frozen.get('required',True):
        result.update(acceptance_required=False,mode='diagnostic_all_frames')
    return result


def mixed_frame(trajectory, frame_index, config, radar, geometry, *, observer_velocities=None,
                observer_policy=None):
    """Formal group/noise first, then complex64 observer addition in memory.

    This is shared by planning qualification and the only stored-IQ producer.
    The group component is never written and no extra noise is drawn for the
    observer. The order matches saving/reloading a complex64 group array first.
    """
    fast, observer, _, acceleration, _, _ = _modules()
    positions = np.asarray(trajectory["observer_positions"], float)
    if observer_velocities is None:
        observer_velocities = np.empty_like(positions)
        observer_velocities[:-1] = np.diff(positions, axis=0)/config["frame_interval_s"]
        observer_velocities[-1] = observer_velocities[-2]
    settings = observer_policy or dict(front_policy="ideal_two_sided", motion_model="exact_constant_velocity_cpi")
    started = time.perf_counter()
    with acceleration.accelerated_generation(fast.generator) as backend:
        group_iq, group_label = fast.frame_signal(trajectory, frame_index, config, radar, geometry)
    group_seconds = time.perf_counter()-started
    if group_iq.dtype != np.complex64:
        raise ValueError("Formal group kernel must commit complex64 before observer addition")
    started = time.perf_counter()
    clean, reference = observer.observer_response(positions[frame_index], observer_velocities[frame_index],
        config["station"]["position_ned_m"], geometry["basis"], config, config["relative_rcs"],
        front_policy=settings["front_policy"], motion_model=settings["motion_model"])
    mixed = np.add(group_iq, clean, dtype=np.complex64)
    if not np.isfinite(mixed).all():
        raise ValueError("Mixed IQ contains nonfinite samples")
    row = copy.deepcopy(group_label)
    for key in ("clean_power", "realized_snr_db", "range_separation", "compute_backend"):
        if key in row:
            component = row.pop(key)
            row["group_component_"+key] = component
            row["source_group_"+key] = component  # legacy analyzer alias; no source IQ file
    row["group_component_noise_rms"] = row["noise_rms"]
    row["group_component_seed_entropy"] = list(row["seed_entropy"])
    group_backend = row.get("source_group_compute_backend", dict(backend=backend["backend"], device=acceleration.compute_device()))
    row.update(observer_reference=reference,
        compute_backend=dict(backend="direct_group_plus_observer_complex64_v2", group=group_backend,
                             observer=dict(backend="numpy_cpu_separable_or_spherical", device="cpu"),
                             addition_dtype="complex64"),
        group_component_storage="in_memory_only", mixed_measured_iq_power=float(np.mean(abs(mixed)**2,dtype=np.float64)),
        group_target_count=len(row["target_ids"]),scatterer_count=len(row["target_ids"])+int(reference["included_in_iq"]),
        range_separation=dict(enabled=False,reason="Group-only qualification retained in source_group_range_separation"))
    if config.get('radar_dataset_policy')=='unconstrained_detection_v1':
        for key in ('group_component_range_separation','source_group_range_separation'):
            if isinstance(row.get(key),dict) and row[key].get('enabled') is False:
                row[key]=dict(row[key],status='not_required',acceptance_required=False)
                row[key].pop('passed',None)
        # Diagnose the actual mixture on every frame. Labels only annotate peak
        # support after the power profile is measured; no detection is changed.
        from range_separation import measured_profile
        from planning_range_fast import diagnose_profile
        diagnostic=dict(config,range_separation=dict(config.get('range_separation',{}),enabled=True))
        profile=measured_profile(mixed,int(diagnostic['range_separation'].get('range_oversampling',4)))
        distances=np.r_[geometry['ranges'][frame_index],reference['range_m']]
        detail=diagnose_profile(profile,distances,diagnostic)
        criterion_met=detail.pop('passed')
        members=len(row['target_ids']);support=detail['peak_support_member_sets']
        row['radar_difficulty']=dict(detail,acceptance_required=False,scope='all_frames',
            criterion_met=criterion_met,source='actual_mixed_iq',
            criterion='two supported peaks with original distance, height and valley thresholds',
            scatterer_support_count=len(distances),group_target_count=len(row['target_ids']),
            group_supported_peak_count=sum(any(index<members for index in indices) for indices in support),
            shared_group_peak_count=sum(sum(index<members for index in indices)>1 for indices in support),
            observer_shared_group_peak_count=sum(members in indices and any(index<members for index in indices) for indices in support),
            spectrum='periodic-Hann range profile; diagnostic only, does not change stored IQ or RVWM rectangular RA/RE',
            support_labels_usage='post-measurement group and observer range support only',
            interpretation='Range-profile description, not target count or full RA/RE identifiability certificate')
        row['range_separation']=dict(enabled=False,required=False,
            reason='Range-peak acceptance disabled; actual mixed profile recorded as radar_difficulty')
    if trajectory.get('target_reference') is not None:
        row['target_position_reference']=trajectory['target_reference']['schema']
    return mixed, row, dict(group_synthesis_and_group_gate_s=group_seconds,
                            observer_synthesis_and_mix_s=time.perf_counter()-started)


def validate_radar_difficulty(label,config):
    """Require complete diagnostic fields only for the explicitly new policy."""
    if config.get('radar_dataset_policy')!='unconstrained_detection_v1':return
    value=label.get('radar_difficulty');members=len(label.get('target_ids',[]))
    if (not isinstance(value,dict) or value.get('acceptance_required') is not False
            or value.get('scope')!='all_frames' or value.get('source')!='actual_mixed_iq'
            or type(value.get('criterion_met')) is not bool or 'passed' in value
            or value.get('group_target_count')!=members or value.get('scatterer_support_count')!=members+1
            or value.get('member_count')!=members+1
            or not isinstance(value.get('failure_reason'),str)):
        raise ValueError('New dataset requires actual all-frame mixed-IQ difficulty diagnostics')
    for key in ('effective_peak_count','height_peak_count','spaced_peak_count','group_supported_peak_count',
                'shared_group_peak_count','observer_shared_group_peak_count'):
        if type(value.get(key)) is not int or value[key]<0:raise ValueError('Invalid radar difficulty '+key)
    if not isinstance(value.get('peak_support_member_sets'),list):raise ValueError('Missing range-peak support diagnostics')


class _SelectedRDSnapshots:
    """Only measured-power-selected RD cells; no reference positions are used."""
    def __init__(self,shape,indices,snapshots):
        self.shape=tuple(shape)
        self.snapshots={tuple(index):snapshot for index,snapshot in zip(indices,snapshots)}

    def __getitem__(self,index):
        return self.snapshots[tuple(map(int,index))]


@lru_cache(maxsize=16)
def _cuda_windows(q,k,device):
    import torch
    _,_,_,_,estimator,_=_modules()
    wr,wt=np.ones(k),np.ones(q)
    return (torch.as_tensor(wr,dtype=torch.float64,device=device),
            torch.as_tensor(wt,dtype=torch.float64,device=device),float(wr.sum()),float(wt.sum()))


def _cuda_transform(iq,instrument,options):
    """Same double-precision windows/centred padding/FFT; sparse CPU transfer."""
    import torch
    _,_,_,acceleration,estimator,_=_modules()
    x=np.asarray(iq)
    if x.ndim!=4 or min(x.shape)<4 or not np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite complex IQ with axes (pulse,subcarrier,y,z), sizes >=4")
    for key in ("carrier_hz","bandwidth_hz","pulse_interval_s"):
        if not np.isfinite(instrument[key]) or instrument[key]<=0:raise ValueError("Invalid "+key)
    requirement=instrument.get("range_separation",{})
    factor=requirement.get("range_oversampling",1) if requirement.get("enabled") else 1
    if type(factor) is not int or not 1<=factor<=8:raise ValueError("Invalid range FFT oversampling")
    q,k,ny,nz=x.shape;nfft=k*factor;device=acceleration.compute_device()
    if not device.startswith('cuda:'):raise RuntimeError("CUDA precheck requires a CUDA worker")
    wr,wt,wr_sum,wt_sum=_cuda_windows(q,k,device)
    with torch.no_grad(),torch.autocast(device_type='cuda',enabled=False):
        signal=torch.as_tensor(x,device=device).to(torch.complex128)
        input_scale=float(signal.abs().amax().item())
        weighted=signal*wr[None,:,None,None]
        if factor>1:
            left=nfft//2-k//2
            weighted=torch.nn.functional.pad(weighted,(0,0,0,0,left,nfft-k-left))
        profiles=torch.fft.ifft(torch.fft.ifftshift(weighted,dim=1),dim=1)*nfft/wr_sum
        rd=torch.fft.fft(profiles*wt[:,None,None,None],dim=0)/wt_sum
        magnitude=rd.abs();rd_scale=float(magnitude.amax().item())
        power=magnitude.square().mean(dim=(2,3)).cpu().numpy()
        if not np.isfinite(power).all():raise RuntimeError("Nonfinite CUDA RD power")
        largest=float(power.max());indices=[]
        if largest>0:
            floor=max(float(np.median(power)),largest*1e-14,np.finfo(float).tiny)
            threshold=max(floor*10**(options['min_snr_db']/10),largest*10**(-options['rd_peak_drop_db']/10))
            indices=estimator.peaks(power,threshold)[:4*options['max_candidates']]
        if indices:
            cells=torch.as_tensor(indices,dtype=torch.long,device=device)
            snapshots=rd[cells[:,0],cells[:,1]].cpu().numpy()
        else:snapshots=np.empty((0,ny,nz),np.complex128)
    # A conservative engineering roundoff envelope, not a universal proof of
    # nonlinear SLSQP equivalence. Every accepted route is independently checked
    # by the original NumPy pipeline, including all frames and original gates.
    error=8192*np.finfo(float).eps*(2+math.log2(q)+math.log2(nfft))*input_scale
    envelope=dict(rd_amplitude_error=float(error),
        rd_power_error=float((2*rd_scale+error)*error+4096*np.finfo(float).eps*largest))
    return _SelectedRDSnapshots((q,nfft,ny,nz),indices,snapshots),power,envelope


def _peak_roundoff_boundary(power,threshold,power_error,threshold_error):
    """Guard peak presence, neighbour ties and threshold membership."""
    finite=np.isfinite(power);near=finite&(power>=threshold-threshold_error-power_error)
    if np.any(near&(np.abs(power-threshold)<=threshold_error+power_error)):return True
    maximum=np.full(power.shape,-np.inf)
    neighbours=[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            if a or b:
                neighbour=np.roll(power,(a,b),axis=(0,1));neighbours.append(neighbour)
                maximum=np.maximum(maximum,neighbour)
    possible=near&(power>=maximum-2*power_error)
    for neighbour in neighbours:
        valid=possible&np.isfinite(neighbour)
        if np.any(np.abs(power[valid]-neighbour[valid])<=2*power_error):return True
    return False


def _cuda_failure_guard(rd,power,envelope,instrument,options,detections,evaluation,policy):
    """Request original CPU recomputation; never change candidates or gates.

    Reference geometry appears only in the existing post-hoc gate evaluation.
    FFT cells, angular searches and detector settings remain IQ-only.
    """
    _,_,_,_,estimator,_=_modules()
    reasons=[];largest=float(power.max());error=envelope['rd_power_error']
    floor=max(float(np.median(power)),largest*1e-14,np.finfo(float).tiny)
    snr=10**(options['min_snr_db']/10);drop=10**(-options['rd_peak_drop_db']/10)
    threshold=max(floor*snr,largest*drop)
    if _peak_roundoff_boundary(power,threshold,error,error*max(snr,drop)):
        reasons.append('rd_peak_or_threshold_roundoff_boundary')
    _,_,ny,nz=rd.shape;my=ny*options['spatial_oversampling'];mz=nz*options['spatial_oversampling']
    uy,uz=np.fft.fftfreq(my,d=.5),np.fft.fftfreq(mz,d=.5)
    valid=uy[:,None]**2+uz[None,:]**2<1-1e-6
    window=np.ones((ny,nz));energy=float(np.sum(window**2)/window.sum()**2)
    angle_drop=10**(-options['angle_peak_drop_db']/10)
    for snapshot in rd.snapshots.values():
        beam=np.fft.fft2(snapshot*window,s=(my,mz))/window.sum()
        angular=np.where(valid,np.abs(beam)**2,-np.inf);top=float(angular.max())
        amplitude_error=envelope['rd_amplitude_error']
        angular_error=(2*math.sqrt(max(top,0.))+amplitude_error)*amplitude_error
        angular_error+=4096*np.finfo(float).eps*max(top,0.)
        angular_threshold=max(floor*energy*snr,top*angle_drop)
        threshold_error=max(error*energy*snr,angular_error*angle_drop)
        if _peak_roundoff_boundary(angular,angular_threshold,angular_error,threshold_error):
            reasons.append('angular_peak_or_threshold_roundoff_boundary');break
    for detection in detections:
        if not detection.get('angle_refined',False):reasons.append('angular_refinement_not_converged')
        if detection.get('angle_boundary_constrained'):reasons.append('angular_endfire_constraint_boundary')
        residual=detection.get('spatial_residual_fraction',0.)
        if any(abs(residual-alt.get('spatial_residual_fraction',0.))<=1e-7
               for alt in detection.get('periodic_nms_alternatives',[])):
            reasons.append('periodic_representative_residual_tie')
    nearest=evaluation.get('nearest_candidate_position_error_m')
    if nearest is not None and abs(nearest-policy['position_gate_m'])<=.25:
        reasons.append('posthoc_physical_position_gate_boundary')
    fd=evaluation.get('wrapped_doppler_error_hz')
    if fd is not None and abs(fd-policy['doppler_gate_hz'])<=1e-4:
        reasons.append('posthoc_wrapped_doppler_gate_boundary')
    return sorted(set(reasons))


def _evaluate_observer_fft_pass(trajectory, config, station=None, *, frame_indices=None,
                          early_exit=True, return_detections=False, policy=None,cuda_precheck=False):
    """Generate formal fixed-seed mixtures and qualify every trajectory frame.

    ``frame_indices`` is a risk-priority order only. All remaining frames are
    automatically appended. Extra false candidates are not themselves a hard
    failure, and observer truth never enters transform/detect.
    """
    started = time.perf_counter()
    frozen = policy_from_config(config, override=policy)
    if frozen is None:
        return dict(version=VERSION, passed=False, status="disabled", policy=None,
                    frames_checked=0, all_frames_checked=False, frame_results=[])
    imported = time.perf_counter()
    fast, observer, RadarConfig, acceleration, estimator, _ = _modules()
    timings = dict(import_initialization_s=time.perf_counter()-imported, geometry_s=0.,
                   backend_initialization_s=0.,
                   group_synthesis_and_group_gate_s=0., observer_synthesis_and_mix_s=0.,
                   fft_detect_s=0., posthoc_s=0.,cuda_precheck_fft_detect_s=0.,
                   cpu_fallback_fft_detect_s=0.,cpu_reference_fft_detect_s=0.,cuda_guard_s=0.)
    executions=dict(cuda_transform_attempts=0,cuda_transform_frames=0,cpu_transform_frames=0,
                    cuda_snapshot_detect_frames=0,cpu_reference_detect_frames=0,cpu_fallback_frames=0)
    value = _trajectory(trajectory, fast)
    per = _configuration(config, value, station)
    count = len(value["positions"])
    priority = [] if frame_indices is None else list(frame_indices)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not 0 <= i < count for i in priority):
        raise ValueError("Risk-priority frame index outside the complete trajectory")
    order = list(dict.fromkeys(map(int, priority)))
    order.extend(i for i in range(count) if i not in set(order))
    report = dict(version=VERSION, passed=False, status="running", policy=frozen,
                  source_provenance=source_provenance(value.get('target_reference')), episode=value["name"], frame_count=count,
                  noise_policy="original group/frame seed and group noise only; observer clean addition; no rescaling",
                  frame_interval_s=float(per["frame_interval_s"]), frame_results=[],
                  checked_frame_indices=[], frames_checked=0, all_frames_checked=False,
                  failed_frames=[], failure_reasons=[], worst_frame=None, worst_frame_idx=None,
                  detection_backend=CUDA_PRECHECK_BACKEND if cuda_precheck else "numpy_cpu_fft_bartlett",
                  execution_counts=executions,cuda_fallback_reason_counts={},plotting_invoked=False)
    if value.get('target_reference') is not None:report['target_reference']=copy.deepcopy(value['target_reference'])
    geometry_start = time.perf_counter()
    radar = RadarConfig(per["carrier_hz"], per["bandwidth_hz"], per["pulse_interval_s"])
    try:
        geo = fast.geometry(value, per, radar)
    except ValueError as error:
        timings["geometry_s"] = time.perf_counter()-geometry_start
        report.update(status="failed", failure_reasons=["group_geometry_failed"], error=str(error))
        return _finish(report, timings, started)
    observer_positions = value["observer_positions"]
    velocities = np.empty_like(observer_positions)
    velocities[:-1] = np.diff(observer_positions, axis=0)/per["frame_interval_s"]
    velocities[-1] = velocities[-2]
    station_position = np.asarray(per["station"]["position_ned_m"], float)
    times = np.arange(per["iq_shape"][0])*per["pulse_interval_s"]
    local = (observer_positions[:, None]+velocities[:, None]*times[None, :, None]-station_position) @ geo["basis"]
    ranges = np.linalg.norm(local, axis=-1)
    legal = np.all((local[..., 0] > 0) & (ranges > 1e-6) & (ranges < geo["range_limit"]), axis=1)
    timings["geometry_s"] = time.perf_counter()-geometry_start
    backend_started = time.perf_counter()
    report["group_generation_backend"] = acceleration.compute_device_manifest()
    timings["backend_initialization_s"] = time.perf_counter()-backend_started
    if not legal.all():
        bad = np.flatnonzero(~legal).tolist()
        report.update(status="failed", failed_frames=bad,
                      failure_reasons=["observer_whole_cpi_forward_or_range_failed"],
                      worst_frame_idx=bad[0])
        return _finish(report, timings, started)
    for index in order:
        result = dict(frame_idx=index)
        synthesis_start = time.perf_counter()
        try:
            mixed, label, generation_time = mixed_frame(value,index,per,radar,geo,
                observer_velocities=velocities,observer_policy=frozen)
            for key, seconds in generation_time.items():timings[key] += seconds
        except ValueError as error:
            timings["group_synthesis_and_group_gate_s"] += time.perf_counter()-synthesis_start
            result.update(passed=False, failure_reasons=["formal_signal_generation_failed"], error=str(error))
        else:
            reference = label['observer_reference']
            detect_start = time.perf_counter()
            fallback=[];gpu_completed=False
            if cuda_precheck:
                executions['cuda_transform_attempts']+=1
                try:
                    rd,power,envelope=_cuda_transform(mixed,per,frozen['processing_options'])
                    executions['cuda_transform_frames']+=1
                    detections,diagnostics=estimator.detect(rd,power,per,frozen['processing_options'])
                    executions['cuda_snapshot_detect_frames']+=1;gpu_completed=True
                except (ImportError,RuntimeError,KeyError) as error:
                    fallback=['cuda_precheck_unavailable_or_incomplete']
                    result['cuda_precheck_error']=type(error).__name__+': '+str(error)[:240]
                elapsed=time.perf_counter()-detect_start
                timings['cuda_precheck_fft_detect_s']+=elapsed;timings['fft_detect_s']+=elapsed
            else:
                rd,power=estimator.transform(mixed,per);executions['cpu_transform_frames']+=1
                detections,diagnostics=estimator.detect(rd,power,per,frozen['processing_options'])
                executions['cpu_reference_detect_frames']+=1
                elapsed=time.perf_counter()-detect_start
                timings['cpu_reference_fft_detect_s']+=elapsed;timings['fft_detect_s']+=elapsed
            posthoc_start = time.perf_counter()
            if not cuda_precheck or gpu_completed:
                detections=estimator.to_world(detections,station_position,geo['basis'])
                result.update(evaluate_detections(detections,label,per,frozen))
            timings["posthoc_s"] += time.perf_counter()-posthoc_start
            if cuda_precheck and gpu_completed and not result['passed']:
                guard_start=time.perf_counter()
                fallback=_cuda_failure_guard(rd,power,envelope,per,frozen['processing_options'],detections,result,frozen)
                timings['cuda_guard_s']+=time.perf_counter()-guard_start
            if fallback:
                detect_start=time.perf_counter()
                rd,power=estimator.transform(mixed,per);executions['cpu_transform_frames']+=1
                detections,diagnostics=estimator.detect(rd,power,per,frozen['processing_options'])
                executions['cpu_reference_detect_frames']+=1;executions['cpu_fallback_frames']+=1
                elapsed=time.perf_counter()-detect_start
                timings['cpu_fallback_fft_detect_s']+=elapsed;timings['fft_detect_s']+=elapsed
                posthoc_start=time.perf_counter()
                detections=estimator.to_world(detections,station_position,geo['basis'])
                result.update(evaluate_detections(detections,label,per,frozen))
                timings['posthoc_s']+=time.perf_counter()-posthoc_start
                result['cuda_fallback_reasons']=fallback
                for reason in fallback:
                    report['cuda_fallback_reason_counts'][reason]=report['cuda_fallback_reason_counts'].get(reason,0)+1
            result['detection_execution']=('numpy_cpu_same_iq_fallback' if fallback else
                CUDA_PRECHECK_BACKEND if cuda_precheck else 'numpy_cpu_fft_bartlett')
            result.update(seed_entropy=label["seed_entropy"], noise_rms=label["noise_rms"],
                          observer_clean_power=reference["clean_power"], group_clean_power=label["source_group_clean_power"])
            if return_detections:
                result.update(detections=detections, detector_diagnostics=diagnostics)
            del rd, power, mixed
        report["frame_results"].append(result)
        report["checked_frame_indices"].append(index)
        if not result["passed"]:
            report["failed_frames"].append(index)
            if early_exit:
                break
    report["frames_checked"] = len(report["frame_results"])
    report["all_frames_checked"] = report["frames_checked"] == count
    report["failure_reasons"] = sorted({reason for row in report["frame_results"] for reason in row["failure_reasons"]})
    def severity(row):
        error = row.get("physical_match_position_error_m")
        if error is None:
            error = row.get("nearest_candidate_position_error_m")
        return (not row["passed"], float("inf") if error is None else error)
    worst = max(report["frame_results"], key=severity) if report["frame_results"] else None
    report.update(worst_frame=copy.deepcopy(worst), worst_frame_idx=worst["frame_idx"] if worst else None,
                  passed=report["all_frames_checked"] and not report["failed_frames"])
    report["status"] = "passed" if report["passed"] else "failed"
    return _finish(report, timings, started)


def evaluate_observer_fft(trajectory,config,station=None,*,frame_indices=None,
                         early_exit=True,return_detections=False,policy=None):
    """CUDA rejection precheck, followed by original full-frame CPU acceptance.

    Failed prechecks are search heuristics with conservative same-IQ numerical
    fallbacks. They are not claims of an independently CPU-proven infeasible
    station. Only the original NumPy detector can issue an accepted certificate.
    No labels enter either transform, RD-cell selection or angular detection.
    """
    started=time.perf_counter()
    if policy_from_config(config,override=policy) is None:
        return _evaluate_observer_fft_pass(trajectory,config,station,frame_indices=frame_indices,
            early_exit=early_exit,return_detections=return_detections,policy=policy)
    _,_,_,acceleration,_,_=_modules()
    arguments=dict(frame_indices=frame_indices,early_exit=early_exit,
                   return_detections=return_detections,policy=policy)
    if not acceleration.compute_device().startswith('cuda:'):
        return _evaluate_observer_fft_pass(trajectory,config,station,**arguments)
    precheck=_evaluate_observer_fft_pass(trajectory,config,station,cuda_precheck=True,**arguments)
    summary={key:copy.deepcopy(precheck.get(key)) for key in
        ('status','passed','frames_checked','all_frames_checked','failed_frames',
         'execution_counts','runtime_s','cuda_fallback_reason_counts')}
    summary.update(backend=CUDA_PRECHECK_BACKEND,
        group_generation_backend=copy.deepcopy(precheck.get('group_generation_backend')),
        interpretation='Numerical CUDA screening; no accepted certificate without original NumPy all-frame verification')
    if not precheck['passed']:
        precheck.update(cuda_precheck=summary,
            reference_verification=dict(performed=False,backend='numpy_cpu_fft_bartlett',
                all_frames_checked=False,passed=False,
                same_iq_fallback_frames=precheck.get('execution_counts',{}).get('cpu_fallback_frames',0)))
        precheck['runtime_s']['total_s']=time.perf_counter()-started
        return precheck
    counts=precheck['execution_counts']
    if counts['cpu_fallback_frames']==precheck['frame_count']:
        # All frames already ran the original detector on their actual mixed IQ.
        precheck.update(detection_backend='numpy_cpu_fft_bartlett',cuda_precheck=summary,
            reference_verification=dict(performed=True,backend='numpy_cpu_fft_bartlett',
                all_frames_checked=True,frames_checked=precheck['frames_checked'],passed=True,
                source='original NumPy same-IQ fallback on every frame'))
        precheck['runtime_s']['total_s']=time.perf_counter()-started
        return precheck
    reference=_evaluate_observer_fft_pass(trajectory,config,station,**arguments)
    reference_runtime=copy.deepcopy(reference['runtime_s'])
    reference['runtime_s']={key:precheck['runtime_s'].get(key,0.)+reference_runtime.get(key,0.)
                            for key in set(precheck['runtime_s'])|set(reference_runtime)}
    reference['runtime_s'].update(cuda_precheck_total_s=precheck['runtime_s']['total_s'],
        numpy_reference_total_s=reference_runtime['total_s'],total_s=time.perf_counter()-started)
    reference['execution_counts']={key:counts.get(key,0)+reference['execution_counts'].get(key,0)
                                   for key in set(counts)|set(reference['execution_counts'])}
    reference['executed_transform_frames']=sum(reference['execution_counts'].get(key,0)
        for key in ('cuda_transform_frames','cpu_transform_frames'))
    reference['executed_detect_frames']=sum(reference['execution_counts'].get(key,0)
        for key in ('cuda_snapshot_detect_frames','cpu_reference_detect_frames'))
    reference.update(cuda_precheck=summary,
        cuda_fallback_reason_counts=copy.deepcopy(precheck['cuda_fallback_reason_counts']),
        reference_verification=dict(performed=True,backend='numpy_cpu_fft_bartlett',
            all_frames_checked=reference['all_frames_checked'],frames_checked=reference['frames_checked'],
            passed=reference['passed'],source='original NumPy full-trajectory fixed-seed replay'))
    return reference


def _finish(report, timings, started):
    timings["synthesis_s"] = timings["group_synthesis_and_group_gate_s"]+timings["observer_synthesis_and_mix_s"]
    timings["total_s"] = time.perf_counter()-started
    report["runtime_s"] = timings
    report['executed_transform_frames']=sum(report.get('execution_counts',{}).get(key,0)
        for key in ('cuda_transform_frames','cpu_transform_frames'))
    report['executed_detect_frames']=sum(report.get('execution_counts',{}).get(key,0)
        for key in ('cuda_snapshot_detect_frames','cpu_reference_detect_frames'))
    report["reason_counts"] = dict(Counter(reason for row in report.get("frame_results", []) for reason in row["failure_reasons"]))
    return report
