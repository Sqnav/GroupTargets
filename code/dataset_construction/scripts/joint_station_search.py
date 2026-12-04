"""Bounded ground-aware station search with independent signal acceptance.

Finite domain samples and adaptive stops are search heuristics, never proofs of
infeasibility. Full-trajectory physical checks and the configured spectral window
decide acceptance, including independent prediction and seeded noisy-IQ gates.
"""
import copy
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np

from generate_echoes import resolve_station, geometry, episode_config
from range_separation import C, policy
from planning_range_fast import PlanningRangeScreen,audit,summarize_rows
from echo_acceleration import compute_device,compute_device_manifest
from generate_echoes_fast import resolve_config,frame_signal,range_validation_frame_count
from station_ground import StationGround,get_ground_surface
from plan_validation import observer_detectability_policy,observer_detectability_metrics,observer_risk_frames,motion_parameters

SEARCH_PROFILE_PATH = Path(__file__).resolve().parents[1] / 'configs/planning_search.json'
_INT_RULES = dict(local_seed_count=(1,64),candidate_pool_min=(1,10000),candidate_pool_max=(1,20000),
    coarse_grid_side=(2,64),headings_per_site=(1,5),quick_wave_size=(1,256),
    global_far_limit=(1,10000),global_near_limit=(1,10000),full_audits_per_wave=(1,64),
    noisy_candidate_budget=(1,16),station_route_attempts=(1,100000),station_routes_per_site=(1,64),
    relative_scan_candidates=(8,512),relative_layout_seeds=(1,64),local_route_trials=(0,32),
    geometry_shortlist_size=(1,256),geometry_exploration_sites=(1,64),geometry_local_limit=(0,300))
_FLOAT_RULES = dict(top_ranked_fraction=(0.,1.),local_heading_max_deg=(0.,180.),
    candidate_pool_factor=(0.,16.),legacy_ring_fraction=(0.,.5),site_diversity_m=(0.,200.),
    near_failed_fraction=(0.,1.),near_valley_margin_db=(-100.,0.),far_valley_margin_db=(-100.,0.),
    geometry_min_separation=(0.,4.))
_GEOMETRY_DEFAULTS=dict(geometry_shortlist_size=96,geometry_exploration_sites=24,
                        geometry_local_limit=96,geometry_min_separation=.5)


def load_search_profile(path=SEARCH_PROFILE_PATH):
    profile=json.loads(Path(path).read_text())
    # New search-only defaults are source-versioned. Existing rebuilds retain
    # their original configuration bytes and archived instrument contract.
    if isinstance(profile,dict):profile={**_GEOMETRY_DEFAULTS,**profile}
    if not isinstance(profile,dict) or set(profile)!=set(_INT_RULES)|set(_FLOAT_RULES)|{'local_position_scales_m'}:
        raise ValueError('planning_search.json must contain exactly the documented search keys')
    for key,(low,high) in _INT_RULES.items():
        if type(profile[key]) is not int or not low<=profile[key]<=high:
            raise ValueError('Invalid planning search '+key)
    for key,(low,high) in _FLOAT_RULES.items():
        value=profile[key]
        if type(value) not in (int,float) or not np.isfinite(value) or not low<=value<=high:
            raise ValueError('Invalid planning search '+key)
    values=profile['local_position_scales_m']
    if not isinstance(values,list) or not values or any(type(v) not in (int,float) or not np.isfinite(v) or v<=0 for v in values):
        raise ValueError('Invalid planning search local_position_scales_m')
    if profile['candidate_pool_min']>profile['candidate_pool_max'] or profile['global_far_limit']>profile['global_near_limit']:
        raise ValueError('Inconsistent planning search bounds')
    return profile


SEARCH_PROFILE=load_search_profile()
SEARCH_STRATEGY_REVISION='geometry_shortlist_bounded_scenarios_v24_'+hashlib.sha256(
    json.dumps(SEARCH_PROFILE,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]
STATION_STATE_VERSION='random_station_routes_state_v2'
OBSERVER_MIXED_STATIONS_PER_ROUTE=8
SPECTRAL_FRAME_CACHE_MAX_ROWS=2048
CUDA_QUICK_BATCH_MAX_FRAMES=128
GEOMETRY_SCORE_CACHE_MAX_SITES=2048


def validate_fixed_station_planning(config,name=None):
    """Reject removed segmented planning; disabled legacy configs remain readable.

    Archived schedules are decoded by station_ground and the data adapters.
    They must never enter a new station search or silently use their first site.
    """
    legacy=config.get('station_handover',{})
    if not isinstance(legacy,dict) or type(legacy.get('enabled',False)) is not bool:
        raise ValueError('Invalid legacy station_handover configuration')
    if legacy.get('enabled',False):
        raise ValueError('Segmented station planning has been removed; use one fixed station per episode')
    station=dict(config.get('station_defaults',{}),**config.get('stations',{}).get(name,{}))
    if station.get('handover') is not None:
        raise ValueError('Frozen multi-station schedules cannot be used for new planning')


def station_sampling_policy(config):
    """Optional frozen scene-design domain; never a peak/detectability test."""
    value=config.get('station_sampling_policy')
    if value is None:return None
    value=copy.deepcopy(value)
    if not isinstance(value,dict) or value.get('version')!='balanced_relative_geometry_v1':
        raise ValueError('Unknown station sampling policy')
    for key,low,high in (('group_center_range_m',0.,600.),('group_center_azimuth_deg',-85.,85.)):
        bounds=value.get(key)
        if (not isinstance(bounds,list) or len(bounds)!=2 or not np.isfinite(bounds).all()
                or not low<=bounds[0]<bounds[1]<=high):raise ValueError('Invalid '+key)
    for key,bounds in (('range_bins_m',value['group_center_range_m']),
                       ('off_axis_bins_deg',value['group_center_azimuth_deg']),
                       ('camera_station_angle_bins_deg',[0.,180.])):
        bins=value.get(key)
        if (not isinstance(bins,list) or len(bins)!=3 or any(not isinstance(v,list) or len(v)!=2
                or not np.isfinite(v).all() or v[0]>=v[1] for v in bins)
                or bins[0][0]!=bounds[0] or bins[-1][1]!=bounds[1]
                or any(a[1]!=b[0] for a,b in zip(bins,bins[1:]))):raise ValueError('Invalid '+key)
    if (value.get('frame_scope')!='all_saved_frame_centers' or value.get('stratum_scope')!='first_frame'
            or value.get('view_angle_reference')!='group_center_to_camera_and_station'
            or value.get('all_scatterer_azimuth_limit_deg')!=85.):
        raise ValueError('Unknown station geometry scope/reference')
    return value


def _sampling_assignment(trajectory):
    supplied=trajectory.get('sampling_assignment')
    if supplied is None:
        number=int(trajectory.get('number',0))
        return dict(range_bin=number%3,view_bin=(number//3)%3,off_axis_bin=(number//9)%3,
            source='standalone_episode_number_strata')
    if any(type(supplied.get(k)) is not int or not 0<=supplied[k]<3 for k in ('range_bin','view_bin','off_axis_bin')):
        raise ValueError('Invalid frozen station stratum assignment')
    return {**{k:supplied[k] for k in ('range_bin','view_bin','off_axis_bin')},'source':'frozen_scene_slot'}


def station_sampling_metrics(trajectory,station,settings):
    """Measure actual geometry in NED; labels are used only to design/audit data."""
    settings=station_sampling_policy(dict(station_sampling_policy=settings))
    if settings is None:return None
    group=np.asarray(trajectory['positions'],float);camera=np.asarray(trajectory.get('camera_positions'),float)
    observer=np.asarray(trajectory.get('observer_positions'),float);site=np.asarray(station['position_ned_m'],float)
    if (group.ndim!=3 or min(group.shape[:2],default=0)<1 or group.shape[-1]!=3 or camera.shape!=(len(group),3)
            or observer.shape!=camera.shape or not np.isfinite(group).all()
            or not np.isfinite(camera).all() or not np.isfinite(observer).all() or site.shape!=(3,)
            or not np.isfinite(site).all() or not np.isfinite(float(station['heading_deg']))):
        raise ValueError('Station scene design requires complete group, camera and observer positions')
    centers=group.mean(1);to_group=centers-site;ranges=np.linalg.norm(to_group,axis=-1)
    az=(np.degrees(np.arctan2(to_group[:,1],to_group[:,0]))-float(station['heading_deg'])+180)%360-180
    from_camera=camera-centers;from_station=site-centers
    denominator=np.linalg.norm(from_camera,axis=-1)*ranges
    if np.any(denominator<=0):raise ValueError('Undefined camera/station intersection angle')
    views=np.degrees(np.arccos(np.clip(np.sum(from_camera*from_station,axis=-1)/denominator,-1.,1.)))
    assignment=_sampling_assignment(trajectory)
    failures=[]
    def outside(values,bounds):return (values<bounds[0]-1e-7)|(values>bounds[1]+1e-7)
    invalid=outside(ranges,settings['group_center_range_m'])|outside(az,settings['group_center_azimuth_deg'])
    if outside(ranges,settings['group_center_range_m']).any():failures.append('group_center_range_domain')
    if outside(az,settings['group_center_azimuth_deg']).any():failures.append('group_center_off_axis_domain')
    for key,values,bins in (('range_bin',ranges,'range_bins_m'),('view_bin',views,'camera_station_angle_bins_deg'),
                            ('off_axis_bin',az,'off_axis_bins_deg')):
        if outside(values[:1],settings[bins][assignment[key]]).any():
            failures.append('first_frame_'+key);invalid[0]=True
    objects=np.concatenate([group,observer[:,None]],axis=1)-site
    object_az=(np.degrees(np.arctan2(objects[...,1],objects[...,0]))-float(station['heading_deg'])+180)%360-180
    if np.any(np.abs(object_az)>settings['all_scatterer_azimuth_limit_deg']+1e-7):
        failures.append('scatterer_outside_model_azimuth_support');invalid|=np.any(np.abs(object_az)>85.+1e-7,axis=1)
    return dict(version=settings['version'],passed=not failures,failed_frames=np.flatnonzero(invalid).tolist(),
        failure_reasons=failures,policy=settings,assignment=assignment,
        group_center_range_m=ranges.tolist(),group_center_azimuth_deg=az.tolist(),camera_station_angle_deg=views.tolist(),
        first_frame=dict(range_m=float(ranges[0]),azimuth_deg=float(az[0]),camera_station_angle_deg=float(views[0])),
        interpretation='Scene geometry coverage only; no observer detection or group ambiguity requirement')


def _balanced_geometry_candidates(trajectory,config,station,radar,rng,budget,ground):
    settings=station_sampling_policy(config);assignment=_sampling_assignment(trajectory)
    centers=np.asarray(trajectory['positions'],float).mean(1)
    camera=np.asarray(trajectory.get('camera_positions'),float)
    if camera.shape!=centers.shape:raise ValueError('Balanced station sampling needs camera optical-center positions')
    center=centers[0];bearing=math.atan2(*(camera[0,:2]-center[:2])[::-1])
    count=min(SEARCH_PROFILE['candidate_pool_max'],max(SEARCH_PROFILE['candidate_pool_min'],budget*8))
    rb=settings['range_bins_m'][assignment['range_bin']]
    vb=settings['camera_station_angle_bins_deg'][assignment['view_bin']]
    ab=settings['off_axis_bins_deg'][assignment['off_axis_bin']]
    rows=[];stats=dict(method='balanced_relative_geometry_v1',assignment=assignment,policy=settings,
        generated_xy=0,ground_rejected=0,geometry_rejected=0,legal_sites=0)
    for _ in range(count):
        radius=float(rng.uniform(*rb));angle=bearing+math.radians(float(rng.uniform(*vb)))*(-1. if rng.integers(2)==0 else 1.)
        xy=center[:2]+radius*np.array([math.cos(angle),math.sin(angle)])
        stats['generated_xy']+=1
        try:position=ground.position(xy)
        except ValueError:stats['ground_rejected']+=1;continue
        heading=math.degrees(math.atan2(center[1]-xy[1],center[0]-xy[0]))-float(rng.uniform(*ab))
        proposed=dict(station,**position,heading_deg=heading%360,
            placement='fixed ground AGL10; balanced first-frame range/view/off-axis strata',
            station_sampling_policy=copy.deepcopy(settings))
        measured=station_sampling_metrics(trajectory,proposed,settings)
        if not measured['passed']:stats['geometry_rejected']+=1;continue
        stats['legal_sites']+=1
        proposed['station_sampling']=measured;rows.append((0.,proposed))
    return _diverse_order(rows,budget,rng),len(rows),stats


def planning_backend_manifest():
    """Identify the executing device and kernel, not just a requested GPU mask."""
    import scipy
    manifest=copy.deepcopy(compute_device_manifest())
    cuda=manifest['device'].startswith('cuda:')
    implementation='torch_cuda_complex128_fft_gram_v1' if cuda else 'numpy_complex128_reference_guarded_v1'
    manifest.update(backend=implementation,implementation=implementation,dtype='complex128',
                    numpy_version=np.__version__,scipy_version=scipy.__version__,
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    acceptance='original_cpu_qualify_and_ambiguity_fallback')
    return manifest


def _planning_backend_contract(manifest):
    # Bind the physical GPU UUID and numerical implementation, while allowing
    # that same GPU to acquire another host ordinal after device enumeration.
    identity=copy.deepcopy(manifest)
    identity['device_kind']='cuda' if identity['device'].startswith('cuda:') else 'cpu'
    if identity['device_kind']=='cuda':
        uuid=identity.get('gpu_uuid') or identity.get('physical_gpu_uuid')
        if not uuid:raise ValueError('CUDA planning checkpoints require a physical GPU UUID')
        identity['gpu_uuid']=str(uuid).removeprefix('GPU-')
    for key in ('device','cuda_visible_devices','physical_gpu_index','physical_gpu_uuid'):
        identity.pop(key,None)
    return identity


class CUDAPlanningRangeScreen(PlanningRangeScreen):
    """Compute complex spectra on CUDA; retain the original CPU quality gate.

    The inherited audit evaluates the unchanged ambiguity detector, recomputes
    boundary cases with the original predictor, and uses the original qualifier.
    The expanded numerical envelope accounts for CUDA phase/exponential rounding;
    it only requests more CPU fallbacks and never relaxes a physical threshold.
    """
    def __init__(self,config,radar):
        super().__init__(config,radar)
        import torch
        self.torch=torch;self.device=torch.device(compute_device())
        if self.device.type!='cuda':raise ValueError('CUDA spectrum screen requires an explicit CUDA device')
        self.backend_manifest=planning_backend_manifest()
        self.gpu_profile_calls=0;self.gpu_profile_frames=0
        self.gpu_f=torch.as_tensor(self.f,dtype=torch.float64,device=self.device)
        self.gpu_wr=torch.as_tensor(self.wr,dtype=torch.float64,device=self.device)
        self.gpu_wt=torch.as_tensor(self.wt,dtype=torch.float64,device=self.device)
        self.gpu_pulses=torch.as_tensor(self.pulse_indices,dtype=torch.float64,device=self.device)
        self.gpu_array_indices={n:torch.as_tensor(value,dtype=torch.float64,device=self.device)
                                for n,value in self.array_indices.items()}

    def profiles(self,geo):
        torch=self.torch;config=self.config;radar=self.radar
        with torch.no_grad(),torch.autocast(device_type='cuda',enabled=False):
            r=torch.as_tensor(np.asarray(geo['ranges']),dtype=torch.float64,device=self.device)
            v=torch.as_tensor(np.asarray(geo['radial']),dtype=torch.float64,device=self.device)
            local=torch.as_tensor(np.asarray(geo['local']),dtype=torch.float64,device=self.device)
            direction=local/r[...,None]
            amp=((config['reference_range_m']/r)**2*math.sqrt(config['relative_rcs'])
                 *torch.exp(-4j*math.pi*r/radar.wavelength))
            response=torch.fft.ifft(torch.exp(-4j*math.pi*r[...,None]*self.gpu_f/C)*self.gpu_wr,
                n=self.nfft,dim=-1)*self.nfft/self.gpu_wr.sum()
            delta_v=v[:,:,None]-v[:,None,:]
            gram=torch.sum(torch.exp(-4j*math.pi*delta_v[...,None]*self.gpu_pulses
                *radar.pulse_interval_s/radar.wavelength)*self.gpu_wt,dim=-1)/self.gpu_wt.sum()
            for axis,n in ((1,self.ny),(2,self.nz)):
                delta=direction[:,:,None,axis]-direction[:,None,:,axis]
                gram*=torch.mean(torch.exp(1j*math.pi*delta[...,None]*self.gpu_array_indices[n]),dim=-1)
            gram*=amp[:,:,None]*amp[:,None,:].conj()
            power=torch.sum(torch.matmul(gram.transpose(1,2),response)*response.conj(),dim=1).real
            n=r.shape[1];eps=np.finfo(float).eps
            magnitude=n*n*torch.amax(torch.abs(gram),dim=(1,2))*torch.amax(torch.abs(response),dim=(1,2))**2
            phase_scale=(4*math.pi*torch.amax(torch.abs(r),dim=1)/radar.wavelength+
                8*math.pi*torch.amax(torch.abs(v),dim=1)*(self.q-1)*radar.pulse_interval_s/radar.wavelength+
                4*math.pi*torch.amax(torch.abs(r),dim=1)*config['bandwidth_hz']/C+
                2*math.pi*max(self.ny,self.nz))
            uncertainty=eps*(4096+128*phase_scale)*magnitude
            # CPU transfer synchronizes the actual GPU kernels before auditing.
            result=torch.clamp_min(power,0.).cpu().numpy()
            error=uncertainty.cpu().numpy()
        self.gpu_profile_calls+=1;self.gpu_profile_frames+=len(result)
        return result,error

    def statistics(self):
        result=super().statistics()
        result.update(backend='torch_cuda_complex128_fft_gram_with_cpu_boundary_fallback',
            device=str(self.device),gpu_profile_calls=self.gpu_profile_calls,
            gpu_profile_frames=self.gpu_profile_frames,backend_manifest=copy.deepcopy(self.backend_manifest))
        return result


def _planning_screen(config,radar):
    return (CUDAPlanningRangeScreen(config,radar) if compute_device().startswith('cuda:') else
            PlanningRangeScreen(config,radar))


def _screen_counter_fields(screen):
    return ('calls','frames','fallback_frames')+(
        ('gpu_profile_calls','gpu_profile_frames') if isinstance(screen,CUDAPlanningRangeScreen) else ())


def _observer_required(config):
    settings=observer_detectability_policy(config)
    return settings is not None and settings.get('required',True)


def _search_policy(trajectory,config):
    p=copy.deepcopy(policy(config))
    if p is None:
        copied=copy.deepcopy(config)
        copied['range_separation']=dict(config.get('range_separation') or {},enabled=True)
        p=policy(copied)
    return p


class StationSearchExhausted(RuntimeError):
    def __init__(self,report):
        self.report=report
        super().__init__('No fixed-station sensing schedule passed every required frame within joint search budget; '
            f"reason={report.get('failure_reason')}; best failing frames={report.get('failed_frames')}")


REFERENCE_PRIOR_REVISION='preserved_capture_reference_priors_v1'


def _reference_prior_context(trajectory,original_station,report):
    raw=trajectory.get('reference_center_offset_ned')
    cached=trajectory.get('reference_prior_completed')
    if raw is None:
        if cached is not None:raise ValueError('A completed reference prior requires its frozen centre offset')
        return None
    delta=np.asarray(raw)
    if delta.shape!=(3,) or delta.dtype.kind not in 'fiu' or not np.isfinite(delta).all():
        raise ValueError('Reference prior offset must contain three finite numeric NED metres')
    delta=delta.astype(float)
    source=trajectory.get('reference_prior_source_sha256')
    if (not isinstance(source,dict) or set(source)!={'config','metadata','frames'} or any(
            not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in source.values())):
        raise ValueError('Reference priors require complete frozen capture source SHA256 identities')
    inputs=dict(revision=REFERENCE_PRIOR_REVISION,delta_ned_m=delta.tolist(),source_sha256=copy.deepcopy(source),
        positions_sha256=report['positions_sha256'],observer_positions_sha256=report['observer_positions_sha256'],
        rf_instrument_sha256=report['rf_instrument_sha256'],target_reference=copy.deepcopy(report['target_reference']),
        original_station=copy.deepcopy(original_station))
    sha=hashlib.sha256(json.dumps(inputs,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    result=dict(revision=REFERENCE_PRIOR_REVISION,inputs=inputs,input_sha256=sha,source_sha256=copy.deepcopy(source),
        completed=False,passed=False,reused=False,checked_candidates=[],mixed_candidates_tested=0,mixed_candidate_limit=2)
    if cached is not None:
        if (not isinstance(cached,dict) or cached.get('revision')!=REFERENCE_PRIOR_REVISION
                or cached.get('completed') is not True or cached.get('input_sha256')!=sha
                or cached.get('source_sha256')!=source):
            raise ValueError('Completed reference-prior evidence differs from this frozen capture')
        result.update(completed=True,reused=True,status='previously_completed',evidence=copy.deepcopy(cached))
    elif np.linalg.norm(delta)<=1e-12:result.update(completed=True,status='zero_offset_not_applicable')
    return result


def _reference_prior_sites(trajectory,original_station,delta,constants):
    """Nine bounded priors; every resulting site is certified ground-AGL10."""
    checker=StationGround();old=np.asarray(original_station['position_ned_m'],float)
    heading=float(original_station['heading_deg']);positions=np.asarray(trajectory['positions'],float)
    seeds=[('translated_xy',old[:2]+delta[:2])];rejected=[]
    for label,center in (('initial_los',positions[0].mean(axis=0)-delta),
                         ('first5_mean_los',positions[:5].mean(axis=(0,1))-delta)):
        try:
            vertical=float(center[2]-old[2])
            if abs(vertical)<=1e-9:raise ValueError('Original LOS has zero vertical component')
            z=float(old[2])
            for _ in range(4):
                scale=(float(center[2]+delta[2])-z)/vertical
                xy=center[:2]+delta[:2]-scale*(center[:2]-old[:2])
                z=checker.position(xy)['position_ned_m'][2]
            seeds.append((label,xy))
        except ValueError as exc:rejected.append(dict(proposal=label,reason='ground_or_los_generation',error=str(exc)))
    result=[];seen=set()
    for label,xy in seeds:
        try:ground=checker.position(xy)
        except ValueError as exc:
            rejected.append(dict(proposal=label,reason='ground_generation',error=str(exc)));continue
        for dh in (0.,-2.,2.):
            h=(heading+dh)%360.;key=tuple(ground['position_ned_m'])+(h,)
            if key in seen:continue
            seen.add(key)
            site=dict(auto_margin_m=constants['auto_margin_m'],auto_height_m=constants['auto_height_m'],
                **copy.deepcopy(ground),heading_deg=h)
            # No old selection report, score or acceptance is inherited.
            checker.validate(site)
            result.append(dict(proposal=label,heading_delta_deg=dh,station=site))
    if len(result)>9:raise RuntimeError('Reference-prior candidate bound changed')
    return result,rejected,checker.statistics()


def _qualify_reference_prior(config,trajectory,site,observer_policy):
    """Reuse formal geometry/prefix checks and original CPU same-IQ detector."""
    from observer_detectability import _evaluate_observer_fft_pass
    started=time.perf_counter();trial=dict(station=copy.deepcopy(site),passed=False,
        group_noisy_gate_complete=False,mixed_tested=False,observer_detectability=None)
    radial=observer_detectability_metrics(trajectory['positions'],trajectory['observer_positions'],site,observer_policy,planning=True)
    if not radial['passed']:
        trial.update(failure_reason='prior_observer_geometry',failed_frames=radial['failed_frames'])
    else:
        fixed=copy.deepcopy(config);fixed['stations']={trajectory['name']:copy.deepcopy(site)}
        try:resolved,_=resolve_config(fixed,[trajectory])
        except ValueError as exc:
            message=str(exc)
            if not any(token in message for token in ('fixed station fails range-peak check in required frames',
                    'a target is outside the fixed array','range/Doppler aliasing','CPI','migration exceeds','direction change')):raise
            trial.update(failure_reason='prior_physics_or_range_spectrum',error=message)
        else:
            qc=_evaluate_observer_fft_pass(trajectory,resolved,site,early_exit=True,policy=observer_policy,cuda_precheck=False)
            trial.update(mixed_tested=True,observer_detectability=qc,
                passed=bool(qc.get('passed') and qc.get('all_frames_checked')),
                failure_reason=None if qc.get('passed') else 'prior_mixed_fft',failed_frames=qc.get('failed_frames',[]))
            checked=range_validation_frame_count(resolved,len(trajectory['positions']))
            prefix=sorted(i for i in qc.get('checked_frame_indices',[]) if i<checked)
            group_failed=any('formal_signal_generation_failed' in row.get('failure_reasons',[])
                for row in qc.get('frame_results',[]) if row['frame_idx']<checked)
            trial['group_noisy_gate_complete']=prefix==list(range(checked)) and not group_failed
            if trial['passed']:
                trial['duration_seconds']=time.perf_counter()-started;return resolved,trial
    trial['duration_seconds']=time.perf_counter()-started
    return None,trial


def resolve_reference_corrected_station(config,trajectory,original_station,seed,*,retry_index=0,report_path=None,reference_prior_complete=None):
    """Qualify measured centre trajectories, preserving images and RF settings.

    The original site gets an independent CPU detector replay on the first
    round. Later rounds change only the bounded station-search random stream;
    neither trajectory nor the configured signal/noise seed is redrawn.
    ``StationSearchExhausted.report`` is durable evidence for a queued retry,
    not a claim that the fixed trajectory is physically infeasible.
    """
    validate_fixed_station_planning(config,trajectory.get('name'))
    from echo_config_compat import scope_episode_config
    from generate_echoes import write_json
    from observer_detectability import _evaluate_observer_fft_pass
    from station_ground import validate_declared_station
    from uav_assets import reference_from_metadata
    if type(seed) is not int or seed<0 or type(retry_index) is not int or retry_index<0:
        raise ValueError('Centre correction needs a nonnegative frozen seed and retry index')
    if trajectory.get('source')!='actual':
        raise ValueError('Centre correction must qualify the preserved actual capture')
    reference=reference_from_metadata(dict(target_reference=trajectory.get('target_reference')))
    if reference is None:raise ValueError('Centre correction needs a frozen target reference')
    value=_complete_trajectory(copy.deepcopy(trajectory));name=value['name']
    positions=np.asarray(value['positions'],float)
    observers=np.asarray(value.get('observer_positions'),float)
    if (positions.ndim!=3 or positions.shape[0]<2 or positions.shape[2]!=3
            or observers.shape!=(len(positions),3)
            or not np.isfinite(positions).all() or not np.isfinite(observers).all()):
        raise ValueError('Centre correction needs complete finite actual target/observer trajectories')
    if (not isinstance(original_station,dict) or original_station.get('position_ned_m') is None
            or original_station.get('handover') is not None):
        raise ValueError('Centre correction currently requires one original fixed station')
    base,_=resolve_config(scope_episode_config(config,name),[])
    observer_policy=observer_detectability_policy(base)
    if observer_policy is None or policy(base) is None:
        raise ValueError('Centre correction requires the original range and mixed-observer gates')
    instrument=copy.deepcopy({k:v for k,v in base.items() if k not in ('stations','station_defaults')})
    started=time.perf_counter()
    search_seed=int(np.random.SeedSequence([seed,retry_index,0x43454E54]).generate_state(1,dtype=np.uint64)[0])
    report=dict(version='reference_center_actual_station_v1',episode=name,passed=False,status='running',
        original_station=copy.deepcopy(original_station),retry_index=retry_index,frozen_scenario_seed=seed,
        station_search_seed=search_seed,trajectory_scope='preserved_actual_capture',
        rf_instrument_sha256=hashlib.sha256(json.dumps(instrument,sort_keys=True,separators=(',',':'),
            allow_nan=False).encode()).hexdigest(),
        target_reference=reference,frame_count=len(positions),
        positions_sha256=hashlib.sha256(np.ascontiguousarray(positions,dtype='<f8').tobytes()).hexdigest(),
        observer_positions_sha256=hashlib.sha256(np.ascontiguousarray(observers,dtype='<f8').tobytes()).hexdigest(),
        original_station_check=None,station_search=None,station_reselected=False,original_mixed_stations_tested=0,
        remaining_mixed_station_budget=OBSERVER_MIXED_STATIONS_PER_ROUTE,
        candidate_budget=1200,refinement_budget=300,
        limitation='Finite station-search rounds may be retried; images, positions and RF policy remain fixed')
    if report_path is not None and Path(report_path).exists():
        previous=json.loads(Path(report_path).read_text())
        identity=('version','episode','retry_index','frozen_scenario_seed','station_search_seed',
                  'target_reference','positions_sha256','observer_positions_sha256','original_station',
                  'rf_instrument_sha256')
        if any(previous.get(key)!=report[key] for key in identity):
            raise ValueError('Centre-correction report belongs to a different frozen request')
    prior=_reference_prior_context(value,original_station,report)
    report['reference_prior']=prior
    def persist():
        report['duration_seconds']=time.perf_counter()-started
        if report_path is not None:
            path=Path(report_path);path.parent.mkdir(parents=True,exist_ok=True);write_json(path,report)
    def accepted(resolved,selection,reselected):
        normalized={k:v for k,v in resolved.items() if k not in ('stations','station_defaults')}
        # Existing station search freezes the expanded observer policy. Compare
        # the same normal form while retaining all other RF/noise inputs.
        expected=copy.deepcopy(instrument);expected['observer_detectability']=observer_policy
        normalized=copy.deepcopy(normalized);normalized['observer_detectability']=observer_detectability_policy(resolved)
        if normalized!=expected:raise RuntimeError('Centre correction changed RF instrument/noise policy')
        certificate=selection.get('observer_detectability')
        if (not selection.get('passed') or not isinstance(certificate,dict)
                or not certificate.get('passed') or not certificate.get('all_frames_checked')
                or certificate.get('frames_checked')!=len(positions)
                or certificate.get('detection_backend')!='numpy_cpu_fft_bartlett'
                or not selection.get('group_noisy_gate_complete')):
            raise RuntimeError('Centre correction cannot accept an incomplete CPU/group certificate')
        if prior is not None and not prior['completed']:
            prior.update(completed=True,status='original_station_retained',passed=True)
        report.update(passed=True,status='accepted',station_reselected=reselected,
            station=copy.deepcopy(resolved['stations'][name]),
            observer_detectability=copy.deepcopy(certificate),
            group_noisy_gate_complete=True,
            group_noisy_gate_checked_frames=list(range(range_validation_frame_count(resolved,len(positions)))),
            failure_reason=None,failed_frames=[])
        persist()
        if prior is not None and prior['completed'] and not prior['reused'] and reference_prior_complete is not None:
            reference_prior_complete(copy.deepcopy(report))
        return resolved,copy.deepcopy(report)
    persist()
    if retry_index==0:
        trial=dict(passed=False,station=copy.deepcopy(original_station),failure_reason=None,
            group_noisy_gate_complete=False,observer_detectability=None)
        report['original_station_check']=trial
        fixed=copy.deepcopy(base);fixed['stations']={name:copy.deepcopy(original_station)}
        # Validate configuration before interpreting any later physics rejection
        # as an eligible station-search failure. Programming errors still raise.
        validate_declared_station(original_station)
        radial=observer_detectability_metrics(positions,observers,original_station,observer_policy,planning=True)
        trial['observer_geometry']=radial
        if not radial['passed']:
            trial.update(failure_reason='fixed_site_observer_geometry',failed_frames=radial['failed_frames'])
        else:
            try:resolved,_=resolve_config(fixed,[value])
            except ValueError as exc:
                message=str(exc)
                expected=('fixed station fails range-peak check in required frames',
                          'a target is outside the fixed array', 'range/Doppler aliasing',
                          'CPI', 'migration exceeds', 'direction change')
                if not any(token in message for token in expected):raise
                trial.update(failure_reason='fixed_site_physics_or_range_spectrum',error=message)
            else:
                qc=_evaluate_observer_fft_pass(value,resolved,original_station,
                    early_exit=True,policy=observer_policy,cuda_precheck=False)
                trial['observer_detectability']=qc
                report['original_mixed_stations_tested']=1
                report['remaining_mixed_station_budget']=OBSERVER_MIXED_STATIONS_PER_ROUTE-1
                checked=range_validation_frame_count(resolved,len(positions))
                prefix=sorted(i for i in qc.get('checked_frame_indices',[]) if i<checked)
                group_failed=any('formal_signal_generation_failed' in row.get('failure_reasons',[])
                    for row in qc.get('frame_results',[]) if row['frame_idx']<checked)
                trial['group_noisy_gate_complete']=prefix==list(range(checked)) and not group_failed
                trial.update(passed=bool(qc.get('passed') and qc.get('all_frames_checked')),
                    failed_frames=qc.get('failed_frames',[]),
                    failure_reason=None if qc.get('passed') else 'fixed_site_mixed_fft')
                if trial['passed']:return accepted(resolved,trial,False)
        persist()
    search=copy.deepcopy(base);search['stations']={}
    # Defaults contain instrument-independent search margins only. Never inherit
    # a prior site's ground fields, heading, detector scores or selection report.
    defaults=copy.deepcopy(base['station_defaults'])
    for key in tuple(defaults):
        if key not in ('auto_margin_m','auto_height_m'):del defaults[key]
    for key in ('auto_margin_m','auto_height_m'):
        if key not in defaults:
            if key not in original_station:
                raise ValueError('Corrected station search lacks the frozen '+key+' in defaults and original station')
            defaults[key]=copy.deepcopy(original_station[key])
    defaults.update(position_ned_m=None,heading_deg=0.)
    search['station_defaults']=defaults
    original_mixed=(report['original_station_check'] or {}).get('observer_detectability') is not None
    report['original_mixed_stations_tested']=int(original_mixed)
    report['remaining_mixed_station_budget']=OBSERVER_MIXED_STATIONS_PER_ROUTE-int(original_mixed)
    if prior is not None and not prior['completed']:
        prior_started=time.perf_counter()
        candidates,rejected,ground_stats=_reference_prior_sites(value,original_station,
            np.asarray(prior['inputs']['delta_ned_m'],float),defaults)
        prior.update(status='running',generated_candidates=len(candidates),generation_rejections=rejected,
            ground=ground_stats)
        persist()
        for candidate in candidates:
            if prior['mixed_candidates_tested']>=prior['mixed_candidate_limit']:break
            resolved,trial=_qualify_reference_prior(base,value,candidate['station'],observer_policy)
            trial.update(proposal=candidate['proposal'],heading_delta_deg=candidate['heading_delta_deg'])
            prior['checked_candidates'].append(trial)
            prior['mixed_candidates_tested']+=int(trial['mixed_tested'])
            report['remaining_mixed_station_budget']=OBSERVER_MIXED_STATIONS_PER_ROUTE-int(original_mixed)-prior['mixed_candidates_tested']
            if trial['passed']:
                prior.update(completed=True,passed=True,status='accepted',duration_seconds=time.perf_counter()-prior_started)
                return accepted(resolved,trial,True)
            persist()
        prior.update(completed=True,status='mixed_budget_exhausted' if prior['mixed_candidates_tested']>=prior['mixed_candidate_limit'] else 'bounded_candidates_completed',
            duration_seconds=time.perf_counter()-prior_started)
        persist()
    if report['remaining_mixed_station_budget']<5:
        raise RuntimeError('Reference priors consumed the reserved global mixed-station budget')
    if prior is not None and prior['completed'] and not prior['reused'] and reference_prior_complete is not None:
        reference_prior_complete(copy.deepcopy(report))
    try:
        resolved,selection=resolve_joint_station(search,value,candidate_budget=report['candidate_budget'],
            refinement_budget=report['refinement_budget'],seed=search_seed,
            mixed_candidate_budget=report['remaining_mixed_station_budget'])
    except StationSearchExhausted as exc:
        report.update(status='budget_exhausted',station_search=copy.deepcopy(exc.report),
            failure_reason=exc.report.get('failure_reason'),failed_frames=exc.report.get('failed_frames'))
        persist();raise StationSearchExhausted(copy.deepcopy(report)) from exc
    report['station_search']=selection
    return accepted(resolved,selection,True)


def _score(result):
    return (len(result['failed_frames']),-result.get('worst_quality_margin',result['worst_valley_margin_db']),
            sum(max(0.,-row['valley_margin_db']) for row in result['rows']))


def _subset(geo,indices):
    return {key:geo[key][indices] for key in ('local','ranges','radial')}


class _ExactFrameScreenCache:
    """Bounded, route-local reuse for an immutable numerical screen/config.

    These three arrays are the complete per-frame inputs to profiles(), its
    numerical ambiguity guard and qualify(). The exact site and array bytes
    prevent reuse after even a submillimetre position or velocity change.
    No noisy-IQ or final independent reference audit is cached here.
    """
    def __init__(self,screening,max_rows=SPECTRAL_FRAME_CACHE_MAX_ROWS):
        self.screening=screening;self.max_rows=max_rows;self.rows=OrderedDict()
        self.statistics=dict(policy='exact_site_frame_arrays_route_local_v1',
            max_rows=max_rows,requested_frames=0,computed_frames=0,reused_frames=0,
            evicted_frames=0,peak_rows=0,quick_wave_batches=0,quick_wave_requests=0,
            gpu_batch_calls=0,gpu_batch_frames=0,max_gpu_batch_frames=0)

    @staticmethod
    def _keys(site,geo,indices):
        site_key=tuple(site['position_ned_m'])+(site['heading_deg'],)
        return {i:(site_key,i,tuple((value.dtype.str,value.shape,value.tobytes())
                    for value in (np.asarray(geo[name][i]) for name in ('local','ranges','radial'))))
              for i in indices}

    def audit(self,site,geo,indices,*,_prefetched=None):
        indices=list(indices)
        keys=self._keys(site,geo,indices)
        selected={};missing=[]
        self.statistics['requested_frames']+=len(indices)
        for i in dict.fromkeys(indices):
            key=keys[i]
            if key in self.rows:
                selected[i]=copy.deepcopy(self.rows[key]);self.rows.move_to_end(key)
                self.statistics['reused_frames']+=1
            else:missing.append(i)
        if missing:
            values={};compute=[]
            for i in missing:
                if _prefetched is not None and keys[i] in _prefetched:
                    values[i]=_prefetched.pop(keys[i])
                else:compute.append(i)
            if compute:
                result=self.screening.audit(_subset(geo,compute))
                self.statistics['computed_frames']+=len(compute)
                for row in result['rows']:
                    i=compute[row['frame_idx']];values[i]=dict(row,frame_idx=i)
            for i in missing:
                value=values[i]
                selected[i]=value;self.rows[keys[i]]=copy.deepcopy(value)
                while len(self.rows)>self.max_rows:
                    self.rows.popitem(last=False);self.statistics['evicted_frames']+=1
                self.statistics['peak_rows']=max(self.statistics['peak_rows'],len(self.rows))
        return summarize_rows([copy.deepcopy(selected[i]) for i in indices],geo['ranges'][indices])


    def audit_many(self,requests):
        """Batch one frozen-priority CUDA quick wave, then replay cache order.

        Only independent quick screens share a CUDA call. The inherited audit
        still performs its unchanged ambiguity/reference fallback and qualifier
        on every computed row. Full reference audits and adaptive local trials
        retain their serial paths. Replaying requests preserves exact LRU order;
        an initially cached row evicted before use falls back to normal audit.
        """
        requests=[(site,geo,list(indices)) for site,geo,indices in requests]
        if not isinstance(self.screening,CUDAPlanningRangeScreen):
            return [self.audit(site,geo,indices) for site,geo,indices in requests]
        if not requests:return []
        self.statistics['quick_wave_batches']+=1
        self.statistics['quick_wave_requests']+=len(requests)
        missing=[];seen=set()
        for site,geo,indices in requests:
            for i,key in self._keys(site,geo,indices).items():
                if key not in self.rows and key not in seen:
                    seen.add(key);missing.append((key,geo,i))
        prefetched={}
        for start in range(0,len(missing),CUDA_QUICK_BATCH_MAX_FRAMES):
            block=missing[start:start+CUDA_QUICK_BATCH_MAX_FRAMES]
            packed={name:np.stack([geo[name][i] for _,geo,i in block])
                    for name in ('local','ranges','radial')}
            result=self.screening.audit(packed)
            self.statistics['computed_frames']+=len(block)
            self.statistics['gpu_batch_calls']+=1
            self.statistics['gpu_batch_frames']+=len(block)
            self.statistics['max_gpu_batch_frames']=max(self.statistics['max_gpu_batch_frames'],len(block))
            for row in result['rows']:
                key,_,i=block[row['frame_idx']]
                prefetched[key]=dict(row,frame_idx=i)
        return [self.audit(site,geo,indices,_prefetched=prefetched)
                for site,geo,indices in requests]


def _heading_interval(points_xy,xy):
    delta=points_xy-xy
    if np.any(np.linalg.norm(delta,axis=1)<1e-8):return None
    angles=np.sort(np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi))
    gaps=np.diff(np.r_[angles,angles[0]+2*np.pi]);cut=int(np.argmax(gaps))
    width=2*np.pi-float(gaps[cut])
    if width>=np.pi-2e-8:return None
    start=float(angles[(cut+1)%len(angles)])
    return (start+width/2)%(2*np.pi),(np.pi-width)/2-1e-8


def _halton(count,base):
    indices=np.arange(1,count+1,dtype=np.int64);values=np.zeros(count);scale=1.
    while np.any(indices):
        scale/=base;values+=(indices%base)*scale;indices//=base
    return values


def _diverse_order(rows,budget,rng):
    rows.sort(key=lambda row:-row[0])
    if not rows:return []
    diverse=[];deferred=[];spacing=SEARCH_PROFILE['site_diversity_m'];buckets={}
    for row in rows:
        xy=np.asarray(row[1]['position_ned_m'])[:2]
        cell=tuple(np.floor(xy/max(spacing,1e-9)).astype(np.int64))
        neighbors=(old for dx in (-1,0,1) for dy in (-1,0,1)
                   for old in buckets.get((cell[0]+dx,cell[1]+dy),()))
        if spacing<=0 or all(float(np.dot(xy-old,xy-old))>=spacing**2 for old in neighbors):
            diverse.append(row)
            buckets.setdefault(cell,[]).append(xy)
        else:deferred.append(row)
    keep=min(budget,max(1,int(budget*SEARCH_PROFILE['top_ranked_fraction'])))
    first=diverse[:keep]
    remaining=diverse[keep:]+deferred
    if remaining:
        permutation=rng.permutation(len(remaining))
        first.extend(remaining[i] for i in permutation[:max(0,budget-len(first))])
    return [row[1] for row in first]


def _legacy_candidates(trajectory,config,station,radar,rng,budget,station_ground):
    """Sample the XY disk intersection; exact ground and all-frame geometry follow."""
    p=_search_policy(trajectory,config);positions=np.asarray(trajectory['positions'],float)
    points=positions.reshape(-1,3)
    diagnostic=config.get('radar_dataset_policy')=='unconstrained_detection_v1'
    if diagnostic:
        points=_observer_domain_points(trajectory,config)
    xy_points=points[:,:2]
    limit=C*config['iq_shape'][1]/(2*radar.bandwidth_hz)
    low=np.max(xy_points-limit,axis=0);high=np.min(xy_points+limit,axis=0)
    stats=dict(method='XY_disk_intersection_halton_grid_legacy_rings',aabb_ned_m=[low.tolist(),high.tolist()],
               generated_xy=0,xy_range_rejected=0,heading_rejected=0,ground_rejected=0,range_rejected=0,
               legal_sites=0,finite_sampling=True)
    if np.any(low>=high):return [],0,stats
    count=min(SEARCH_PROFILE['candidate_pool_max'],max(SEARCH_PROFILE['candidate_pool_min'],
              int(math.ceil(budget*SEARCH_PROFILE['candidate_pool_factor']))))
    side=SEARCH_PROFILE['coarse_grid_side'];axis=np.linspace(.05,.95,side)
    grid=np.array([(x,y) for x in axis for y in axis])
    shifted=np.mod(np.stack([_halton(count,2),_halton(count,3)],axis=1)+rng.uniform(0.,1.,2),1.)
    samples=[*list(low+grid*(high-low)),*list(low+shifted*(high-low))]
    center=(xy_points.min(0)+xy_points.max(0))/2
    radius=float(np.linalg.norm((xy_points.max(0)-xy_points.min(0))/2))
    margins=[m for m in p['search_margins_m'] if m<limit]
    ring_count=(max(2,int(count*SEARCH_PROFILE['legacy_ring_fraction']/max(1,len(margins))))
                if SEARCH_PROFILE['legacy_ring_fraction'] else 0)
    for margin in margins:
        for angle in np.linspace(0.,2*np.pi,ring_count,endpoint=False):
            xy=center+(radius+margin)*np.array([math.cos(angle),math.sin(angle)])
            if np.all(xy>=low) and np.all(xy<=high):samples.append(xy)
    rows=[];seen=set()
    for xy in samples:
        key=tuple(map(float,xy))
        if key in seen:continue
        seen.add(key);stats['generated_xy']+=1
        if np.max(np.sum((xy_points-xy)**2,axis=1))>=limit**2:
            stats['xy_range_rejected']+=1;continue
        interval=_heading_interval(xy_points,xy)
        if interval is None:stats['heading_rejected']+=1;continue
        try:position=station_ground.position(xy)
        except ValueError:stats['ground_rejected']+=1;continue
        ranges=np.linalg.norm(positions-np.asarray(position['position_ned_m']),axis=-1)
        if ranges.max()>=limit:stats['range_rejected']+=1;continue
        stats['legal_sites']+=1
        center_heading,half=interval
        offsets=[0.]+[math.radians(v) for v in p['search_heading_offsets_deg'] if v]
        accepted=[]
        for offset in offsets:
            if len(accepted)>=SEARCH_PROFILE['headings_per_site']:break
            if abs(offset)>half or any(abs(offset-old)<1e-9 for old in accepted):continue
            accepted.append(offset)
            proposed=dict(station,**position,heading_deg=float(math.degrees(center_heading+offset)%360),
                placement='fixed per episode; feasible-domain local-ground AGL10m; no building propagation/LOS model')
            checked=range_validation_frame_count(config,len(ranges))
            rows.append((0. if diagnostic else float(np.ptp(ranges[:checked],axis=1).min()),proposed))
    if diagnostic:
        rng.shuffle(rows)
        stats.update(selection='spatially diverse random feasible sites; no range-peak or observer separation ranking')
    return _diverse_order(rows,budget,rng),len(rows),stats


def _observer_domain_points(trajectory,config):
    """Exact native CPI positions for observer legality; no shortened velocities."""
    positions=np.asarray(trajectory['positions'],float)
    observer=np.asarray(trajectory['observer_positions'],float)
    velocity=np.diff(observer,axis=0)/config['frame_interval_s']
    velocity=np.concatenate([velocity,velocity[-1:]],axis=0)
    times=np.arange(config['iq_shape'][0])*config['pulse_interval_s']
    pulse=observer[:,None,:]+velocity[:,None,:]*times[None,:,None]
    return np.concatenate([positions.reshape(-1,3),pulse.reshape(-1,3)])


def _detector_score_context(trajectory,config):
    """Reuse immutable route geometry and exact-site soft scores, never IQ."""
    started=time.perf_counter()
    group=np.asarray(trajectory['positions'],float);observer=np.asarray(trajectory['observer_positions'],float)
    gv=np.diff(group,axis=0)/config['frame_interval_s'];gv=np.concatenate([gv,gv[-1:]])
    ov=np.diff(observer,axis=0)/config['frame_interval_s'];ov=np.concatenate([ov,ov[-1:]])
    return dict(group=group,observer=observer,gv=gv,ov=ov,
        domain_points=_observer_domain_points(trajectory,config),cache=OrderedDict(),
        statistics=dict(policy='v20_proposal_portfolio_exact_score_reuse_v1',score_evaluations=0,
            score_cache_hits=0,score_seconds=0.,context_seconds=time.perf_counter()-started,
            score_cache_max_sites=GEOMETRY_SCORE_CACHE_MAX_SITES,score_cache_peak_sites=0,
            timing_scope='diagnostic subscopes; do not add to stage totals'))


def _detector_proposal_score(trajectory,config,radar,station,settings,*,context=None):
    """Window/stage-aware proposal heuristic, never a detection certificate.

    The production detector first selects RD local maxima, then angular peaks.
    Its y array has Hann taper and z is rectangular. Nearest-member L2 does not
    express either stage. All physical/noisy-IQ/FFT gates remain authoritative.
    """
    if context is None:context=_detector_score_context(trajectory,config)
    key=tuple(station['position_ned_m'])+(station['heading_deg'],)
    if key in context['cache']:
        context['statistics']['score_cache_hits']+=1;context['cache'].move_to_end(key)
        return dict(context['cache'][key])
    started=time.perf_counter()
    group,observer,gv,ov=(context[k] for k in ('group','observer','gv','ov'))
    gd=group-np.asarray(station['position_ned_m']);od=observer-np.asarray(station['position_ned_m'])
    gr=np.linalg.norm(gd,axis=-1);orr=np.linalg.norm(od,axis=-1);gu=gd/gr[:,:,None];ou=od/orr[:,None]
    wavelength=radar.wavelength;gfd=-2*np.sum(gv*gu,axis=-1)/wavelength;ofd=-2*np.sum(ov*ou,axis=-1)/wavelength
    prf=1/config['pulse_interval_s'];df=prf/config['iq_shape'][0];dr=C/(2*radar.bandwidth_hz)
    delta_r=np.abs(gr-orr[:,None]);delta_fd=np.abs((gfd-ofd[:,None]+prf/2)%prf-prf/2)
    a=math.radians(station['heading_deg']);basis=np.array([[math.cos(a),-math.sin(a),0.],[math.sin(a),math.cos(a),0.],[0.,0.,-1.]])
    gl=gu@basis;ol=ou@basis;du=(gl[:,:,1:]-ol[:,None,1:]+1.)%2.-1.
    ny,nz=config['iq_shape'][2:];rd=np.maximum(delta_r/(2*dr),delta_fd/(2*df))
    spatial=np.maximum(np.abs(du[:,:,0])/(4/ny),np.abs(du[:,:,1])/(2/nz))
    def hann_response(x):
        # Magnitude envelope of the normalized continuous Hann transform.
        # Used as a soft leakage proxy; native finite-IQ FFT is still the test.
        near=np.isclose(np.abs(x),1.,rtol=0.,atol=1e-9)
        return np.abs(np.divide(np.sinc(x),1-x*x,out=np.full_like(x,.5),where=~near))
    rd_leak=hann_response(delta_r/dr)*hann_response(delta_fd/df)
    relative_amplitude=(orr[:,None]/gr)**2
    same_rd_amplitude_upper=np.sum(relative_amplitude*rd_leak,axis=1)
    allowed=10**(settings['processing_options']['angle_peak_drop_db']/20.)
    relative_visibility=np.minimum(1.,allowed/np.maximum(same_rd_amplitude_upper,1e-12))
    angular_leak=hann_response(ny*du[:,:,0]/2)*np.abs(np.sinc(nz*du[:,:,1]/2))
    interfering=relative_amplitude*rd_leak*angular_leak
    # Interference-weighted angular displacement converted through the actual
    # direction-cosine Jacobian. This is an uncalibrated bias proxy, not variance.
    angular_displacement=np.linalg.norm(du,axis=-1)/np.maximum(ol[:,0,None],.05)
    bias=orr*np.sum(interfering*angular_displacement,axis=1)/(1+np.sum(interfering,axis=1))
    precision=1/(1+(bias/settings['position_gate_m'])**2)
    # Separation in either the RD stage OR a visible, stable angular stage can
    # be useful. Independent sub-resolution coordinates are not added in L2.
    pair=np.maximum(rd,spatial*relative_visibility[:,None]*precision[:,None])
    frame=np.min(pair,axis=1);worst=int(np.argmin(frame));member=int(np.argmin(pair[worst]))
    checked=range_validation_frame_count(config,len(group));span=float(np.ptp(gr[:checked],axis=1).min())
    support=.5+.5*(1-math.exp(-(span/(1.5*dr))**2))
    score=float(np.log1p(frame[worst])*support)
    result=dict(joint_proposal_score=score,proposal_group_range_span_m=span,
        proposal_score_kind='RD_then_visible_HannY_rectZ_angle_soft_bias_v1',
        proposal_min_detector_separation=float(frame[worst]),proposal_worst_frame=worst,
        proposal_worst_member=member,proposal_worst_dr_m=float(delta_r[worst,member]),
        proposal_worst_dfd_hz=float(delta_fd[worst,member]),proposal_worst_du_y=float(abs(du[worst,member,0])),
        proposal_worst_du_z=float(abs(du[worst,member,1])),proposal_worst_observer_range_m=float(orr[worst]),
        proposal_max_same_rd_amplitude_upper=float(same_rd_amplitude_upper.max()),
        proposal_max_angular_bias_proxy_m=float(bias.max()),
        proposal_min_rd_separation=float(np.min(rd)),proposal_min_spatial_separation=float(np.min(spatial)))
    context['cache'][key]=dict(result)
    while len(context['cache'])>GEOMETRY_SCORE_CACHE_MAX_SITES:context['cache'].popitem(last=False)
    stats=context['statistics'];stats['score_evaluations']+=1
    stats['score_seconds']+=time.perf_counter()-started
    stats['score_cache_peak_sites']=max(stats['score_cache_peak_sites'],len(context['cache']))
    return result


def _detector_candidates(trajectory,config,station,radar,rng,budget,station_ground,*,score_context=None):
    """Condition station XY/heading on one actual, immutable full UAV route.

    Continuous route-relative and broad samples share exact ground/physical
    checks. Joint scores only order proposals; original spectral/FFT gates decide.
    """
    settings=observer_detectability_policy(config)
    if settings is None:return _legacy_candidates(trajectory,config,station,radar,rng,budget,station_ground)
    if score_context is None:score_context=_detector_score_context(trajectory,config)
    positions=np.asarray(trajectory['positions'],float)
    points=score_context['domain_points'];xy_points=points[:,:2]
    limit=C*config['iq_shape'][1]/(2*radar.bandwidth_hz)-settings['planning_margin_m']
    low=np.max(xy_points-limit,axis=0);high=np.min(xy_points+limit,axis=0)
    stats=dict(method='actual_route_conditional_continuous_XY_joint_RDAE_v1',
        aabb_ned_m=[low.tolist(),high.tolist()],domain_includes='all group frames and native observer CPI pulses',
        generated_xy=0,xy_range_rejected=0,heading_rejected=0,ground_rejected=0,range_rejected=0,
        observer_geometry_rejected=0,legal_sites=0,finite_sampling=True,
        ranking_only=True,rank_formula='worst full-route max(RD first-null separation, visible angle first-null separation with 5m soft bias proxy); log1p times soft group support')
    if np.any(low>=high):return [],0,stats
    count=min(SEARCH_PROFILE['candidate_pool_max'],max(SEARCH_PROFILE['candidate_pool_min'],
        int(math.ceil(budget*SEARCH_PROFILE['candidate_pool_factor']))))
    centers=positions.mean(axis=1)
    anchor_indices=np.unique(np.linspace(0,len(centers)-1,5).astype(int))
    anchors=centers[anchor_indices,:2]
    motion=centers[-1,:2]-centers[0,:2];heading=math.atan2(motion[1],motion[0])
    shift=rng.uniform(0.,1.,3)
    h=np.mod(np.stack([_halton(count,2),_halton(count,3),_halton(count,5)],axis=1)+shift,1.)
    samples=[];near_count=2*count//3
    for i,row in enumerate(h[:near_count]):
        anchor=anchors[i%len(anchors)]
        radius=math.exp(math.log(10.)+row[0]*math.log(min(350.,.8*limit)/10.))
        if i%2:
            angle=2*math.pi*row[1]
        else:
            # Oblique views can support both the group range spread and the
            # rear observer separation; no angle is a hard acceptance condition.
            side=1 if row[2]<.5 else -1
            angle=heading+side*math.radians(25.+50.*row[1])+(math.pi if i%4==0 else 0.)
        samples.append(anchor+radius*np.array([math.cos(angle),math.sin(angle)]))
    samples.extend(low+h[near_count:,:2]*(high-low))
    rows=[];seen=set();checked=range_validation_frame_count(config,len(positions));dr=C/(2*radar.bandwidth_hz)
    for xy in samples:
        key=tuple(map(float,xy))
        if key in seen:continue
        seen.add(key);stats['generated_xy']+=1
        if np.any(xy<low) or np.any(xy>high) or np.max(np.sum((xy_points-xy)**2,axis=1))>=limit**2:
            stats['xy_range_rejected']+=1;continue
        interval=_heading_interval(xy_points,xy)
        if interval is None:stats['heading_rejected']+=1;continue
        try:position=station_ground.position(xy)
        except ValueError:stats['ground_rejected']+=1;continue
        if np.max(np.linalg.norm(points-np.asarray(position['position_ned_m']),axis=1))>=limit:
            stats['range_rejected']+=1;continue
        center_heading,_=interval
        proposed=dict(station,**position,heading_deg=float(math.degrees(center_heading)%360),
            placement='one route-conditional fixed station; exact local-ground AGL10m; no radar building LOS')
        metrics=observer_detectability_metrics(positions,trajectory['observer_positions'],proposed,settings,planning=True)
        if not metrics['passed']:
            stats['observer_geometry_rejected']+=1;continue
        ranges=np.linalg.norm(positions-np.asarray(position['position_ned_m']),axis=-1)
        span=float(np.ptp(ranges[:checked],axis=1).min())
        separation=float(min(metrics['per_frame_joint_separation']))
        proposed.update(_detector_proposal_score(trajectory,config,radar,proposed,settings,context=score_context),
            proposal_min_observer_joint_separation=separation)
        score=proposed['joint_proposal_score']
        rows.append((score,proposed));stats['legal_sites']+=1
    if rows:
        best=max(rows,key=lambda row:row[0])[1]
        stats.update(best_joint_score=best['joint_proposal_score'],best_group_range_span_m=best['proposal_group_range_span_m'],
            best_min_observer_joint_separation=best['proposal_min_observer_joint_separation'])
    return _diverse_order(rows,budget,rng),len(rows),stats


def _l2_candidates(trajectory,config,station,radar,rng,budget,station_ground,*,score_context=None):
    """Condition station XY/heading on one actual, immutable full UAV route.

    Continuous route-relative and broad samples share exact ground/physical
    checks. Joint scores only order proposals; original spectral/FFT gates decide.
    """
    settings=observer_detectability_policy(config)
    if settings is None:return _legacy_candidates(trajectory,config,station,radar,rng,budget,station_ground)
    if score_context is None:score_context=_detector_score_context(trajectory,config)
    positions=np.asarray(trajectory['positions'],float)
    points=score_context['domain_points'];xy_points=points[:,:2]
    limit=C*config['iq_shape'][1]/(2*radar.bandwidth_hz)-settings['planning_margin_m']
    low=np.max(xy_points-limit,axis=0);high=np.min(xy_points+limit,axis=0)
    stats=dict(method='actual_route_conditional_continuous_XY_joint_RDAE_v1',
        aabb_ned_m=[low.tolist(),high.tolist()],domain_includes='all group frames and native observer CPI pulses',
        generated_xy=0,xy_range_rejected=0,heading_rejected=0,ground_rejected=0,range_rejected=0,
        observer_geometry_rejected=0,legal_sites=0,finite_sampling=True,
        ranking_only=True,rank_formula='min(full_route_joint_separation,4) * min(first5_range_span/(1.5*dr),1) * min(200/max_observer_range,1)')
    if np.any(low>=high):return [],0,stats
    count=min(SEARCH_PROFILE['candidate_pool_max'],max(SEARCH_PROFILE['candidate_pool_min'],
        int(math.ceil(budget*SEARCH_PROFILE['candidate_pool_factor']))))
    centers=positions.mean(axis=1)
    anchor_indices=np.unique(np.linspace(0,len(centers)-1,5).astype(int))
    anchors=centers[anchor_indices,:2]
    motion=centers[-1,:2]-centers[0,:2];heading=math.atan2(motion[1],motion[0])
    shift=rng.uniform(0.,1.,3)
    h=np.mod(np.stack([_halton(count,2),_halton(count,3),_halton(count,5)],axis=1)+shift,1.)
    samples=[];near_count=2*count//3
    for i,row in enumerate(h[:near_count]):
        anchor=anchors[i%len(anchors)]
        radius=math.exp(math.log(40.)+row[0]*math.log(min(350.,.8*limit)/40.))
        if i%2:
            angle=2*math.pi*row[1]
        else:
            # Oblique views can support both the group range spread and the
            # rear observer separation; no angle is a hard acceptance condition.
            side=1 if row[2]<.5 else -1
            angle=heading+side*math.radians(25.+50.*row[1])+(math.pi if i%4==0 else 0.)
        samples.append(anchor+radius*np.array([math.cos(angle),math.sin(angle)]))
    samples.extend(low+h[near_count:,:2]*(high-low))
    rows=[];seen=set();checked=range_validation_frame_count(config,len(positions));dr=C/(2*radar.bandwidth_hz)
    for xy in samples:
        key=tuple(map(float,xy))
        if key in seen:continue
        seen.add(key);stats['generated_xy']+=1
        if np.any(xy<low) or np.any(xy>high) or np.max(np.sum((xy_points-xy)**2,axis=1))>=limit**2:
            stats['xy_range_rejected']+=1;continue
        interval=_heading_interval(xy_points,xy)
        if interval is None:stats['heading_rejected']+=1;continue
        try:position=station_ground.position(xy)
        except ValueError:stats['ground_rejected']+=1;continue
        if np.max(np.linalg.norm(points-np.asarray(position['position_ned_m']),axis=1))>=limit:
            stats['range_rejected']+=1;continue
        center_heading,_=interval
        proposed=dict(station,**position,heading_deg=float(math.degrees(center_heading)%360),
            placement='one route-conditional fixed station; exact local-ground AGL10m; no radar building LOS')
        metrics=observer_detectability_metrics(positions,trajectory['observer_positions'],proposed,settings,planning=True)
        if not metrics['passed']:
            stats['observer_geometry_rejected']+=1;continue
        ranges=np.linalg.norm(positions-np.asarray(position['position_ned_m']),axis=-1)
        span=float(np.ptp(ranges[:checked],axis=1).min())
        separation=float(min(metrics['per_frame_joint_separation']))
        score=min(separation,4.)*min(span/(1.5*dr),1.)*min(200./metrics['max_observer_range_m'],1.)
        proposed.update(joint_proposal_score=score,proposal_group_range_span_m=span,
            proposal_min_observer_joint_separation=separation)
        rows.append((score,proposed));stats['legal_sites']+=1
    if rows:
        best=max(rows,key=lambda row:row[0])[1]
        stats.update(best_joint_score=best['joint_proposal_score'],best_group_range_span_m=best['proposal_group_range_span_m'],
            best_min_observer_joint_separation=best['proposal_min_observer_joint_separation'])
    return _diverse_order(rows,budget,rng),len(rows),stats


def _candidates(trajectory,config,station,radar,rng,budget,station_ground,*,proposal_strategy="window_detector_10m",score_context=None):
    if station_sampling_policy(config) is not None:
        if config.get('radar_dataset_policy')!='unconstrained_detection_v1':
            raise ValueError('Balanced geometry sampling requires diagnostic-only radar acceptance')
        result=_balanced_geometry_candidates(trajectory,config,station,radar,rng,budget,station_ground)
    elif config.get('radar_dataset_policy')=='unconstrained_detection_v1':
        result=_legacy_candidates(trajectory,config,station,radar,rng,budget,station_ground)
    elif proposal_strategy=="legacy_l2_40m":
        result=_l2_candidates(trajectory,config,station,radar,rng,budget,station_ground,score_context=score_context)
    elif proposal_strategy=="window_detector_10m":
        result=_detector_candidates(trajectory,config,station,radar,rng,budget,station_ground,score_context=score_context)
    else:raise ValueError("Unknown conditional station proposal strategy")
    for site in result[0]:
        if config.get('radar_dataset_policy')=='unconstrained_detection_v1':
            site['proposal_basis']='physical_geometry_only'
        else:site['score_reference']='current_station'
    return result


def _geometry_priority(trajectory,config,radar,site,settings,context):
    """Window-aware worst-frame screening, separate from the portfolio score."""
    score=_detector_proposal_score(trajectory,config,radar,site,settings,context=context)
    # Phase-free two-cluster support in the required prefix. A gap helps only
    # when both sides have weight and their projected spreads do not fill it.
    # This is geometry, not a substitute for coherent peak/valley qualification.
    checked=range_validation_frame_count(config,len(context['group']))
    ranges=np.sort(np.linalg.norm(context['group'][:checked]-np.asarray(site['position_ned_m']),axis=-1),axis=1)
    n=ranges.shape[1];split=np.arange(1,n);sums=np.cumsum(ranges,axis=1)
    left=sums[:,:-1]/split;right=(sums[:,-1:]-sums[:,:-1])/(n-split)
    gap=np.diff(ranges,axis=1);width=(ranges[:,split-1]-ranges[:,:1])+(ranges[:,-1:]-ranges[:,split])
    dr=C/(2*radar.bandwidth_hz)
    support=np.minimum((right-left)/(1.5*dr),2.)*(.25+np.minimum(gap/dr,2.))
    support*=np.sqrt(np.minimum(split,n-split)/np.maximum(split,n-split))/(1+width/(2*dr))
    group_support=float(np.max(support,axis=1).min())
    site.update(geometry_min_separation=score['proposal_min_detector_separation'],
                geometry_worst_frame=score['proposal_worst_frame'],
                geometry_bias_proxy_m=score['proposal_max_angular_bias_proxy_m'],
                geometry_group_support=group_support,
                geometry_joint_priority=min(score['proposal_min_detector_separation'],2.)*group_support)
    return site['geometry_min_separation']


def _geometry_shortlist(candidates,trajectory,config,radar,settings,context):
    """Spend spectra on promising geometry plus a bounded exploration reserve.

    A low score is not proof of infeasibility. Keep exploratory sites even when
    the entire sampled region is weak; unchanged full IQ gates certify success.
    Preserve the two proposal portfolios' ordering among preferred candidates.
    """
    preferred=[];weak=[]
    for site in candidates:
        separation=_geometry_priority(trajectory,config,radar,site,settings,context)
        (preferred if separation>=SEARCH_PROFILE['geometry_min_separation'] else weak).append(site)
    preferred.sort(key=lambda s:-s['geometry_joint_priority'])
    selected=preferred[:SEARCH_PROFILE['geometry_shortlist_size']]
    selected_ids={id(s) for s in selected}
    # Reserve actual original-portfolio candidates, including low-score ones.
    # Sorting the reserve by observer separation would silently remove all weak
    # exploration when hundreds of high-separation sites remain.
    deferred=[s for s in candidates if id(s) not in selected_ids]
    exploration=[]
    for site in deferred:
        if any(np.linalg.norm(np.asarray(site['position_ned_m'])-old['position_ned_m'])<SEARCH_PROFILE['site_diversity_m']
               for old in selected+exploration):continue
        exploration.append(site)
        if len(exploration)>=SEARCH_PROFILE['geometry_exploration_sites']:break
    result=selected+exploration
    return result,dict(policy='worst_frame_window_geometry_with_exploration_v1',
        input_sites=len(candidates),preferred_sites=len(preferred),selected_sites=len(result),
        exploration_sites=len(exploration),deferred_sites=len(candidates)-len(result),
        separation_threshold=SEARCH_PROFILE['geometry_min_separation'],
        best_separation=max((s['geometry_min_separation'] for s in candidates),default=None),
        interpretation='Search allocation only; deferred sites are not proven infeasible')


def _complete_trajectory(trajectory):
    result=dict(trajectory);frames,members=np.asarray(result['positions']).shape[:2]
    match=re.fullmatch(r'episode_(\d+)',result['name'])
    if 'number' not in result:
        if match is None:raise ValueError('Planning trajectory needs an episode number')
        result['number']=int(match.group(1))
    if type(result['number']) is not int or result['number']<0 or (match and result['number']!=int(match.group(1))):
        raise ValueError('Planning trajectory episode number differs from its name')
    result.setdefault('ids',[f'member_{i:02d}' for i in range(members)])
    result.setdefault('phases',['plan']*frames);result.setdefault('source_timestamps',[None]*frames)
    if len(result['ids'])!=members or len(set(result['ids']))!=members or len(result['phases'])!=frames or len(result['source_timestamps'])!=frames:
        raise ValueError('Planning trajectory identities/phases/timestamps have inconsistent lengths')
    return result


class RandomStationRoutes:
    """Draw one ground-valid site before routes; resample after bounded failures.

    Sites are continuous uniform XY draws over the entire map AABB, without a
    precomputed pool, route envelope or UAV boundary inset. Route proposals are
    conditioned on the current site; all original acceptance gates still apply.
    The separate random stream and attempt-based switches are replayable.
    """
    _state_fields=('site','site_index','first_attempt','failed_routes',
        'attempt','last_start','failure_frames','counts','spectrum_failures',
        'layout','near_route','local_trials','layouts','layout_scan')

    def __init__(self, config, name, seed, boundary, spec, ground, *, state=None):
        validate_fixed_station_planning(config,name)
        self.config,self.radar=resolve_config(copy.deepcopy(config),[])
        self.name=name;self.seed=int(seed);self.spec=copy.deepcopy(spec)
        self.ground=ground if isinstance(ground,StationGround) else StationGround(ground)
        self.lower=np.asarray(boundary['minimum_xyz_m'],float)[:2]
        self.upper=np.asarray(boundary['maximum_xyz_m'],float)[:2]
        if np.any(self.lower>=self.upper):raise ValueError('Invalid station sampling map bounds')
        self.defaults=dict(self.config['station_defaults'],**self.config.get('stations',{}).get(name,{}))
        self.explicit=self.defaults.get('position_ned_m') is not None
        self.observer_policy=observer_detectability_policy(self.config)
        self.rng=np.random.default_rng(np.random.SeedSequence([self.seed,0x53544154]))
        self.route_attempt_budget=SEARCH_PROFILE['station_route_attempts']
        self.route_failure_budget=SEARCH_PROFILE['station_routes_per_site']
        self.range_limit=C*self.config['iq_shape'][1]/(2*self.radar.bandwidth_hz)
        self.backend_manifest=planning_backend_manifest()
        self.screen=_planning_screen(self.config,self.radar) if policy(self.config) else None
        contract=dict(revision=SEARCH_STRATEGY_REVISION,boundary=boundary,spec=spec,
            config={k:v for k,v in self.config.items() if k!='stations'},station=self.defaults,
            backend_manifest=_planning_backend_contract(self.backend_manifest))
        self.contract=hashlib.sha256(json.dumps(contract,sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.site=None;self.site_index=0;self.first_attempt=0;self.failed_routes=0
        self.attempt=-1;self.last_start=None;self.failure_frames=[]
        self.counts=dict(position_draws=0,ground_rejections=0,valid_sites=0,
            range_heading_rejections=0,key_frame_checks=0,key_frame_rejections=0,
            full_frame_checks=0,full_frame_rejections=0,local_route_proposals=0)
        self.counts.update(reused_spectral_frames=0,
                           observer_geometry_checks=0,observer_geometry_rejections=0)
        self.spectrum_failures={};self.layout=None;self.near_route=None;self.local_trials=0
        if state is None:self.layouts,self.layout_scan=self._scan_layouts()
        else:self.restore_state(state)

    def _scan_layouts(self):
        """Map-free relative geometry hints, never a list of absolute sites.

        Keep the full conservative route for physical limits and velocities, but
        rank only the configured spectral window. Navigation later chooses its
        exact length/orientation; real candidates are screened again in place.
        """
        from group_planner import relative_route,tracking_reference,formation
        started=time.perf_counter();rows=[];tested=0;passed=0
        if self.screen is None:return [],dict(candidates=0,elapsed_seconds=0.)
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,0x4C41594F]))
        movement=motion_parameters(self.spec)
        steps=int(math.ceil((self.spec['initial_distance_m']+movement['following_body_distance_m'])/
            (movement['navigation_step_m']-movement['target_step_m'])))+4
        steps+=self.spec['tracking_transition_count']
        station=dict(self.defaults,position_ned_m=[0.,0.,0.],heading_deg=0.)
        for _ in range(SEARCH_PROFILE['relative_scan_candidates']):
            centers,info=relative_route(rng,steps,self.spec['motion_mode'],
                mixed_turn_actions=self.spec['tracking_transition_count']//2,step_m=movement['target_step_m'])
            try:track,_=tracking_reference(centers,self.spec,info,movement['following_camera_distance_m'])
            except RuntimeError:continue
            bearing=track[len(track)//2]-centers[len(track)//2]
            offsets,_=formation(self.spec,math.atan2(bearing[1],bearing[0]))
            angle=float(rng.uniform(-math.pi/3,math.pi/3))
            distance=float(rng.uniform(.20,.75)*self.range_limit)
            dz=float(rng.uniform(5.,65.))
            origin=np.array([distance*math.cos(angle),distance*math.sin(angle),dz])
            positions=(centers[:,None]+offsets+origin)*[1.,-1.,-1.]
            if self.observer_policy is not None:
                radial=observer_detectability_metrics(positions,(track+origin)*[1.,-1.,-1.],station,
                    self.observer_policy,planning=True,check_ground=False)
                if not radial['passed']:continue
            try:geo=geometry(dict(name=self.name,positions=positions),dict(self.config,station=station),self.radar)
            except ValueError:continue
            checked=range_validation_frame_count(self.config,len(positions))
            result=self.screen.audit(_subset(geo,slice(0,checked)));tested+=1;passed+=int(result['passed'])
            quality=result.get('worst_quality_margin',result['worst_valley_margin_db'])
            rows.append((len(result['failed_frames'])/checked,-quality,
                dict(center_relative_planner=origin.tolist(),
                     heading=info['initial_motion_heading_planner_rad'],
                     radius=info['turn_radius_m'],turn_sign=info['turn_direction'],
                     observer_joint_risk=max(radial['per_frame_risk']) if self.observer_policy is not None else 0.)))
        rows.sort(key=lambda row:(*row[:2],row[2]['observer_joint_risk']))
        selected=[row[2] for row in rows[:SEARCH_PROFILE['relative_layout_seeds']]]
        checked=range_validation_frame_count(self.config,steps+1)
        return selected,dict(candidates=tested,all_frame_passed=passed if checked==steps+1 else None,
            validation_window_passed=passed,validation_frame_count=checked,trajectory_frame_count=steps+1,
            selected=len(selected),
            best_failed_fraction=rows[0][0] if rows else None,
            elapsed_seconds=time.perf_counter()-started)

    def begin_attempt(self, attempt):
        if attempt!=self.attempt+1:raise ValueError('Station-first attempts must replay contiguously')
        self.attempt=attempt
        self.layout=None
        replace=(self.site is None or (not self.explicit and
            (attempt-self.first_attempt>=self.route_attempt_budget or self.failed_routes>=self.route_failure_budget)))
        if not replace:return True
        self.site=None;self.last_start=None;self.failed_routes=0;self.failure_frames=[]
        self.near_route=None;self.local_trials=0
        if self.explicit:
            site=dict(self.defaults,**self.ground.validate(self.defaults))
        else:
            # The map uses planner XY; convert to NED before querying the site.
            xy=self.rng.uniform(self.lower,self.upper)*[1.,-1.]
            self.counts['position_draws']+=1
            try:position=self.ground.position(xy)
            except ValueError:
                self.counts['ground_rejections']+=1
                return False
            heading=float(self.rng.uniform(-180.,180.))
            site=dict(self.defaults,**position,heading_deg=heading)
        self.site=site;self.site_index+=1;self.first_attempt=attempt
        self.counts['valid_sites']+=1
        return True


    def snapshot(self):
        return dict(contract_sha256=self.contract,site_index=self.site_index,
            first_attempt=self.first_attempt,station=copy.deepcopy(self.site))

    def export_state(self):
        """Freeze a completed attempt; a resumed caller begins at attempt+1.

        Ground meshes and numerical-screen constants are immutable dependencies,
        rebuilt from the checked contract. Proposal state and audit counters are
        retained exactly; no historical cursor is inferred or migrated.
        """
        state=dict(format_version=STATION_STATE_VERSION,search_revision=SEARCH_STRATEGY_REVISION,
            contract_sha256=self.contract,name=self.name,seed=self.seed,
            rng_state=self.rng.bit_generator.state,
            dynamic={key:getattr(self,key) for key in self._state_fields},
            screen_statistics=None if self.screen is None else
                {key:getattr(self.screen,key) for key in _screen_counter_fields(self.screen)},
            ground_state=dict(identity=None if self.ground.ground is None else
                {key:str(getattr(self.ground.ground,key)) for key in ('vertices_path','faces_path')},
                cache_size=self.ground.cache_size,
                counters={key:getattr(self.ground,key) for key in
                    ('queries','cache_hits','ground_queries','invalid_queries')},
                cache=[[list(xy),value,error] for xy,(value,error) in self.ground.cache.items()]))
        def native(value):
            if isinstance(value,np.ndarray):return value.tolist()
            if isinstance(value,np.generic):return value.item()
            raise TypeError('Unsupported station checkpoint value: '+type(value).__name__)
        state=json.loads(json.dumps(state,allow_nan=False,default=native))
        state['state_sha256']=hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':'),
            allow_nan=False).encode()).hexdigest()
        return state

    def restore_state(self,state):
        """Restore only a complete checkpoint for this exact search contract."""
        expected={'format_version','search_revision','contract_sha256','name','seed',
                  'rng_state','dynamic','screen_statistics','ground_state','state_sha256'}
        if not isinstance(state,dict) or set(state)!=expected:
            raise ValueError('Station checkpoint is incomplete or has an unknown schema')
        state=copy.deepcopy(state)
        if (state['format_version']!=STATION_STATE_VERSION or
            state['search_revision']!=SEARCH_STRATEGY_REVISION or state['contract_sha256']!=self.contract or
            state['name']!=self.name or type(state['seed']) is not int or state['seed']!=self.seed):
            raise ValueError('Station checkpoint version/seed/episode/contract mismatch; no cursor migration')
        checksum=state.pop('state_sha256')
        try:encoded=json.dumps(state,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        except (ValueError,TypeError) as exc:raise ValueError('Invalid station checkpoint values') from exc
        if checksum!=hashlib.sha256(encoded).hexdigest():raise ValueError('Station checkpoint checksum mismatch')
        dynamic=state['dynamic']
        if not isinstance(dynamic,dict) or set(dynamic)!=set(self._state_fields):
            raise ValueError('Station checkpoint dynamic fields are incomplete')
        for key in ('site_index','first_attempt','failed_routes','local_trials'):
            if type(dynamic[key]) is not int or dynamic[key]<0:raise ValueError('Invalid checkpoint '+key)
        if type(dynamic['attempt']) is not int or dynamic['attempt'] < -1:
            raise ValueError('Invalid checkpoint attempt')
        if dynamic['first_attempt']>max(0,dynamic['attempt']):raise ValueError('Invalid checkpoint station attempt')
        counts=dynamic['counts']
        if (not isinstance(counts,dict) or set(counts)!=set(self.counts) or
            any(type(value) is not int or value<0 for value in counts.values())):
            raise ValueError('Invalid checkpoint station counters')
        for key in ('failure_frames','layouts'):
            if not isinstance(dynamic[key],list):raise ValueError('Invalid checkpoint '+key)
        if any(type(frame) is not int or frame<0 for frame in dynamic['failure_frames']):
            raise ValueError('Invalid checkpoint failure frames')
        for key in ('site','layout','near_route'):
            if dynamic[key] is not None and not isinstance(dynamic[key],dict):raise ValueError('Invalid checkpoint '+key)
        if not isinstance(dynamic['layout_scan'],dict) or not isinstance(dynamic['spectrum_failures'],dict):
            raise ValueError('Invalid checkpoint diagnostic state')
        if any(type(value) is not int or value<0 for value in dynamic['spectrum_failures'].values()):
            raise ValueError('Invalid checkpoint spectrum counters')
        last=dynamic['last_start']
        if last is not None:
            last=np.asarray(last,dtype=float)
            if last.shape!=(2,) or not np.isfinite(last).all():raise ValueError('Invalid checkpoint start position')
        screen=state['screen_statistics']
        if self.screen is None:
            if screen is not None:raise ValueError('Checkpoint spectral policy mismatch')
        elif (not isinstance(screen,dict) or set(screen)!=set(_screen_counter_fields(self.screen)) or
              any(type(value) is not int or value<0 for value in screen.values()) or
              screen['fallback_frames']>screen['frames']):
            raise ValueError('Invalid checkpoint numerical-screen counters')
        try:
            rng=np.random.default_rng();rng.bit_generator.state=state['rng_state']
        except (ValueError,TypeError,KeyError) as exc:raise ValueError('Invalid checkpoint station RNG') from exc
        ground=state['ground_state']
        if not isinstance(ground,dict) or set(ground)!= {'identity','cache_size','counters','cache'}:
            raise ValueError('Invalid checkpoint ground cache schema')
        counters=ground['counters'];keys={'queries','cache_hits','ground_queries','invalid_queries'}
        if (type(ground['cache_size']) is not int or ground['cache_size']<1 or
            not isinstance(counters,dict) or set(counters)!=keys or
            any(type(value) is not int or value<0 for value in counters.values()) or
            counters['queries']!=counters['cache_hits']+counters['ground_queries'] or
            counters['invalid_queries']>counters['queries'] or not isinstance(ground['cache'],list) or
            len(ground['cache'])>ground['cache_size']):
            raise ValueError('Invalid checkpoint ground counters/cache')
        mesh=self.ground.ground
        if mesh is None and ground['identity'] is not None:mesh=get_ground_surface()
        identity=None if mesh is None else {key:str(getattr(mesh,key)) for key in ('vertices_path','faces_path')}
        if identity!=ground['identity']:raise ValueError('Checkpoint ground source differs')
        cache=OrderedDict()
        for row in ground['cache']:
            if not isinstance(row,list) or len(row)!=3:raise ValueError('Invalid checkpoint ground cache entry')
            xy,value,error=row;xy=np.asarray(xy,dtype=float)
            if (xy.shape!=(2,) or not np.isfinite(xy).all() or tuple(xy) in cache or
                (error is None and (type(value) not in (int,float) or not np.isfinite(value))) or
                (error is not None and (not isinstance(error,str) or value is not None))):
                raise ValueError('Invalid checkpoint cached ground value')
            cache[tuple(map(float,xy))]=(value,error)
        for key in self._state_fields:setattr(self,key,dynamic[key])
        self.last_start=last;self.rng=rng
        self.ground.ground=mesh;self.ground.cache_size=ground['cache_size'];self.ground.cache=cache
        for key,value in counters.items():setattr(self.ground,key,value)
        if self.screen is not None:
            for key,value in screen.items():setattr(self.screen,key,value)

    def station_for_candidate(self):
        return copy.deepcopy(self.site)

    def validate_resolved_station(self,station):
        expected=self.station_for_candidate()
        if station.get('handover') is not None:
            raise RuntimeError('Station planning accepts one fixed station per episode')
        if any(station[key]!=expected[key] for key in ('position_ned_m','heading_deg')):
            raise RuntimeError('Station-first validation moved the fixed station')

    def statistics(self):
        return dict(method=SEARCH_STRATEGY_REVISION,sampling='continuous_uniform_map_xy_then_ground_rejection',
            map_lower_xy_planner=self.lower.tolist(),map_upper_xy_planner=self.upper.tolist(),
            fixed_external_station=self.explicit,route_attempts_per_site=self.route_attempt_budget,
            full_route_failures_per_site=self.route_failure_budget,**self.counts,
            spectral_validation_frame_limit=self.config.get('range_separation',{}).get('validation_frame_limit'),
            backend_manifest=copy.deepcopy(self.backend_manifest),
            numerical_screen=self.screen.statistics() if self.screen else None,
            relative_layout_scan=self.layout_scan,spectrum_failure_counts=dict(self.spectrum_failures),
            active_site=self.snapshot())

    def rejected_route(self, failed_frames):
        self.failed_routes+=1
        self.failure_frames=list(failed_frames)

    def _route_rng(self, attempt):
        return np.random.default_rng(np.random.SeedSequence([self.seed,self.site_index,int(attempt),0x52414452]))

    def start_xy(self, attempt, sampled, lower, upper):
        rng=self._route_rng(attempt)
        xy=np.asarray(self.site['position_ned_m'])[:2]*[1.,-1.]
        heading=-math.radians(self.site['heading_deg'])
        az=self.spec['observer_initial_azimuth_rad']
        observer_offset=self.spec['initial_distance_m']*np.array([math.cos(az),math.sin(az)])
        if self.near_route is not None and self.local_trials<SEARCH_PROFILE['local_route_trials']:
            self.local_trials+=1;self.counts['local_route_proposals']+=1
            self.layout=dict(self.near_route)
            self.layout['heading']+=float(rng.uniform(-.025,.025))
            self.layout['height']+=float(rng.uniform(-.5,.5))
            self.layout['radius']=float(np.clip(self.layout['radius']+rng.uniform(-25.,25.),1000.,1500.))
            proposed=np.asarray(self.layout['start'])+rng.uniform(-.75,.75,2)
            if np.all(proposed>=lower) and np.all(proposed<=upper):
                self.last_start=proposed.copy();return proposed
            self.layout=None
        if self.layouts and attempt%4!=0:
            layout=self.layouts[int(rng.integers(len(self.layouts)))]
            c,s=math.cos(heading),math.sin(heading);rotation=np.array([[c,-s],[s,c]])
            relative=np.asarray(layout['center_relative_planner'])
            proposed=xy+rotation@relative[:2]+observer_offset+rng.uniform(-5.,5.,2)
            if np.all(proposed>=lower) and np.all(proposed<=upper):
                self.layout=dict(heading=layout['heading']+heading,
                    radius=layout['radius'] or 1250.,turn_sign=layout['turn_sign'],
                    height=-self.site['position_ned_m'][2]+relative[2]+rng.uniform(-2.,2.))
                self.last_start=proposed.copy();return proposed
        # Propose the group's initial centre in the site's forward half-disk,
        # then derive the observer start. Altitude and full 3D checks follow.
        for _ in range(16):
            radius=self.range_limit*math.sqrt(float(rng.random()))
            angle=heading+float(rng.uniform(-math.pi/2.,math.pi/2.))
            proposed=xy+radius*np.array([math.cos(angle),math.sin(angle)])+observer_offset
            if np.all(proposed>=lower) and np.all(proposed<=upper):break
        else:
            # Broad fallback retains exploration, without moving the station.
            proposed=np.asarray(sampled)
        self.last_start=np.asarray(proposed).copy()
        return proposed

    def motion(self, attempt, heading, radius):
        if self.config.get('radar_dataset_policy')=='unconstrained_detection_v1':
            return float(math.atan2(math.sin(heading),math.cos(heading))),radius
        if self.layout is not None:return self.layout['heading'],self.layout['radius']
        rng=self._route_rng(attempt)
        if self.last_start is not None and attempt%4!=0:
            az=self.spec['observer_initial_azimuth_rad']
            center=self.last_start-self.spec['initial_distance_m']*np.array([math.cos(az),math.sin(az)])
            radial=center-np.asarray(self.site['position_ned_m'])[:2]*[1.,-1.]
            angle=math.atan2(radial[1],radial[0])
            if self.observer_policy is not None:
                # Explore radial and side-looking layouts; no one-dimensional
                # distance gap is required or privileged as a pass condition.
                offset=float(rng.uniform(math.radians(20),math.radians(110)))
                heading=angle+int(rng.choice([-1,1]))*offset
            else:heading=angle+int(rng.choice([-1,1]))*math.pi/2.+float(rng.uniform(-math.pi/6.,math.pi/6.))
        return float(math.atan2(math.sin(heading),math.cos(heading))),radius

    def altitude(self, sampled, lower, upper):
        value=self.layout['height'] if self.layout is not None else sampled
        return float(np.clip(value,lower,upper))

    def turn_sign(self, sampled):
        return (self.layout.get('turn_sign') or sampled) if self.layout is not None else sampled


    def quick_check(self, positions, navigation_steps, route_parameters=None,observer_positions=None):
        trajectory=_complete_trajectory(dict(name=self.name,positions=np.asarray(positions,float)))
        if self.observer_policy is not None:
            if observer_positions is None:raise ValueError('Enabled observer policy requires the complete body trajectory')
            if not self.explicit:
                points=np.concatenate([np.asarray(positions).reshape(-1,3),np.asarray(observer_positions)])
                dt=self.observer_policy['geometry']['rf_instrument']['frame_interval_s']
                tail=(self.observer_policy['geometry']['rf_instrument']['iq_shape'][0]-1)*self.observer_policy['geometry']['rf_instrument']['pulse_interval_s']
                velocity=np.diff(observer_positions,axis=0)/dt
                pulse_end=np.asarray(observer_positions)+np.vstack([velocity,velocity[-1]])*tail
                interval=_heading_interval(np.vstack([points[:,:2],pulse_end[:,:2]]),np.asarray(self.site['position_ned_m'])[:2])
                if interval is not None:self.site['heading_deg']=math.degrees(interval[0])
            self.counts['observer_geometry_checks']+=1
            radial=observer_detectability_metrics(positions,observer_positions,self.site,self.observer_policy,planning=True)
            if not radial['passed']:
                self.counts['observer_geometry_rejections']+=1;self.failure_frames=radial['failed_frames']
                return False,'observer_physical_geometry'
        try:geo=geometry(trajectory,dict(self.config,station=self.site),self.radar)
        except ValueError:
            self.counts['range_heading_rejections']+=1
            return False,'station_geometry'
        if self.screen is None:return True,None
        frames=range_validation_frame_count(self.config,len(positions))
        centers=np.asarray(positions)[:frames].mean(axis=1)
        motion=np.diff(centers,axis=0)
        headings=np.arctan2(motion[:,1],motion[:,0])
        turns=np.abs(np.angle(np.exp(1j*np.diff(headings))))
        indices={0,frames//2,frames-1,min(navigation_steps,frames-1),
                 int(np.argmin(np.ptp(geo['ranges'][:frames],axis=1)))}
        if len(turns) and turns.max()>1e-7:indices.add(int(np.argmax(turns))+1)
        indices.update(i for i in self.failure_frames[:3] if 0<=i<frames)
        indices=sorted(indices)
        self.counts['key_frame_checks']+=1
        result=self.screen.audit(_subset(geo,indices))
        if not result['passed']:
            self.counts['key_frame_rejections']+=1
            self.failure_frames=[indices[i] for i in result['failed_frames']]
            reason='station_key_frames'
        else:
            self.counts['full_frame_checks']+=1
            # Reuse only these exact same-candidate rows. Nearby positions are
            # not interchangeable because coherent phase changes the spectrum.
            rows=[None]*frames
            for row in result['rows']:
                frame=indices[row['frame_idx']];rows[frame]=dict(row,frame_idx=frame)
            remaining=[frame for frame,row in enumerate(rows) if row is None]
            if remaining:
                extra=self.screen.audit(_subset(geo,remaining))
                for row in extra['rows']:
                    frame=remaining[row['frame_idx']];rows[frame]=dict(row,frame_idx=frame)
            self.counts['reused_spectral_frames']+=len(indices)
            result=summarize_rows(rows,geo['ranges'][:frames])
            if result['passed']:return True,None
            self.counts['full_frame_rejections']+=1
            self.failure_frames=list(result['failed_frames'])
            reason='station_full_frames'
        for key,value in result.get('failure_counts',{}).items():
            self.spectrum_failures[key]=self.spectrum_failures.get(key,0)+value
        # Refine whole legal route parameters, never individual frame positions.
        # Keep a seed for at most a bounded number of proposals even if later map
        # or camera checks fail, so a near spectral solution cannot trap search.
        near=len(result['failed_frames'])/result['frames']<=SEARCH_PROFILE['near_failed_fraction']
        score=(len(result['failed_frames'])/result['frames'],
               -result.get('worst_quality_margin',result['worst_valley_margin_db']))
        if (near and route_parameters is not None and
            (self.near_route is None or score<tuple(self.near_route['score']))):
            self.near_route=dict(route_parameters,score=score);self.local_trials=0
        return False,reason


def rebuild_pose_policy():
    """Additional empirical pose check; the formal range/noise gates are unchanged."""
    return dict(version='empirical_float32_cm_roundtrip_v1',
        position_model='float32(float32(float32(ned_m)*float32(100))*float32(0.01))',
        trajectory_scope='complete_positions_before_world_velocity',
        range_scope='frozen_range_separation_policy',
        noiseless_gate='unchanged_original',noisy_gate='unchanged_original_seeded_iq',
        limitation='Empirical simulator roundtrip candidate; actual-capture validation remains required')


def quantize_rebuild_positions(positions):
    """Model the observed metre/cm float32 roundtrip, including every rounding."""
    values=np.asarray(positions,dtype=float)
    if (values.ndim!=3 or values.shape[0]<2 or values.shape[2]!=3
            or not np.isfinite(values).all()):
        raise ValueError('Pose roundtrip needs complete finite trajectory positions')
    rounded=np.asarray(values,dtype=np.float32)
    rounded=np.multiply(rounded,np.float32(100.),dtype=np.float32)
    rounded=np.multiply(rounded,np.float32(.01),dtype=np.float32)
    return rounded.astype(float)


def _pose_precision_preflight(config,trajectory,radar,site,repair_policy):
    if repair_policy!=rebuild_pose_policy():
        raise ValueError('Unknown or modified pose precision preflight policy')
    if site.get('handover'):
        raise ValueError('Empirical pose preflight currently requires one fixed station')
    rounded=dict(trajectory,positions=quantize_rebuild_positions(trajectory['positions']))
    per=episode_config(config,rounded)
    per['station']=copy.deepcopy(site)
    checked=range_validation_frame_count(config,len(rounded['positions']))
    report=dict(policy=copy.deepcopy(repair_policy),passed=False,
        frames=len(rounded['positions']),spectral_validation_frame_count=checked,
        maximum_position_delta_m=float(np.max(np.abs(
            rounded['positions']-np.asarray(trajectory['positions'],float)))),
        geometry_passed=False,noiseless_passed=False,noisy_frames_tested=0,
        failed_frames=[],failure_reason=None)
    try:geo=geometry(rounded,per,radar)
    except ValueError as exc:
        report.update(failure_reason='pose_roundtrip_physics',error=str(exc))
        return report
    report['geometry_passed']=True
    result=audit(per,_subset(geo,slice(0,checked)),radar)
    report['noiseless_summary']={key:value for key,value in result.items() if key!='rows'}
    report['noiseless_passed']=bool(result['passed'])
    if not result['passed']:
        report.update(failure_reason='pose_roundtrip_spectrum',
            failed_frames=list(result['failed_frames']),
            failed_frame_details=[row for row in result['rows'] if not row['passed']])
        return report
    for index in range(checked):
        report['noisy_frames_tested']+=1
        try:
            iq,_=frame_signal(rounded,index,per,radar,geo)
            del iq
        except ValueError as exc:
            if 'noisy IQ failed two-range-peak gate' not in str(exc):raise
            report.update(failure_reason='pose_roundtrip_noisy_iq',failed_frames=[index],error=str(exc))
            return report
    report['passed']=True
    return report


def resolve_joint_station(config,trajectory,candidate_budget=1200,refinement_budget=300,seed=0,
                          ground=None,failure_frames=None,repair_policy=None,mixed_candidate_budget=None):
    if (type(candidate_budget) is not int or candidate_budget<1 or type(refinement_budget) is not int or refinement_budget<0):
        raise ValueError('Station search budgets must be positive/nonnegative integers')
    if (mixed_candidate_budget is not None and
            (type(mixed_candidate_budget) is not int or not 1<=mixed_candidate_budget<=OBSERVER_MIXED_STATIONS_PER_ROUTE)):
        raise ValueError('Explicit mixed-station budget must be within the existing per-route limit')
    started=time.perf_counter();timing={key:0. for key in ('candidate_generation','geometry_and_spectra',
        'local_refinement','noisy_preflight','pose_precision_preflight','final_validation')};active=[None,started]
    def stage(name):
        now=time.perf_counter()
        if active[0] is not None:timing[active[0]]+=now-active[1]
        active[:]=[name,now]
    if repair_policy is not None and repair_policy!=rebuild_pose_policy():
        raise ValueError('Unknown or modified empirical pose preflight policy')
    validate_fixed_station_planning(config,trajectory.get('name'))
    config,radar=resolve_config(config,[]);p=policy(config)
    observer_policy=observer_detectability_policy(config)
    proposal_strategy='legacy_l2_40m' if int(seed)%2 else 'window_detector_10m'
    noisy_budget=min(candidate_budget,OBSERVER_MIXED_STATIONS_PER_ROUTE) if observer_policy is not None else SEARCH_PROFILE['noisy_candidate_budget']
    if mixed_candidate_budget is not None:noisy_budget=min(noisy_budget,mixed_candidate_budget)
    if repair_policy is not None and p is None:
        raise ValueError('Rebuild pose preflight requires the original range-separation gate')
    positions=np.asarray(trajectory['positions'],float)
    if positions.ndim!=3 or positions.shape[0]<2 or positions.shape[1]<2 or positions.shape[2]!=3 or not np.isfinite(positions).all():
        raise ValueError('Joint search requires at least two finite frames and targets in NED')
    trajectory=_complete_trajectory(trajectory);name=trajectory['name'];frames=len(positions)
    if observer_policy is not None and 'observer_positions' not in trajectory:
        raise ValueError('Joint station search requires full observer body positions for detectability')
    observer_required=_observer_required(config)
    scene_policy=station_sampling_policy(config)
    if trajectory.get('station_sampling_policy') is not None and trajectory['station_sampling_policy']!=scene_policy:
        raise ValueError('Frozen trajectory/config station sampling policies differ')
    if config.get('radar_dataset_policy')=='unconstrained_detection_v1':
        if observer_required or p is not None:
            raise ValueError('Diagnostic dataset policy cannot enable radar detection/peak acceptance')
        proposal_strategy='physical_feasible_random'
    score_context=_detector_score_context(trajectory,config) if observer_required else None
    checked=range_validation_frame_count(config,frames)
    station=dict(config['station_defaults'],**config.get('stations',{}).get(name,{}))
    # A repair may search stationary sites after solving the route. accept()
    # applies the unchanged pose-precision preflight separately to each site;
    # the selected site still remains fixed throughout the whole episode.
    resolve_station(copy.deepcopy(station),trajectory)
    checker=ground if isinstance(ground,StationGround) else StationGround(ground)
    screening=_planning_screen(config,radar) if p else None
    frame_cache=_ExactFrameScreenCache(screening,SPECTRAL_FRAME_CACHE_MAX_ROWS) if screening else None
    observer_failed_sites=set();observer_failure_priority=[]
    observer_feedback=dict(policy='failed_frames_soft_seed_rank_interleaved_scales_v1',
        failed_station_count=0,failure_frame_priority=observer_failure_priority,
        seed_reranks=0,interleaved_local_proposals=0,local_scale_counts={})
    report=dict(method=SEARCH_STRATEGY_REVISION,candidate_budget=candidate_budget,refinement_budget=refinement_budget,
        backend_manifest=planning_backend_manifest(),
        seed=int(seed),candidates_tested=0,refinements_tested=0,full_audits=0,geometry_rejected=0,
        reference_final_audits=0,reference_final_rejections=0,noisy_candidates_tested=0,noisy_frames_tested=0,
        noisy_rejections=[],mixed_fft_frames_tested=0,mixed_fft_runtime_s=0.,
        mixed_transform_frames_executed=0,mixed_detect_frames_executed=0,observer_trials=[],
        failed_frames=None,passed=False,quality_gate_enabled=p is not None,
        frames=frames,spectral_validation_frame_count=checked,effective_noisy_candidate_budget=noisy_budget,
        proposal_portfolio='route_search_seed_parity_v1',route_search_seed=int(seed),
        proposal_seed_parity=int(seed)%2,proposal_strategy=proposal_strategy,
        per_route_mixed_station_limit=OBSERVER_MIXED_STATIONS_PER_ROUTE,
        group_noisy_gate_execution=('disabled' if p is None else 'shared_mixed_fft_frame_signal' if observer_required else 'dedicated_group_prefix'),
        group_noisy_gate_delegated_to_mixed_fft=bool(p and observer_required),
        observer_detection_required=observer_required,
        radar_dataset_policy=config.get('radar_dataset_policy','legacy_qualified'),
        group_noisy_gate_checked_frames=[],group_noisy_gate_complete=False,
        search_profile=copy.deepcopy(SEARCH_PROFILE),failure_reason=None,
        repair_policy=copy.deepcopy(repair_policy),pose_precision_checks=[],
        screening_frame_cache=frame_cache.statistics if frame_cache else None,
        observer_failure_feedback=observer_feedback,
        geometry_proposal_search=score_context['statistics'] if score_context else None,
        mixed_station_budget_by_stage=dict(global_search=0,local_refinement=0,fixed_station=0))
    if config.get('radar_dataset_policy')=='unconstrained_detection_v1':
        report.update(proposal_portfolio='physical_feasible_random_v1',proposal_seed_parity=None,
            effective_noisy_candidate_budget=0,spectral_validation_frame_count=0,
            diagnostic_frame_count=frames,radar_diagnostic_execution='after_generation_all_frames',
            observer_detectability=dict(required=False,acceptance_required=False,
                status='not_executed_at_planning',diagnostic_scope='all_frames',frames=frames,
                frames_checked=0,all_frames_checked=False,policy=copy.deepcopy(observer_policy),
                interpretation='Planning enforces physical geometry only; actual mixed-IQ FFT diagnostics run after generation'))
    anchors=sorted({0,checked//2,checked-1});priority=[]
    for value in failure_frames or []:
        if type(value) is int and 0<=value<checked and value not in priority:priority.append(value)
    seeds=[];best_quick=[None];audited=set();rng=np.random.default_rng(seed)
    def status():
        stage(None);report['ground']=checker.statistics()
        report['numerical_screen']=screening.statistics() if screening else None
        report['timing_seconds']=dict(timing,total=time.perf_counter()-started)
    def fail(reason,**values):
        report.update(values,failure_reason=reason)
        best=seeds[0] if seeds else best_quick[0]
        if best is not None:
            _,site,result=best
            report.update(best_station=copy.deepcopy(site),failed_frames=list(result['failed_frames']),
                worst_valley_margin_db=result.get('worst_valley_margin_db'),min_range_span_m=result.get('min_range_span_m'))
        if report['noisy_rejections'] and not report.get('failed_frames'):
            report['failed_frames']=report['noisy_rejections'][-1]['failed_frames']
        if report['pose_precision_checks'] and not report['pose_precision_checks'][-1]['passed']:
            precision=report['pose_precision_checks'][-1]
            report.update(failure_reason=precision['failure_reason'],
                failed_frames=list(precision['failed_frames']))
        status();raise StationSearchExhausted(report)
    def make_geometry(proposed):
        if scene_policy is not None:
            measured=station_sampling_metrics(trajectory,proposed,scene_policy)
            if not measured['passed']:
                report['geometry_rejected']+=1;report['station_sampling']=measured
                report['failed_frames']=measured['failed_frames'];return None
        if observer_policy is not None:
            radial=observer_detectability_metrics(positions,trajectory['observer_positions'],proposed,observer_policy,planning=True)
            if not radial['passed']:
                report['geometry_rejected']+=1
                report['observer_geometry']=radial
                report['failed_frames']=radial['failed_frames']
                return None
        try:return geometry(trajectory,dict(config,station=proposed),radar)
        except ValueError:
            report['geometry_rejected']+=1;return None
    def site_key(site):
        return tuple(site['position_ned_m'])+(site['heading_deg'],)
    def screen(site,geo,indices=None,full=False):
        indices=list(range(checked)) if indices is None else indices
        result=frame_cache.audit(site,geo,indices)
        if full and result['passed']:
            result=audit(config,_subset(geo,slice(0,checked)),radar);report['reference_final_audits']+=1
            if not result['passed']:report['reference_final_rejections']+=1
        return result
    def seed_rank(site,result):
        quality=_score(result)
        if observer_required and observer_failed_sites:
            site.update(_detector_proposal_score(trajectory,config,radar,site,observer_policy,context=score_context))
            site['score_reference']='current_station'
            # A measured failure is a soft search preference, never a spatial
            # exclusion: centimetre-scale moves can change coherent phases.
            return (quality[0],int(site_key(site) in observer_failed_sites),
                    -site.get('joint_proposal_score',0.),*quality[1:])
        return (quality if proposal_strategy=='legacy_l2_40m' else
                (quality[0],-site.get('joint_proposal_score',0.),*quality[1:]))
    def remember(site,result):
        saved_site=copy.deepcopy(site)
        seeds.append((seed_rank(saved_site,result),saved_site,result));seeds.sort(key=lambda item:item[0])
        unique=[]
        for entry in seeds:
            if any(np.linalg.norm(np.asarray(entry[1]['position_ned_m'])-old[1]['position_ned_m'])<1.
                   and abs((entry[1]['heading_deg']-old[1]['heading_deg']+180)%360-180)<2. for old in unique):continue
            unique.append(entry)
            if len(unique)>=SEARCH_PROFILE['local_seed_count']:break
        seeds[:]=unique
        for i in result['failed_frames']:
            if i not in priority:priority.insert(0,i)
        del priority[8:]
    def accept(site,result,geo):
        previous_stage=active[0];stage('final_validation')
        site=dict(site,**checker.validate(site));resolved=copy.deepcopy(config)
        if scene_policy is not None:
            measured=station_sampling_metrics(trajectory,site,scene_policy)
            if not measured['passed']:raise RuntimeError('Final station sampling geometry changed after screening')
            report['station_sampling']=measured
            site.update(station_sampling_policy=copy.deepcopy(scene_policy),station_sampling=copy.deepcopy(measured))
        if observer_policy is not None:
            radial=observer_detectability_metrics(positions,trajectory['observer_positions'],site,observer_policy,planning=True)
            if not radial['passed']:raise RuntimeError('Final observer geometry changed after screening')
            report['observer_geometry']=radial
        resolved.setdefault('stations',{})[name]=site
        resolved,_=resolve_config(resolved,[trajectory])
        if p:
            if report['noisy_candidates_tested']>=noisy_budget:
                stage(previous_stage);return None
            stage('noisy_preflight');report['noisy_candidates_tested']+=1
            budget_stage=('fixed_station' if station['position_ned_m'] is not None else
                          'local_refinement' if previous_stage=='local_refinement' else 'global_search')
            report['mixed_station_budget_by_stage'][budget_stage]+=1
            if not observer_required:
                per=episode_config(resolved,trajectory)
                for i in range(checked):
                    report['noisy_frames_tested']+=1
                    try:
                        iq,_=frame_signal(trajectory,i,per,radar,geo);del iq
                    except ValueError as exc:
                        if 'noisy IQ failed two-range-peak gate' not in str(exc):raise
                        report['noisy_rejections'].append(dict(failed_frames=[i],error=str(exc),station_position_ned_m=site['position_ned_m']))
                        if i not in priority:priority.insert(0,i)
                        stage(previous_stage);return None
                    report['group_noisy_gate_checked_frames'].append(i)
                report['group_noisy_gate_complete']=True
        if repair_policy is not None:
            stage('pose_precision_preflight')
            precision=_pose_precision_preflight(resolved,trajectory,radar,site,repair_policy)
            report['pose_precision_checks'].append(precision)
            if not precision['passed']:
                for index in precision['failed_frames']:
                    if index not in priority:priority.insert(0,index)
                stage(previous_stage);return None
        if observer_required:
            from observer_detectability import evaluate_observer_fft
            risk_priority=observer_risk_frames(radial,observer_policy,trajectory.get('tracking_start_frame'))
            if site.get('geometry_worst_frame') is not None:
                risk_priority=[site['geometry_worst_frame']]+risk_priority
            risk_priority=list(dict.fromkeys(observer_failure_priority+risk_priority))
            qc=evaluate_observer_fft(trajectory,resolved,site,frame_indices=risk_priority,early_exit=True,policy=observer_policy)
            report['observer_detectability']=qc
            report['mixed_fft_frames_tested']+=qc.get('frames_checked',0)
            report['mixed_transform_frames_executed']+=qc.get('executed_transform_frames',qc.get('frames_checked',0))
            report['mixed_detect_frames_executed']+=qc.get('executed_detect_frames',qc.get('frames_checked',0))
            report['mixed_fft_runtime_s']+=qc.get('runtime_s',{}).get('total_s',0.)
            report['observer_trials'].append(dict(candidate_index=len(report['observer_trials'])+1,
                station_position_ned_m=copy.deepcopy(site['position_ned_m']),heading_deg=site['heading_deg'],
                proposal={k:copy.deepcopy(v) for k,v in site.items() if k.startswith('proposal_') or k in ('joint_proposal_score','score_reference')},
                checked_frame_indices=copy.deepcopy(qc.get('checked_frame_indices',[])),
                frames_checked=qc.get('frames_checked',0),passed=qc['passed'],all_frames_checked=qc.get('all_frames_checked',False),
                executed_transform_frames=qc.get('executed_transform_frames',qc.get('frames_checked',0)),
                executed_detect_frames=qc.get('executed_detect_frames',qc.get('frames_checked',0)),
                failure_reasons=copy.deepcopy(qc.get('failure_reasons',[])),
                worst_frame=copy.deepcopy(qc.get('worst_frame')),runtime_s=qc.get('runtime_s',{}).get('total_s',0.)))
            if p:
                # mixed_frame calls this exact frame_signal gate on the same
                # seed/noise before adding the clean observer. An early reject
                # need not synthesize the unused prefix; an accepted candidate
                # must still visit every frame and hence every required prefix.
                prefix=sorted(i for i in qc.get('checked_frame_indices',[]) if i<checked)
                report['group_noisy_gate_checked_frames']=prefix
                report['noisy_frames_tested']+=len(prefix)
                group_fail=any('formal_signal_generation_failed' in row.get('failure_reasons',[])
                              for row in qc.get('frame_results',[]) if row['frame_idx']<checked)
                report['group_noisy_gate_complete']=prefix==list(range(checked)) and not group_fail
            if not qc['passed'] or not qc.get('all_frames_checked',False):
                report['noisy_rejections'].append(dict(failed_frames=qc['failed_frames'],error='observer_mixed_fft_detectability'))
                observer_failed_sites.add(site_key(site))
                observer_feedback['failed_station_count']=len(observer_failed_sites)
                for index in reversed(qc.get('failed_frames',[])):
                    if 0<=index<frames:
                        if index in observer_failure_priority:observer_failure_priority.remove(index)
                        observer_failure_priority.insert(0,int(index))
                del observer_failure_priority[OBSERVER_MIXED_STATIONS_PER_ROUTE:]
                seeds[:]=[(seed_rank(saved,result),saved,result) for _,saved,result in seeds]
                seeds.sort(key=lambda item:item[0]);observer_feedback['seed_reranks']+=1
                stage(previous_stage);return None
            resolved['observer_detectability']=copy.deepcopy(qc['policy'])
        report.update(passed=True,failed_frames=[],frames=frames,failure_reason=None,
            min_range_span_m=result.get('min_range_span_m'),min_peak_separation_m=result.get('min_peak_separation_m'),
            min_valley_depth_db=result.get('min_valley_depth_db'))
        status()
        # Timings are runtime diagnostics, never instrument/fingerprint inputs.
        if station['position_ned_m'] is None:
            site['range_separation_selection']=copy.deepcopy({k:v for k,v in report.items() if k!='timing_seconds'})
            resolved['stations'][name]=site
        return resolved,copy.deepcopy(report)
    stage('geometry_and_spectra')
    if station['position_ned_m'] is not None:
        site=dict(station,**checker.validate(station));report['best_station']=copy.deepcopy(site)
        geo=make_geometry(site)
        if geo is None:fail('fixed_site_geometry',fixed_site=True)
        result=audit(dict(config,station=site),_subset(geo,slice(0,checked)),radar) if p else dict(passed=True,failed_frames=[])
        if p:
            report['reference_final_audits']+=1
            report['range_spectrum']={key:value for key,value in result.items() if key!='rows'}
            report['range_spectrum']['failed_frame_details']=[row for row in result['rows'] if not row['passed']]
        if not result['passed']:
            report.update(failed_frames=result['failed_frames']);fail('fixed_site_spectrum',fixed_site=True)
        report['fixed_site']=True
        accepted=accept(site,result,geo)
        if accepted:return accepted
        fail('fixed_site_noisy_iq')
    stage('candidate_generation')
    candidates,pool_size,domain=_candidates(trajectory,config,station,radar,rng,candidate_budget,checker,
        proposal_strategy=proposal_strategy,score_context=score_context)
    if observer_required:
        candidates,report['geometry_shortlist']=_geometry_shortlist(
            candidates,trajectory,config,radar,observer_policy,score_context)
    domain=dict(domain,proposal_strategy=proposal_strategy,route_search_seed=int(seed))
    report.update(candidate_count=pool_size,candidate_domain=domain if isinstance(domain,dict) else {'method':'injected'})
    effective=_search_policy(trajectory,config);limit=C*config['iq_shape'][1]/(2*radar.bandwidth_hz)
    report['effective_search_margins_m']=[m for m in effective['search_margins_m'] if m<limit]
    report['pruned_search_margins_m']=[m for m in effective['search_margins_m'] if m>=limit]
    if not candidates:fail('no_ground_range_heading_candidates')
    stage('geometry_and_spectra');wave=[];far_stop=False
    max_global=min(candidate_budget,SEARCH_PROFILE['global_near_limit'])
    report['effective_global_budget']=max_global
    def full_candidate(site,geo):
        key=tuple(site['position_ned_m'])+(site['heading_deg'],)
        if key in audited:return None
        audited.add(key);report['full_audits']+=1
        result=screen(site,geo,full=True);remember(site,result)
        if result['passed']:
            accepted=accept(site,result,geo)
            if accepted:return accepted
        return None
    def finish_quick_wave():
        nonlocal wave
        pending=wave;wave=[]
        results=frame_cache.audit_many(pending)
        ranked=[]
        for (proposed,geo,indices),result in zip(pending,results):
            entry=(_score(result),proposed,result)
            if best_quick[0] is None or entry[0]<best_quick[0][0]:best_quick[0]=entry
            ranked.append((len(result['failed_frames'])/len(indices),-result['worst_valley_margin_db'],proposed,geo,result))
        ranked.sort(key=lambda item:(item[0],-item[2].get('joint_proposal_score',0.),item[1]))
        for _,_,site,full_geo,_ in ranked[:SEARCH_PROFILE['full_audits_per_wave']]:
            accepted=full_candidate(site,full_geo)
            if accepted:return accepted
            if report['noisy_candidates_tested']>=noisy_budget:break
        return None
    for proposed in candidates[:max_global]:
        report['candidates_tested']+=1;geo=make_geometry(proposed)
        if geo is None:continue
        if not p:
            return accept(proposed,dict(min_range_span_m=float(np.ptp(geo['ranges'],axis=1).min())),geo)
        indices=list(dict.fromkeys(priority[:3]+anchors+[int(np.argmin(np.ptp(geo['ranges'][:checked],axis=1)))]))
        # No quick result updates priority. Freeze each request now and batch
        # only until the existing wave boundary, before any full audit/feedback.
        wave.append((proposed,geo,indices))
        if len(wave)<SEARCH_PROFILE['quick_wave_size'] and report['candidates_tested']<min(len(candidates),max_global):continue
        accepted=finish_quick_wave()
        if accepted:return accepted
        if report['noisy_candidates_tested']>=noisy_budget:break
        if report['candidates_tested']>=SEARCH_PROFILE['global_far_limit'] and seeds:
            best=seeds[0][2]
            if len(best['failed_frames'])/checked>.75 and best['worst_valley_margin_db']<SEARCH_PROFILE['far_valley_margin_db']:
                far_stop=True;break
    report['global_early_stop']=far_stop
    if wave and not far_stop and report['noisy_candidates_tested']<noisy_budget:
        accepted=finish_quick_wave()
        if accepted:return accepted
    if not seeds and best_quick[0] is not None:
        accepted=full_candidate(best_quick[0][1],make_geometry(best_quick[0][1]))
        if accepted:return accepted
    if not seeds:fail('all_candidates_rejected_by_geometry')
    best=seeds[0][2]
    near=(len(best['failed_frames'])/checked<=SEARCH_PROFILE['near_failed_fraction']
          or best['worst_valley_margin_db']>=SEARCH_PROFILE['near_valley_margin_db'])
    local_budget=refinement_budget if near else min(refinement_budget,max(1,refinement_budget//5))
    if observer_required:local_budget=min(local_budget,SEARCH_PROFILE['geometry_local_limit'])
    report['local_geometry_deferred']=0
    report['effective_refinement_budget']=local_budget
    stage('local_refinement')
    for trial in range(local_budget):
        if report['noisy_candidates_tested']>=noisy_budget:break
        report['refinements_tested']+=1;_,base,base_result=seeds[trial%len(seeds)]
        scales=SEARCH_PROFILE['local_position_scales_m'];scale=scales[(trial//max(1,len(seeds)))%len(scales)]
        if observer_required and site_key(base) in observer_failed_sites:
            # With eight seeds, the old schedule spent its entire first sweep
            # at .15 m. Interleave the same frozen scales after measured FFT
            # failures without drawing extra random values or increasing work.
            scale=scales[observer_feedback['interleaved_local_proposals']%len(scales)]
            observer_feedback['interleaved_local_proposals']+=1
            scale_key=str(scale)
            observer_feedback['local_scale_counts'][scale_key]=observer_feedback['local_scale_counts'].get(scale_key,0)+1
        xy=np.asarray(base['position_ned_m'])[:2]+rng.uniform(-1.,1.,2)*scale
        domain_points=score_context['domain_points'] if score_context is not None else positions.reshape(-1,3)
        interval=_heading_interval(domain_points[:,:2],xy)
        if interval is None:continue
        try:position=checker.position(xy)
        except ValueError:continue
        center,half=interval;wanted=math.radians(base['heading_deg']+rng.uniform(-1.,1.)*min(SEARCH_PROFILE['local_heading_max_deg'],scale))
        delta=(wanted-center+np.pi)%(2*np.pi)-np.pi
        heading=math.degrees(center+np.clip(delta,-half,half))%360
        proposed=dict(base,**position,heading_deg=float(heading))
        if observer_required:
            proposed.update(_detector_proposal_score(trajectory,config,radar,proposed,observer_policy,context=score_context))
            proposed['score_reference']='current_station'
            separation=_geometry_priority(trajectory,config,radar,proposed,observer_policy,score_context)
            # Retain one in eight weak proposals for coherent/near-boundary
            # exploration; geometric proxies must never become acceptance gates.
            if separation<SEARCH_PROFILE['geometry_min_separation'] and trial%8:
                report['local_geometry_deferred']+=1
                continue
        geo=make_geometry(proposed)
        if geo is None:continue
        indices=list(dict.fromkeys(priority[:3]+base_result['failed_frames'][:4]+anchors))
        quick=screen(proposed,geo,indices)
        if len(quick['failed_frames'])>len(base_result['failed_frames'])+1:continue
        accepted=full_candidate(proposed,geo)
        if accepted:return accepted
    fail('noisy_preflight_budget_exhausted' if report['noisy_candidates_tested']>=noisy_budget
         else 'adaptive_far_search_exhausted' if far_stop else 'bounded_search_exhausted')
