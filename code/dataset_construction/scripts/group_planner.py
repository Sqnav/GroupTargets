#!/usr/bin/env python3
"""Generate randomized, obstacle-checked direct-pose City10 scenarios.

All movement distances and sampling ranges come from the frozen motion policy.
No simulator is launched by this module.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
# The clear-approach implementation imports these shared classes by module
# name. A CLI launch must not load a second copy with different class identity.
if __name__ == '__main__':
    sys.modules['group_planner']=sys.modules[__name__]
import time
from pathlib import Path
from functools import lru_cache
import numpy as np
from tqdm import tqdm
from plan_validation import validate_plan,motion_parameters,MOTION_POLICY_VERSION
from uav_assets import plan_asset_spec,reference_from_metadata
from formation_counts import formation_counts, formation_member_choices, STRUCTURES
from formation_spacing import POLICY as SPACING_POLICY,GEOMETRY_VERSION,SPACING_M,sampling_metadata as spacing_sampling_metadata,validate_nearest_neighbours
from map_boundary import policy as boundary_policy,validate_points_ned
from pose_policy import DistanceField, PosePolicy

MOTIONS = ("straight", "turn", "mixed")
SIGN = np.array([1., -1., -1.])


REBUILD_CONTEXT_VERSION = 'failed_episode_rebuild_v1'


def rebuild_context_digest(value):
    """Canonical identity for immutable external-rejection input."""
    payload={key:item for key,item in value.items() if key!='context_sha256'}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def rebuild_station_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def rebuild_geometry_digest(plan):
    from planning_guidance import _fingerprint
    return _fingerprint(plan)


def rebuild_pose_policy():
    from joint_station_search import rebuild_pose_policy as policy
    return policy()


def rebuild_rf_instrument_identity(config):
    """Bind all non-station RF settings across legal frozen-plan representations."""
    if not isinstance(config,dict):raise ValueError('RF configuration must be a mapping')
    scoped={key:copy.deepcopy(value) for key,value in config.items()
            if key not in ('stations','station_defaults')}
    handover=scoped.get('station_handover')
    if handover is None or isinstance(handover,dict) and handover.get('enabled') is False:
        scoped.pop('station_handover',None)
    return hashlib.sha256(json.dumps(scoped,sort_keys=True,separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def planning_report_backend(report):
    """Read current or historical compute provenance without guessing a GPU.

    Route-first reports store the manifest at the top level. Older reports
    stored it inside station_first. If both exist, their physical identities
    must agree before either may authenticate a failed-generation rebuild.
    """
    legacy=report.get('station_first',{})
    if not isinstance(legacy,dict):raise ValueError('Malformed station-first planning provenance')
    manifests=[value for value in (report.get('planning_backend_manifest'),legacy.get('backend_manifest'))
               if value is not None]
    if any(not isinstance(value,dict) for value in manifests):
        raise ValueError('Malformed planning compute backend provenance')
    uuids=[str(value.get('gpu_uuid') or value.get('physical_gpu_uuid') or '').removeprefix('GPU-')
           for value in manifests]
    if len(set(uuids))>1:raise ValueError('Conflicting current and historical planning compute GPU provenance')
    return manifests[0] if manifests else {}


def load_rebuild_context(path, *, episode=None, seed=None):
    """Validate a fresh-generation repair request; never modify its evidence."""
    from planning_guidance import _fingerprint
    context=json.loads(Path(path).read_text())
    required={'version','episode','generation_id','parent_generation_id','seed','scenario_spec',
              'compute_gpu_uuid','capture_gpu_uuid','repair_policy','search_config_identity','rf_instrument_identity',
              'rejected_candidates','context_sha256'}
    if not isinstance(context,dict) or not required.issubset(context):
        raise ValueError('Incomplete failed-episode rebuild context')
    if context['version']!=REBUILD_CONTEXT_VERSION or context['context_sha256']!=rebuild_context_digest(context):
        raise ValueError('Rebuild context version/checksum mismatch')
    for key in ('generation_id','parent_generation_id','seed'):
        if type(context[key]) is not int or context[key]<0:
            raise ValueError('Invalid rebuild context '+key)
    if context['generation_id']<=context['parent_generation_id']:
        raise ValueError('Rebuild generation must follow its parent')
    if (not isinstance(context['episode'],str) or not context['episode'].startswith('episode_')
            or (episode is not None and context['episode']!=episode)
            or (seed is not None and context['seed']!=seed)):
        raise ValueError('Rebuild episode/seed differs from the requested search')
    if (not isinstance(context['scenario_spec'],dict) or not isinstance(context['repair_policy'],dict)
            or any(not isinstance(context[key],str) or not context[key].startswith('GPU-')
                   for key in ('compute_gpu_uuid','capture_gpu_uuid'))):
        raise ValueError('Invalid rebuild frozen specification/device/policy')
    def evidence_file(value,key,hash_key):
        source=Path(value[key])
        expected=value[hash_key]
        if (not isinstance(expected,str) or len(expected)!=64 or not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest()!=expected):
            raise ValueError('Rebuild evidence changed: '+str(source))
        return source
    rejected=context['rejected_candidates']
    if not isinstance(rejected,list) or not rejected:
        raise ValueError('A rebuild needs a documented failed candidate')
    if context['repair_policy']!=rebuild_pose_policy():
        raise ValueError('Rebuild pose preflight differs from the documented repair policy')
    for key in ('search_config_identity','rf_instrument_identity'):
        if not isinstance(context[key],str) or len(context[key])!=64:
            raise ValueError('Missing rebuild RF configuration identity: '+key)
    identities=set()
    for item in rejected:
        if not isinstance(item,dict):
            raise ValueError('Invalid rejected candidate')
        plan_path=evidence_file(item,'plan_path','plan_sha256')
        plan=json.loads(plan_path.read_text());meta=plan['metadata']
        if meta.get('seed')!=context['seed'] or meta.get('scenario_spec')!=context['scenario_spec']:
            raise ValueError('Rejected plan differs from the full frozen specification')
        if (item['geometry_sha256']!=_fingerprint(plan)
                or item['station_sha256']!=rebuild_station_digest(meta.get('radar_station'))):
            raise ValueError('Rejected route/station fingerprint mismatch')
        old_joint=meta.get('joint_planning',{})
        old_backend=planning_report_backend(old_joint)
        old_uuid=str(old_backend.get('gpu_uuid') or old_backend.get('physical_gpu_uuid') or '').removeprefix('GPU-')
        if old_uuid!=context['compute_gpu_uuid'].removeprefix('GPU-'):
            raise ValueError('Rebuild must preserve the original physical compute GPU UUID')
        identity=(item['geometry_sha256'],item['station_sha256'])
        if identity in identities:raise ValueError('Duplicate rejected route/station identity')
        identities.add(identity)
        evidence_file(item,'actual_frames_path','actual_frames_sha256')
        metadata_path=evidence_file(item,'actual_metadata_path','actual_metadata_sha256')
        actual=json.loads(metadata_path.read_text())
        if actual.get('status')!='complete' or actual.get('frame_count')!=len(plan['frames']):
            raise ValueError('External RF rejection requires its complete original capture')
        previous=evidence_file(item,'previous_checkpoint_report_path','previous_checkpoint_report_sha256')
        report=json.loads(previous.read_text())
        if report.get('seed')!=context['seed'] or report.get('status')!='accepted':
            raise ValueError('External RF rejection requires its accepted planning report')
        if any(report.get(key)!=old_joint.get(key) for key in
               ('next_candidate_offset','last_geometric_attempt','scenario_spec')):
            raise ValueError('Rejected plan differs from the accepted candidate report')
        checkpoint=report.get('planning_checkpoint')
        from planning_guidance import checked_attempt_checkpoint
        evidence_version=report.get('route_guidance_version')
        if not evidence_version or evidence_version!=old_joint.get('route_guidance_version'):
            raise ValueError('Rejected plan/report guidance versions disagree')
        # This checkpoint proves the old accepted search; the rebuild starts
        # with an empty search directory and must not resume this cursor.
        checked_attempt_checkpoint(checkpoint,archived_guidance_version=evidence_version)
        if (checkpoint['seed']!=context['seed']
                or checkpoint['scenario_spec']!=context['scenario_spec']
                or report.get('scenario_spec')!=context['scenario_spec']):
            raise ValueError('Previous planning evidence changed its frozen specification')
        failures=item.get('failure_evidence')
        if not isinstance(failures,list) or not failures:
            raise ValueError('Missing actual-capture RF failure evidence')
        for failure in failures:
            evidence_file(failure,'path','sha256')
            frames=failure.get('failed_frames')
            if (failure.get('stage')!='echo' or not isinstance(frames,list) or not frames
                    or any(type(frame) is not int or not 0<=frame<len(plan['frames']) for frame in frames)):
                raise ValueError('Invalid actual-capture RF rejection frames')
    return context


def rebuild_context_identity(context):
    if context is None:return None
    return {key:copy.deepcopy(context[key]) for key in
            ('version','episode','generation_id','parent_generation_id','seed','context_sha256',
             'compute_gpu_uuid','capture_gpu_uuid','repair_policy','rf_instrument_identity')}


def load_frozen_scenario(path,episode,seed):
    value=json.loads(Path(path).read_text())
    if (not isinstance(value,dict) or set(value)!={'episode','seed','scenario_spec'}
            or value['episode']!=episode or value['seed']!=seed or type(value['seed']) is not int
            or not isinstance(value['scenario_spec'],dict) or not value['scenario_spec']):
        raise ValueError('Frozen scenario must contain this exact episode, seed and complete scenario_spec')
    json.dumps(value,allow_nan=False)
    return copy.deepcopy(value['scenario_spec'])


CONFIGURATION_SCOPE_TRANSITION_SOURCES=frozenset({
    'scripts/echo_config_compat.py','scripts/build_dataset.py',
    'scripts/build_dataset_parallel.py','scripts/group_planner.py'})


def load_checkpoint_source_transition(path,resume_path,episode,seed):
    """Authenticate an explicit non-numerical source transition, without editing old evidence."""
    from planning_guidance import load_attempt_checkpoint
    from plan_preview_paths import check_real_path
    path=Path(path);resume_path=Path(resume_path)
    check_real_path(path);check_real_path(resume_path)
    value=json.loads(path.read_text())
    if (value.get('version')!=1 or value.get('kind')!='configuration_scope_v1'
            or value.get('episode')!=episode or value.get('seed')!=seed
            or Path(value.get('resume_report_path','')).resolve()!=resume_path.resolve()):
        raise ValueError('Invalid configuration-scope checkpoint transition')
    def identity(source):
        source=Path(source);check_real_path(source)
        raw=source.read_bytes()
        return dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    if identity(resume_path)!=value.get('resume_report_identity'):
        raise ValueError('Source-transition checkpoint report changed')
    checkpoint=load_attempt_checkpoint(resume_path)
    if checkpoint['state_sha256']!=value.get('checkpoint_state_sha256') or checkpoint['seed']!=seed:
        raise ValueError('Source-transition checkpoint identity changed')
    old=value.get('old_planning_sources');new=value.get('new_planning_sources')
    root=Path(__file__).resolve().parents[1]
    current={str(source.relative_to(root)):identity(source) for source in sorted((root/'scripts').rglob('*.py'))}
    if not isinstance(old,dict) or new!=current or set(old)!=set(current):
        raise ValueError('Source-transition implementation inventory changed')
    changed={key for key in old if old[key]!=new[key]}
    if not changed or not changed<=CONFIGURATION_SCOPE_TRANSITION_SOURCES:
        raise ValueError('Source transition is not limited to the audited configuration-scope implementation')
    baseline=Path(value['baseline_path']);check_real_path(baseline)
    if {str(source.relative_to(baseline)):identity(source)
            for source in sorted((baseline/'scripts').rglob('*.py'))}!=old:
        raise ValueError('Source-transition baseline changed')
    report=json.loads(resume_path.read_text())
    backend=report.get('planning_backend_manifest')
    if not isinstance(backend,dict):raise ValueError('Source-transition checkpoint lacks its original compute identity')
    affinity=value.get('compute_affinity') or {}
    if str(backend.get('gpu_uuid','')).removeprefix('GPU-')!=str(affinity.get('gpu_uuid','')).removeprefix('GPU-'):
        raise ValueError('Source-transition checkpoint GPU differs from frozen affinity')
    return dict(evidence=value,path=str(path.resolve()),identity=identity(path),backend=backend)


def _checkpoint_contract(field,ground,seed,boundary,options,acceptor,source_overrides=None):
    """Bind a cursor to exact inputs; budgets may grow without changing proposals."""
    from planning_guidance import checkpoint_digest
    def identity(value):
        path=Path(value).resolve()
        if not path.is_file():return dict(path=str(path),exists=False)
        stat=path.stat()
        return dict(path=str(path),size=stat.st_size,mtime_ns=stat.st_mtime_ns,
                    ctime_ns=stat.st_ctime_ns,device=stat.st_dev,inode=stat.st_ino)
    root=Path(__file__).resolve().parents[1]
    files=list(sorted((root/'scripts').rglob('*.py')))
    files.extend(root/'configs'/name for name in ('dataset_config.json','uav_appearance.json','planning_search.json','visibility_mesh_sources.json'))
    reference_table=root/'configs/uav_reference_centers.json'
    if reference_table.is_file():files.append(reference_table)
    sources={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    if source_overrides is not None:
        if set(source_overrides)!={key for key in sources if key.startswith('scripts/')}:
            raise ValueError('Checkpoint source transition does not cover the exact Python inventory')
        sources.update({key:identity['sha256'] for key,identity in source_overrides.items()})
    maps=dict(udf=identity(field.path),udf_metadata=identity(str(field.path).replace('.npy','_meta.npy')),
              vertices=identity(ground.vertices_path),faces=identity(ground.faces_path))
    scoped=None
    if isinstance(acceptor,JointPlanAcceptor):
        from echo_config_compat import config_identity
        scoped=dict(episode=acceptor.name,rf=config_identity(acceptor.config,acceptor.name),
                    station_candidates=acceptor.station_candidates,station_refinements=acceptor.station_refinements)
        if acceptor.rebuild_context is not None:
            scoped['rebuild_context_sha256']=acceptor.rebuild_context['context_sha256']
    return checkpoint_digest(dict(version='planning_attempt_contract_v1',seed=seed,boundary=boundary,
        options=options,maps=maps,sources=sources,station_search=scoped))


FOLLOWING_DISTANCE_SEED_SALT=0x464F4C4C
SCENARIO_MIGRATION_VERSION='approved_motion_parameters_v2'
SCENARIO_MIGRATION_FIELDS=frozenset(('initial_distance_m','tracking_transition_count','tracking_path_length_m',
    'following_camera_distance_m','following_body_distance_m','navigation_step_m','tracking_step_m',
    'target_step_m','frame_interval_s','motion_policy'))


def sample_spec(rng, tracking_min_distance=None, tracking_max_distance=None,*,seed=None,dataset_config=None,
                legacy_reference=False):
    """Draw once per episode, before geometry rejection, to avoid category bias."""
    if dataset_config is None:
        dataset_config=json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text())
    if dataset_config.get('motion_policy_version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1') and not legacy_reference:
        from clear_approach import sample_clear_spec
        return sample_clear_spec(rng,seed=seed,dataset_config=dataset_config)
    kind=str(rng.choice(tuple(formation_counts())))
    counts=formation_counts()
    movement=motion_parameters(dataset_config=dataset_config)
    choices=movement['tracking_path_length_values_m']
    choices=[v for v in choices if (tracking_min_distance is None or v>=tracking_min_distance) and
             (tracking_max_distance is None or v<=tracking_max_distance)]
    if not choices:raise ValueError('Tracking bounds contain no configured 5m-spaced path choices')
    specification = dict(member_count=counts[kind],
                formation_type=kind,
                group_size_policy="fixed_per_formation",formation_member_counts=counts,
                motion_mode=str(rng.choice(MOTIONS)),
                initial_distance_m=float(rng.uniform(*movement['initial_distance_bounds_m'])),
                tracking_path_length_m=float(rng.choice(choices)),
                observer_initial_azimuth_rad=float(rng.uniform(-np.pi, np.pi)),
                formation_spacing_m=SPACING_M,
                formation_spacing_policy=SPACING_POLICY,formation_geometry_version=GEOMETRY_VERSION,
                observer_initial_azimuth_coordinate_system="planner XYZ")
    specification['tracking_transition_count']=int(round(specification['tracking_path_length_m']/movement['tracking_step_m']))
    if seed is None:
        seed=int.from_bytes(hashlib.sha256(json.dumps(rng.bit_generator.state,sort_keys=True).encode()).digest()[:8],'little')
    specification.update(plan_asset_spec(seed,specification['member_count'],legacy_reference=legacy_reference))
    _freeze_following_distance(specification,seed,movement,dataset_config)
    return specification


def migrate_rebuild_scenario(episode,seed,old_spec,dataset_config=None):
    """One-time approved numeric migration; all categories/assets stay frozen."""
    if not isinstance(episode,str) or not episode.startswith('episode_') or type(seed) is not int:
        raise ValueError('Scenario migration requires an episode ID and exact original seed')
    if not isinstance(old_spec,dict):raise ValueError('Missing original complete scenario specification')
    reference_from_metadata(old_spec)
    sampled=sample_spec(np.random.default_rng(seed),seed=seed,dataset_config=dataset_config,
                        legacy_reference='target_reference' not in old_spec)
    result=copy.deepcopy(old_spec)
    for key in SCENARIO_MIGRATION_FIELDS:result[key]=copy.deepcopy(sampled[key])
    _freeze_following_distance(result,seed,motion_parameters(dataset_config=dataset_config),dataset_config)
    if any(result[key]!=value for key,value in old_spec.items() if key not in SCENARIO_MIGRATION_FIELDS):
        raise RuntimeError('Approved migration changed an unapproved scenario field')
    return result


def formation(spec, azimuth=None):
    """World-fixed formation, oriented relative to the observer bearing."""
    count = spec["member_count"]
    spacing = spec["formation_spacing_m"]
    az = spec["observer_initial_azimuth_rad"] if azimuth is None else float(azimuth)
    toward_observer = np.array([np.cos(az), np.sin(az), 0.])
    side = np.array([-np.sin(az), np.cos(az), 0.])
    up = np.array([0., 0., 1.])
    kind = spec["formation_type"]
    from formation_counts import HORIZONTAL_GEOMETRY_VERSION,HORIZONTAL_STRUCTURES
    if spec.get('formation_geometry_version')==HORIZONTAL_GEOMETRY_VERSION:
        if kind not in HORIZONTAL_STRUCTURES:raise ValueError('Unsupported horizontal formation: '+kind)
        if kind=='line':
            xy=np.column_stack([np.arange(count)-(count-1)/2,np.zeros(count)])
        elif kind=='v':
            levels=np.array([0]+[((i+1)//2)*(1 if i%2 else -1) for i in range(1,count)],float)
            xy=np.column_stack([levels,-np.abs(levels)])
        elif kind=='ring':
            angles=np.arange(count)*2*np.pi/count+.17
            xy=np.column_stack([np.cos(angles),np.sin(angles)])
        elif kind=='grid':
            columns=int(math.ceil(math.sqrt(count)))
            xy=np.column_stack([np.arange(count)%columns,np.arange(count)//columns])
        elif kind=='cross':
            xy=np.asarray([(0.,0.)]+[((i//4)+1)*(1 if i%4<2 else -1)*np.array([1.,0.] if i%2==0 else [0.,1.]) for i in range(count-1)])
        elif kind=='diamond':
            t=np.arange(count)*4./count;corners=np.array([[0.,1.],[1.,0.],[0.,-1.],[-1.,0.],[0.,1.]])
            idx=np.floor(t).astype(int);alpha=t-idx
            xy=corners[idx]*(1-alpha[:,None])+corners[idx+1]*alpha[:,None]
        else:
            xy=np.column_stack([1.35*(np.arange(count)%2),np.arange(count)//2])
        offsets=xy[:,0,None]*side+xy[:,1,None]*toward_observer
        plane='horizontal '+kind+'; equal geometric-center heights'
    elif kind == "line":
        offsets = (np.arange(count)-(count-1)/2)[:, None]*spacing*side
        plane = "horizontal cross-track line"
    elif kind == "v":
        # A unique lateral coordinate per member avoids foreground occlusion.
        # Explicit alternating 0,+1,-1,+2,-2,... ordering.
        levels = np.array([0]+[((i+1)//2)*(1 if i % 2 else -1)
                               for i in range(1, count)], dtype=float)
        offsets = levels[:, None]*math.sqrt(.47)*spacing*side-np.abs(levels)[:, None]*.2*spacing*toward_observer
        offsets += (np.abs(levels)-np.abs(levels).mean())[:, None]*.7*spacing*up
        plane = "wide V with height-staggered arms, vertex faces observer"
    elif kind == "ring":
        radius = spacing/(2*np.sin(np.pi/count))
        angles = np.arange(count)*2*np.pi/count+.17
        offsets = radius*(np.cos(angles)[:, None]*side+np.sin(angles)[:, None]*up)
        plane = "vertical ring facing observer"
    elif kind in ("grid", "staggered_3d"):
        columns = int(math.ceil(math.sqrt(count)))
        x = np.arange(count) % columns
        z = np.arange(count) // columns
        if kind == "staggered_3d":
            offsets = spacing*(x[:, None]*side+math.sqrt(.84)*z[:, None]*up)
            depth = ((z % 2)*2-1)*spacing*.20
            offsets += depth[:, None]*toward_observer
        else:
            offsets = spacing*(x[:, None]*side+z[:, None]*up)
        plane = "vertical grid facing observer" if kind == "grid" else "3D grid with row-wise alternating depth"
    elif kind == "cross":
        coords=[(0.,0.)]+[((i//4)+1)*(1 if i%4<2 else -1)*np.array([1.,0.] if i%2==0 else [0.,1.]) for i in range(count-1)]
        coords=np.asarray(coords);offsets=coords[:,0,None]*side+coords[:,1,None]*up
        plane="vertical cross with variable arm lengths"
    elif kind == "diamond":
        t=np.arange(count)*4./count;corners=np.array([[0.,1.],[1.,0.],[0.,-1.],[-1.,0.],[0.,1.]])
        idx=np.floor(t).astype(int);alpha=t-idx
        coords=corners[idx]*(1-alpha[:,None])+corners[idx+1]*alpha[:,None]
        offsets=coords[:,0,None]*side+coords[:,1,None]*up;plane="diamond perimeter"
    elif kind == "double_column":
        rows=np.arange(count)//2;col=np.arange(count)%2
        offsets=1.35*col[:,None]*side+rows[:,None]*up+.15*col[:,None]*toward_observer
        plane="two vertical columns with shallow depth separation"
    elif kind == "pyramid":
        angles=np.arange(count-1)*2*np.pi/(count-1)+.2
        base=np.cos(angles)[:,None]*side+np.sin(angles)[:,None]*up
        offsets=np.vstack([base,1.5*toward_observer+.15*side+.15*up]);plane="polygon base and forward apex"
    elif kind == "helix":
        t=np.linspace(0.,2.5*np.pi,count)
        offsets=np.cos(t)[:,None]*side+(.55*np.sin(t))[:,None]*toward_observer+(.45*t)[:,None]*up
        plane="three-dimensional helical column"
    else:
        raise ValueError(kind)
    if 'formation_axis_scales' in spec:
        scales=np.asarray(spec['formation_axis_scales'],float)
        if scales.shape!=(3,) or not np.isfinite(scales).all() or np.any(scales<.85) or np.any(scales>1.15):
            raise ValueError('Frozen formation axis scales must lie within [0.85,1.15]')
        axes=np.stack([toward_observer,side,up])
        offsets=((offsets@axes.T)*scales)@axes
    offsets -= offsets.mean(axis=0)
    if spec.get('formation_spacing_policy')=='sampled_minimum_spacing_v2':
        distances=np.linalg.norm(offsets[:,None]-offsets[None,:],axis=-1);np.fill_diagonal(distances,np.inf)
        offsets*=float(spacing)/float(distances.min())
    return offsets, plane


FORMATION_ORIENTATION_VERSION = 'complete_route_fixed_orientation_v1'


def _formation_projection_quality(observer_ned, group_ned, navigation_steps, parameters):
    """Cheap necessary checks; the original map/LOS/frame audit stays final.

    Use the same projected bounding balls and camera mount as PosePolicy and
    the tracking-overlap audit. A tiny pixel tolerance only avoids discarding
    a borderline route before its translated, authoritative frame checks.
    """
    fx, fy, width, height, margin, radius, camera_offset = parameters
    bearing = group_ned.mean(axis=1)-observer_ned
    yaw = np.arctan2(bearing[:, 1], bearing[:, 0])
    forward = np.stack([np.cos(yaw), np.sin(yaw), np.zeros(len(yaw))], axis=1)
    right = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))], axis=1)
    camera = observer_ned+forward*camera_offset[0]+right*camera_offset[1]
    camera[:, 2] += camera_offset[2]
    relative = group_ned-camera[:, None]
    depth = np.sum(relative*forward[:, None], axis=-1)
    lateral = np.sum(relative*right[:, None], axis=-1)
    denominator = depth-radius
    safe = np.maximum(denominator, 1e-12)
    border = np.minimum(width/2-fx*(np.abs(lateral)+radius)/safe,
                        height/2-fy*(np.abs(relative[..., 2])+radius)/safe)
    minimum_margin = float(border.min())
    tolerance_px = 1e-8
    if np.any(denominator <= 0) or minimum_margin < margin-tolerance_px:
        return dict(accepted=False, failure='full_route_fov', minimum_fov_margin_px=minimum_margin)
    depth = depth[navigation_steps:]
    pixel = np.stack([fx*lateral[navigation_steps:]/depth,
                      fy*relative[navigation_steps:, :, 2]/depth], axis=-1)
    radii = max(fx, fy)*radius/(depth-radius)
    gaps = np.linalg.norm(pixel[:, :, None]-pixel[:, None, :], axis=-1)
    gaps -= radii[:, :, None]+radii[:, None, :]+2.
    indices = np.arange(group_ned.shape[1])
    gaps[:, indices, indices] = np.inf
    minimum_gap = float(gaps.min())
    return dict(accepted=minimum_gap >= -tolerance_px,
                failure=None if minimum_gap >= -tolerance_px else 'tracking_angular_overlap',
                minimum_fov_margin_px=minimum_margin,
                minimum_tracking_separation_margin_px=minimum_gap)


@lru_cache(maxsize=256)
def _midpoint_orientation_offsets(base_offsets, body_distance, parameters):
    """Deterministic proposals compatible with the mandatory tracking midpoint.

    Preserve the original facing direction first, then try its reverse before
    the remaining 15-degree grid. This is a bounded proposal set, not a proof
    that no continuous orientation exists when the set is empty.
    """
    candidates = [0., math.pi]
    for degrees in range(15, 90, 15):
        angle = math.radians(degrees)
        candidates.extend((angle, -angle, math.pi-angle, -math.pi+angle))
    candidates.extend((math.pi/2, -math.pi/2))
    offsets = np.asarray(base_offsets, dtype=float)
    observer = np.array([[body_distance, 0., 0.]])*SIGN
    accepted = []
    for angle in candidates:
        c, s = math.cos(angle), math.sin(angle)
        rotated = offsets@np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
        quality = _formation_projection_quality(observer, (rotated*SIGN)[None], 0, parameters)
        if quality['accepted']:
            accepted.append(angle)
    return tuple(accepted)


def choose_formation_orientation(centers, observer, navigation_steps, spec, policy):
    """Choose one world-fixed orientation for the actual complete flight."""
    parameters = (policy.fx, policy.fy, policy.width, policy.height, policy.margin_px,
                  policy.target_radius_m, tuple(map(float, policy.camera_offset_body)))
    base_offsets, _ = formation(spec, 0.)
    candidates = _midpoint_orientation_offsets(tuple(map(tuple, base_offsets)),
        spec['following_body_distance_m'], parameters)
    midpoint = (navigation_steps+len(centers)-1)//2
    bearing = observer[midpoint]-centers[midpoint]
    reference = float(np.arctan2(bearing[1], bearing[0]))
    for tested, delta in enumerate(candidates, 1):
        azimuth = reference+delta
        offsets, plane = formation(spec, azimuth)
        quality = _formation_projection_quality(observer*SIGN,
            (centers[:, None]+offsets[None])*SIGN, navigation_steps, parameters)
        if quality['accepted']:
            selection = dict(version=FORMATION_ORIENTATION_VERSION,
                midpoint_tracking_azimuth_planner_rad=reference,
                selected_offset_rad=float(delta), candidates_tested=tested,
                midpoint_feasible_candidates=len(candidates), proposal_grid_step_deg=15.,
                minimum_fov_margin_px=quality['minimum_fov_margin_px'],
                minimum_tracking_separation_margin_px=quality['minimum_tracking_separation_margin_px'],
                validation='proposal only; original full map, LOS and frame checks remain authoritative')
            return offsets, plane, azimuth, selection
    return None


def relative_route(rng, actions, mode, turn_radius_range=(1000., 1500.), mixed_turn_actions=None,
                   route_guidance=None, attempt=0, timing=None,step_m=None):
    """Lengths are chord lengths, including curved sections."""
    heading = float(rng.uniform(-np.pi, np.pi))
    radius = float(rng.uniform(*turn_radius_range))
    turn_sign = int(rng.choice([-1, 1]))
    if route_guidance is not None:
        started = time.perf_counter()
        heading, radius = route_guidance.motion(attempt, heading, radius, turn_radius_range)
        turn_sign = route_guidance.turn_sign(turn_sign)
        if timing is not None:timing['guidance_outside_seconds'] += time.perf_counter()-started
    step_m=motion_parameters()['target_step_m'] if step_m is None else float(step_m)
    angle = turn_sign*2*math.asin(step_m/(2*radius))
    directions = np.full(actions, heading)
    if mode == "turn":
        directions += np.arange(actions)*angle
    elif mode == "mixed":
        first = 5
        turn_length = max(5, int(mixed_turn_actions if mixed_turn_actions is not None else actions//3))
        period = first+turn_length
        current_heading = heading
        segments = []
        for i in range(actions):
            kind = "turn" if i % period >= first else "straight"
            if kind == "turn":
                current_heading += angle
            directions[i] = current_heading
            if not segments or segments[-1]["kind"] != kind:
                segments.append(dict(kind=kind, action_count=1))
            else:
                segments[-1]["action_count"] += 1
    elif mode != "straight":
        raise ValueError(mode)
    increments = step_m*np.stack([np.cos(directions), np.sin(directions), np.zeros(actions)], axis=1)
    centers = np.vstack([np.zeros(3), np.cumsum(increments, axis=0)])
    return centers, dict(initial_motion_heading_planner_rad=heading,
                         turn_radius_m=radius if mode != "straight" else None,
                         turn_direction=turn_sign if mode != "straight" else None,
                         mixed_segments=segments if mode == "mixed" else None,
                         mixed_segment_action_counts=([s["action_count"] for s in segments]
                                                      if mode == "mixed" else None))


def tracking_reference(centers, spec, route_info, following_camera_distance_m):
    """Exact frozen tracking-step moves at the episode's fixed camera range."""
    body_range = following_camera_distance_m+.46
    movement=motion_parameters(spec);step=movement['tracking_step_m'];target_step=movement['target_step_m']
    differences = np.diff(centers, axis=0)
    headings = np.arctan2(differences[:, 1], differences[:, 0])
    tangents = differences/target_step
    frame_tangents = np.vstack([tangents, tangents[-1]])
    mode = spec["motion_mode"]
    if mode == "turn":
        radius = route_info["turn_radius_m"]
        sign = route_info["turn_direction"]
        delta = sign*2*math.asin(target_step/(2*radius))
        tangent0 = headings[0]-delta/2.
        lag_half = math.asin(body_range/(2*radius))
        r_angle = tangent0+math.pi-sign*lag_half
        angles = r_angle+np.arange(len(centers))*delta
        offsets = body_range*np.stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))], axis=1)
        observer = centers+offsets
    elif mode == "straight":
        observer = centers-body_range*frame_tangents
    else:
        observer = [centers[0]-body_range*frame_tangents[0]]
        for i in range(1, len(centers)):
            # Intersection of the frozen-step observer circle and radius-L
            # group-centred circle. No rounding or shortened final action.
            previous = observer[-1]
            vector = centers[i]-previous
            distance = float(np.linalg.norm(vector))
            axis = vector/distance
            along = (step**2-body_range**2+distance**2)/(2*distance)
            height2 = step**2-along*along
            if height2 < -1e-7:
                raise RuntimeError("No constant-range exact-step tracking intersection")
            midpoint = previous+along*axis
            perpendicular = np.array([-axis[1], axis[0], 0.])
            height = math.sqrt(max(0., height2))
            candidates = np.array([midpoint+height*perpendicular, midpoint-height*perpendicular])
            wanted = centers[i]-body_range*frame_tangents[i]
            scores = np.linalg.norm(candidates-wanted, axis=1)
            behind = ((candidates-centers[i])@frame_tangents[i])/body_range
            scores[behind > -.5] = np.inf
            if not np.isfinite(scores).any():
                raise RuntimeError("No exact-step tracking point within 60 degrees behind target motion")
            observer.append(candidates[int(np.argmin(scores))])
        observer = np.asarray(observer)
    offsets = observer-centers
    behind_cosines = -np.sum(offsets*frame_tangents, axis=1)/body_range
    if float(behind_cosines.min()) < .5-1e-9:
        raise RuntimeError("Observer tracking reference leaves the rear 60-degree sector")
    if not np.allclose(np.linalg.norm(np.diff(observer, axis=0), axis=1), step, rtol=0, atol=1e-8):
            raise AssertionError("Tracking step invariant failed")
    if not np.allclose(np.linalg.norm(offsets, axis=1), body_range, rtol=0, atol=1e-8):
        raise AssertionError("Tracking body range invariant failed")
    return observer, float(np.degrees(np.arccos(np.clip(behind_cosines.min(), -1, 1))))


def navigation_and_tracking(centers, track_reference, spec, navigation_search_cap, bridge_sign=1,
                            initial_vertical_offset_m=0.):
    """Exact frozen navigation-step pursuit and terminal two-action bridge."""
    az = spec["observer_initial_azimuth_rad"]
    navigation_step=motion_parameters(spec)['navigation_step_m']
    bearing = np.array([np.cos(az), np.sin(az), 0.])
    horizontal_radius = math.sqrt(spec["initial_distance_m"]**2-initial_vertical_offset_m**2)
    observer = [centers[0]+horizontal_radius*bearing+np.array([0., 0., initial_vertical_offset_m])]
    maximum_navigation = min(navigation_search_cap, len(centers)-2)
    if maximum_navigation < 2:
        raise ValueError("Navigation search requires at least two available actions")
    for k in range(maximum_navigation-1):
        endpoint = track_reference[k+2]
        delta = endpoint-observer[-1]
        distance = float(np.linalg.norm(delta))
        if distance <= 2*navigation_step+1e-10:
            midpoint = (endpoint+observer[-1])/2.
            horizontal_distance = np.linalg.norm(delta[:2])
            if horizontal_distance > 1e-10:
                perpendicular = np.array([-delta[1], delta[0], 0.])/horizontal_distance
            else:
                perpendicular = np.array([0., 1., 0.])
            height = math.sqrt(max(0., navigation_step**2-distance*distance/4.))
            observer.extend([midpoint+bridge_sign*height*perpendicular, endpoint])
            navigation_steps = k+2
            observer.extend(track_reference[j] for j in range(navigation_steps+1, len(centers)))
            return np.asarray(observer), navigation_steps
        desired = track_reference[k+1]-observer[-1]
        length = np.linalg.norm(desired)
        if length <= 1e-10:
            desired = np.array([1., 0., 0.])
            length = 1.
        observer.append(observer[-1]+navigation_step*desired/length)
    raise RuntimeError("Exact-step navigation failed to intercept the rear tracking reference")


def assert_steps(frames, navigation_steps,movement=None):
    movement=motion_parameters() if movement is None else movement
    group = np.asarray([f["group_positions_ned"] for f in frames])
    observer = np.asarray([f["observer_reference_ned"] for f in frames])
    target_steps = np.linalg.norm(np.diff(group, axis=0), axis=-1)
    observer_steps = np.linalg.norm(np.diff(observer, axis=0), axis=-1)
    expected = np.full(len(observer_steps),movement['tracking_step_m'])
    expected[:navigation_steps] = movement['navigation_step_m']
    target_error = float(np.max(np.abs(target_steps-movement['target_step_m'])))
    observer_error = float(np.max(np.abs(observer_steps-expected)))
    if target_error > 1e-8 or observer_error > 1e-8:
        raise AssertionError("Exact step invariant failed: %.12g, %.12g" % (target_error, observer_error))
    return target_error, observer_error


def sampling_metadata(tracking_min_distance=None, tracking_max_distance=None,*,spec=None):
    movement=motion_parameters() if spec is None else motion_parameters(spec)
    nominal=movement['following_camera_distance_bounds_m'];effective=movement.get('following_camera_effective_bounds_m',nominal)
    return dict(
        group_size=dict(distribution="deterministic_given_formation", mapping=formation_counts()),
        group_structure=dict(distribution="categorical_uniform", values=list(formation_counts())),
        motion_mode=dict(distribution="categorical_uniform", values=list(MOTIONS)),
        initial_distance_m=dict(distribution="continuous_uniform", low=movement['initial_distance_bounds_m'][0], high=movement['initial_distance_bounds_m'][1],reference='observer_body_to_group_center'),
        tracking_path_length_m=dict(distribution="discrete_uniform", values=[x for x in movement['tracking_path_length_values_m'] if
            (tracking_min_distance is None or x>=tracking_min_distance) and (tracking_max_distance is None or x<=tracking_max_distance)], independent_of="initial_distance_m"),
        following_camera_distance_m=dict(distribution='visibility_constrained_uniform',low=effective[0],high=effective[1],
            nominal_low=nominal[0],nominal_high=nominal[1],scope='episode',constant_within_episode=True,
            visibility_basis=movement.get('following_visibility_basis'),seed_stream_salt=FOLLOWING_DISTANCE_SEED_SALT),
        initial_observer_azimuth_rad=dict(distribution="continuous_uniform", low=-math.pi, high=math.pi,
                                          coordinate_system="AirSim NED, measured from +X toward +Y"),
        formation_spacing_m=dict(distribution='constant',value=5.,meaning='nearest-neighbor centre distance'),
        rejection_policy="Draw scenario specification once. Retry only route geometry/translation; never redraw categories, initial radius, tracking path length, azimuth or spacing on geometric rejection.")


def _freeze_following_distance(spec,seed,movement,dataset_config=None):
    if dataset_config is None:
        dataset_config=json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text())
    width,height=dataset_config['resolution'];hfov=float(dataset_config['fov_deg']);margin=float(dataset_config.get('fov_margin_px',8.))
    focal=width/(2*math.tan(math.radians(hfov)/2));usable=np.array([(width/2-margin)/focal,(height/2-margin)/focal])
    offsets,_=formation(spec,0.);radius=float(spec['target_bounding_radius_m'])
    required=float(np.max(offsets[:,0]+radius+np.maximum((np.abs(offsets[:,1])+radius)/usable[0],
        (np.abs(offsets[:,2])+radius)/usable[1])))
    nominal=movement['following_camera_distance_bounds_m'];low=max(nominal[0],required+.05);high=nominal[1]
    if low>=high:raise ValueError(f"Frozen formation/model cannot fit the requested following interval: minimum frontal camera range {required:.6f}m, bounds={nominal}")
    follow_rng=np.random.default_rng(np.random.SeedSequence([int(seed),FOLLOWING_DISTANCE_SEED_SALT]))
    camera=float(follow_rng.uniform(low,high))
    movement=copy.deepcopy(movement)
    movement.update(following_camera_distance_m=camera,following_body_distance_m=camera+.46,
        following_camera_effective_bounds_m=[low,high],following_visibility_basis=dict(
            kind='frontal_conservative_asset_sphere_FOV',width=width,height=height,hfov_deg=hfov,margin_px=margin,
            model_asset_id=spec.get('group_asset_id'),target_bounding_radius_m=radius,
            minimum_frontal_camera_distance_m=required,numerical_margin_m=.05,
            interpretation='Exact existing projected-envelope FOV bound in the nominated frontal formation view; every actual route frame remains independently checked'))
    spec.update(motion_policy=movement,following_camera_distance_m=camera,following_body_distance_m=camera+.46,
        **{key:movement[key] for key in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s')})


def choose_following_distance(spec, width, height, hfov_deg):
    """Fixed camera-to-group-centre distance, validated on each actual route.

    Hypothetical +/-20 degree views are not a prerequisite for this policy.
    generate() still checks every actual frame's full-group FOV and line of
    sight, and every tracking frame's conservative projected target separation.
    A failing route is rejected; the fixed distance is never increased silently.
    """
    movement=motion_parameters(spec);basis=movement.get('following_visibility_basis')
    if basis is not None and (basis['width']!=width or basis['height']!=height or basis['hfov_deg']!=hfov_deg):
        raise ValueError('Frozen following-distance visibility basis differs from requested camera settings')
    return movement['following_camera_distance_m']


@lru_cache(maxsize=256)
def _initial_fov_delta_bound(distance, vertical, horizontal, vfov, hfov, width, height,
                             margin, radius, camera_forward):
    """Conservative initial framing for every possible formation yaw.

    Per-member horizontal radii bound both forward displacement and lateral
    extent. The original camera/model bounding-ball inequalities then give a
    feasible interval in nonnegative vertical centre offset. This is only a
    proposal; the complete original trajectory checks remain authoritative.
    """
    z=np.asarray(vertical,float);rho=np.asarray(horizontal,float)
    tv=math.tan(math.radians(vfov)/2)*(1-2*margin/height)
    th=math.tan(math.radians(hfov)/2)*(1-2*margin/width)
    def fits(delta):
        depth=math.sqrt(max(0.,distance*distance-delta*delta))-rho-camera_forward-radius
        return bool(np.all((depth>0)&((rho+radius)<=th*depth)&((np.abs(delta+z)+radius)<=tv*depth)))
    if not fits(0.):return 0.
    low=0.;high=distance
    for _ in range(48):
        middle=(low+high)/2
        if fits(middle):low=middle
        else:high=middle
    return max(0.,low-1e-6)


def initial_altitude_interval(initial_height, minimum_z, maximum_z, vertical_offsets,
                              initial_distance, vfov_deg, *, horizontal_radii,
                              target_radius_m=1.5, hfov_deg=90., width=1280, height=720,
                              margin_px=8., camera_forward_offset_m=.46):
    """Proposal height bound from unchanged full-FOV/model inequalities."""
    low=max(initial_height,minimum_z+6.-vertical_offsets.min())
    ceiling=maximum_z-6.-vertical_offsets.max()
    budget=_initial_fov_delta_bound(float(initial_distance),tuple(map(float,vertical_offsets)),
        tuple(map(float,horizontal_radii)),float(vfov_deg),float(hfov_deg),int(width),int(height),
        float(margin_px),float(target_radius_m),float(camera_forward_offset_m))
    return float(low),float(min(ceiling,initial_height+budget))


def generate(field, seed, attempts=15000, width=1280, height=720, hfov_deg=90.,
             turn_radius_range=(1000., 1500.), tracking_min_distance=None, tracking_max_distance=None,
             exclude_total_frame_counts=(), progress_callback=None, ground=None,
             accept_plan_callback=None, candidate_offset=0, route_guidance=None, timing=None,
             checkpoint_state=None,checkpoint_callback=None,frozen_scenario=None):
    """Generate with disjoint wall-clock accounting, including failed attempts."""
    started=time.perf_counter();result=None
    metrics=dict(acceptor_seconds=0.,guidance_outside_seconds=0.,progress_seconds=0.,station_first_seconds=0.)
    def acceptor_times():
        value=getattr(accept_plan_callback,'timing',{})
        return dict(value) if isinstance(value,dict) else {}
    previous=acceptor_times()
    try:
        from planning_guidance import RouteGuidance,checked_attempt_checkpoint
        if checkpoint_state is not None:
            checkpoint_state=checked_attempt_checkpoint(checkpoint_state)
            if checkpoint_state['seed']!=seed or checkpoint_state['candidate_offset']!=candidate_offset:
                raise ValueError('Planning checkpoint seed/candidate cursor differs from requested search')
        elif candidate_offset:
            raise ValueError('Nonzero candidate cursor requires a compatible attempt-level checkpoint; preserve prior search')
        callback_guidance=getattr(accept_plan_callback,'route_guidance',None)
        if isinstance(accept_plan_callback,JointPlanAcceptor) and callback_guidance is None:
            callback_guidance=route_guidance or RouteGuidance(seed)
            accept_plan_callback.route_guidance=callback_guidance
        if isinstance(callback_guidance,RouteGuidance):
            if route_guidance is None:route_guidance=callback_guidance
            elif route_guidance is not callback_guidance:
                raise ValueError('Generator and station acceptor must share the same route guidance')
        if route_guidance is not None:
            if route_guidance.seed!=seed:raise ValueError('Route-guidance seed differs from geometry seed')
            check_started=time.perf_counter()
            if checkpoint_state is not None:route_guidance.restore_state(checkpoint_state['route_guidance_state'])
            route_guidance.require_offset(candidate_offset,resuming=checkpoint_state is not None)
            metrics['guidance_outside_seconds']+=time.perf_counter()-check_started
        result=_generate(field,seed,attempts=attempts,width=width,height=height,hfov_deg=hfov_deg,
            turn_radius_range=turn_radius_range,tracking_min_distance=tracking_min_distance,
            tracking_max_distance=tracking_max_distance,exclude_total_frame_counts=exclude_total_frame_counts,
            progress_callback=progress_callback,ground=ground,accept_plan_callback=accept_plan_callback,
            candidate_offset=candidate_offset,route_guidance=route_guidance,_timing=metrics,
            checkpoint_state=checkpoint_state,checkpoint_callback=checkpoint_callback,frozen_scenario=frozen_scenario)
        return result
    finally:
        elapsed=time.perf_counter()-started;current=acceptor_times()
        delta=lambda key:max(0.,current.get(key,0.)-previous.get(key,0.))
        station=delta('station_search_seconds');feedback=delta('guidance_seconds');io=delta('io_seconds')
        other=max(0.,metrics['acceptor_seconds']-station-feedback-io)
        early=metrics['station_first_seconds']
        values=dict(planning_seconds=elapsed,
            geometry_seconds=max(0.,elapsed-metrics['acceptor_seconds']-metrics['guidance_outside_seconds']-metrics['progress_seconds']-early),
            station_search_seconds=station+early,guidance_seconds=feedback+metrics['guidance_outside_seconds'],
            io_seconds=io+metrics['progress_seconds'],other_seconds=other)
        if timing is not None:timing.update(values)
        if result is not None:result['metadata']['planning_timing']=values


def _generate(field, seed, attempts=15000, width=1280, height=720, hfov_deg=90.,
              turn_radius_range=(1000., 1500.), tracking_min_distance=None, tracking_max_distance=None,
              exclude_total_frame_counts=(), progress_callback=None, ground=None,
              accept_plan_callback=None, candidate_offset=0, route_guidance=None, _timing=None,
              checkpoint_state=None,checkpoint_callback=None,frozen_scenario=None):
    configured=json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text())
    if (frozen_scenario is not None and configured.get('motion_policy_version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1') and
            frozen_scenario.get('motion_policy',{}).get('version') not in ('clear_approach_v3','clear_approach_v4','expert_follow_v1')):
        raise ValueError('Frozen legacy motion policy differs from current clear-approach defaults; '
                         'replanning requires the original complete frozen configuration and source transaction. '
                         'Existing plans remain readable, validatable and capturable; do not resample them with new rules.')
    use_clear=(frozen_scenario is not None and frozen_scenario.get('motion_policy',{}).get('version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1')) or (frozen_scenario is None and configured.get('motion_policy_version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1'))
    if use_clear:
        from clear_approach import generate_clear_approach
        return generate_clear_approach(field,seed,attempts=attempts,width=width,height=height,hfov_deg=hfov_deg,
            turn_radius_range=turn_radius_range,exclude_total_frame_counts=exclude_total_frame_counts,
            progress_callback=progress_callback,ground=ground,accept_plan_callback=accept_plan_callback,
            candidate_offset=candidate_offset,route_guidance=route_guidance,timing=_timing,
            checkpoint_state=checkpoint_state,checkpoint_callback=checkpoint_callback,frozen_scenario=frozen_scenario,
            dataset_config=configured)
    if attempts < 1:
        raise ValueError("Attempt budget must be positive")
    if type(candidate_offset) is not int or candidate_offset < 0:
        raise ValueError("Candidate offset must be a nonnegative integer")
    defaults=motion_parameters();available=defaults['tracking_path_length_values_m']
    tracking_min_distance=min(available) if tracking_min_distance is None else tracking_min_distance
    tracking_max_distance=max(available) if tracking_max_distance is None else tracking_max_distance
    if not (min(available)<=tracking_min_distance<=tracking_max_distance<=max(available)):
        raise ValueError("Tracking path-distance bounds must be positive and ordered")
    if tracking_min_distance not in available or tracking_max_distance not in available:
        raise ValueError("Tracking path bounds must follow the configured length sampling grid")
    if len(turn_radius_range) != 2 or not (500. <= turn_radius_range[0] < turn_radius_range[1]):
        raise ValueError("Turn radius bounds must satisfy 500 <= minimum < maximum")
    excluded_frame_counts = set(int(x) for x in exclude_total_frame_counts)
    rng = np.random.default_rng(seed)
    spec = sample_spec(rng, tracking_min_distance, tracking_max_distance,seed=seed,
                       legacy_reference=isinstance(frozen_scenario,dict) and 'target_reference' not in frozen_scenario)
    if frozen_scenario is not None:
        if not isinstance(frozen_scenario,dict) or set(frozen_scenario)!=set(spec):
            raise ValueError('Frozen scenario must preserve every specification field')
        spec=copy.deepcopy(frozen_scenario)
        json.dumps(spec,allow_nan=False)
        reference_from_metadata(spec)
        frozen_movement=motion_parameters(spec)
        if (spec['formation_type'] not in spec['formation_member_counts'] or
                spec['member_count']!=spec['formation_member_counts'][spec['formation_type']] or
                not 5<=spec['member_count']<=10 or spec['formation_spacing_m']!=5. or
                not frozen_movement['initial_distance_bounds_m'][0]<=spec['initial_distance_m']<=frozen_movement['initial_distance_bounds_m'][1] or
                spec['tracking_path_length_m'] not in frozen_movement['tracking_path_length_values_m'] or
                spec['tracking_path_length_m']!=frozen_movement['tracking_step_m']*spec['tracking_transition_count'] or
                spec['motion_mode'] not in ('straight','turn','mixed') or
                not -math.pi<=spec['observer_initial_azimuth_rad']<=math.pi):
            raise ValueError('Frozen scenario violates the fixed dataset specification')
        from uav_assets import ASSET_IDS
        assets=spec['member_asset_ids']
        if (len(assets)!=spec['member_count'] or len(set(assets))!=1 or assets[0] not in ASSET_IDS
                or spec['group_asset_id']!=assets[0]):raise ValueError('Invalid frozen group asset assignment')
    if (isinstance(accept_plan_callback,JointPlanAcceptor)
            and accept_plan_callback.rebuild_context is not None
            and spec!=accept_plan_callback.rebuild_context['scenario_spec']):
        raise ValueError('Fresh rebuild changed the complete frozen scenario specification')
    target_radius = spec["target_bounding_radius_m"]
    tracking_transitions = spec["tracking_transition_count"]
    movement=motion_parameters(spec)
    target_step=movement['target_step_m'];navigation_step=movement['navigation_step_m'];tracking_step=movement['tracking_step_m']
    following_camera_distance = choose_following_distance(spec, width, height, hfov_deg)
    following_body_distance = following_camera_distance+.46
    navigation_search_cap = int(math.ceil((spec["initial_distance_m"]+following_body_distance)/(navigation_step-target_step)))+4
    search_actions = navigation_search_cap+tracking_transitions
    count = spec["member_count"]
    minimum = np.asarray(field.minimum)
    boundary = boundary_policy(field,target_radius)
    maximum = np.asarray(boundary["maximum_xyz_m"])
    if ground is None:
        from ground_surface import default_ground
        ground = default_ground()
    policy = PosePolicy(field=field, allow_hold=False, width=width, height=height,
                        hfov_deg=hfov_deg, min_track_distance_m=max(0., following_body_distance-1e-7),
                        max_track_distance_m=following_body_distance+1e-7, target_radius_m=target_radius)
    rejection_counts = {}
    geometric_candidates = 0
    next_attempt=0
    from planning_guidance import checkpoint_digest,ATTEMPT_CHECKPOINT_VERSION
    contract_options=dict(width=width,height=height,hfov_deg=hfov_deg,turn_radius_range=list(turn_radius_range),
        tracking_min_distance=tracking_min_distance,tracking_max_distance=tracking_max_distance,
        excluded_frame_counts=sorted(excluded_frame_counts),frozen_scenario=frozen_scenario)
    contract=_checkpoint_contract(field,ground,seed,boundary,contract_options,accept_plan_callback)
    if checkpoint_state is not None:
        expected=contract
        transition=getattr(accept_plan_callback,'checkpoint_source_transition',None)
        if transition is not None:
            evidence=transition['evidence']
            if checkpoint_state['state_sha256']!=evidence['checkpoint_state_sha256']:
                raise ValueError('Attempt checkpoint differs from the source-transition evidence')
            expected=_checkpoint_contract(field,ground,seed,boundary,contract_options,accept_plan_callback,
                source_overrides=evidence['old_planning_sources'])
            accept_plan_callback.report['checkpoint_source_transition']=dict(
                kind=evidence['kind'],evidence_path=transition['path'],evidence_identity=transition['identity'],
                original_report_path=evidence['resume_report_path'],
                original_report_identity=evidence['resume_report_identity'],
                original_checkpoint_state_sha256=evidence['checkpoint_state_sha256'],
                original_contract_sha256=expected,new_contract_sha256=contract,
                candidate_offset=checkpoint_state['candidate_offset'],next_attempt=checkpoint_state['next_attempt'])
        if checkpoint_state['contract_sha256']!=expected or checkpoint_state['scenario_spec']!=spec:
            raise ValueError('Planning checkpoint config/map/arguments/source/frozen specification changed; preserve prior search')
        next_attempt=checkpoint_state['next_attempt']
        if attempts<=next_attempt:raise ValueError('Attempt budget must exceed the committed checkpoint attempt')
        rng.bit_generator.state=copy.deepcopy(checkpoint_state['rng_state'])
        rejection_counts=copy.deepcopy(checkpoint_state['rejection_counts'])
        geometric_candidates=checkpoint_state['candidate_offset']
    station_routes=None
    if isinstance(accept_plan_callback,JointPlanAcceptor):
        started=time.perf_counter()
        try:station_routes=accept_plan_callback.prepare_planning(boundary,spec,
            state=None if checkpoint_state is None else checkpoint_state['station_routes_state'])
        finally:_timing['station_first_seconds']+=time.perf_counter()-started
    elif checkpoint_state is not None and checkpoint_state['station_routes_state'] is not None:
        raise ValueError('Planning checkpoint requires its original station controller')
    last_checkpoint_time=time.monotonic()
    last_checkpoint_attempt=next_attempt
    def checkpoint(completed):
        nonlocal last_checkpoint_time,last_checkpoint_attempt
        if checkpoint_callback is None and not isinstance(accept_plan_callback,JointPlanAcceptor):return
        started=time.perf_counter()
        try:
            state=dict(format_version=ATTEMPT_CHECKPOINT_VERSION,contract_sha256=contract,seed=int(seed),
                next_attempt=completed,candidate_offset=geometric_candidates,scenario_spec=copy.deepcopy(spec),
                rng_state=copy.deepcopy(rng.bit_generator.state),rejection_counts=dict(rejection_counts),
                route_guidance_state=None if route_guidance is None else route_guidance.export_state(),
                station_routes_state=None if station_routes is None else station_routes.export_state())
            state['state_sha256']=checkpoint_digest(state)
            if isinstance(accept_plan_callback,JointPlanAcceptor):accept_plan_callback.save_checkpoint(state)
            if checkpoint_callback is not None:checkpoint_callback(copy.deepcopy(state))
            last_checkpoint_time=time.monotonic();last_checkpoint_attempt=completed
        finally:_timing['progress_seconds']+=time.perf_counter()-started
    def progress(attempt,counts):
        if progress_callback is not None:
            started=time.perf_counter()
            try:progress_callback(attempt,counts)
            finally:_timing['progress_seconds']+=time.perf_counter()-started
    def reject(reason):
        rejection_counts[reason] = rejection_counts.get(reason, 0)+1
        if (attempt+1==attempts or reason=='radar_station' or
                attempt+1-last_checkpoint_attempt>=4096 or
                time.monotonic()-last_checkpoint_time>=2.):checkpoint(attempt+1)
        progress(attempt+1,dict(rejection_counts))
    checkpoint(next_attempt)
    progress(next_attempt,dict(rejection_counts))
    for attempt in range(next_attempt,attempts):
        if station_routes is not None:
            started=time.perf_counter()
            try:ready=station_routes.begin_attempt(attempt)
            finally:_timing['station_first_seconds']+=time.perf_counter()-started
            if not ready:
                reject('station_ground')
                continue
        horizontal_margin = boundary["preferred_horizontal_margin_m"] if attempt < boundary["preferred_search_attempts"] else boundary["horizontal_margin_m"]
        edge_inset = np.array([horizontal_margin,horizontal_margin,boundary["vertical_margin_m"]])+boundary["envelope_radius_m"]
        start_xy = rng.uniform(minimum[:2]+edge_inset[:2], maximum[:2]-edge_inset[:2])
        if route_guidance is not None:
            started=time.perf_counter()
            start_xy=route_guidance.start_xy(attempt,start_xy,minimum[:2]+edge_inset[:2],maximum[:2]-edge_inset[:2])
            _timing['guidance_outside_seconds']+=time.perf_counter()-started
        try:
            ground_height = ground.height(start_xy)
        except ValueError:
            reject("initial_ground")
            continue
        initial_height = ground_height+10.
        initial_offsets=formation(spec)[0]
        vertical_offsets = initial_offsets[:, 2]
        # The fixed horizontal camera must see the group from the low start.
        low_z, high_z = initial_altitude_interval(initial_height, minimum[2], maximum[2],
            vertical_offsets, spec["initial_distance_m"], policy.vfov_deg,
            horizontal_radii=np.linalg.norm(initial_offsets[:,:2],axis=1),target_radius_m=target_radius,
            hfov_deg=hfov_deg,width=width,height=height,margin_px=policy.margin_px,
            camera_forward_offset_m=float(policy.camera_offset_body[0]))
        if low_z >= high_z:
            reject("initial_vertical_fov")
            continue
        center_height = float(rng.uniform(low_z, high_z))
        if route_guidance is not None:
            started=time.perf_counter();center_height=route_guidance.altitude(attempt,center_height,low_z,high_z)
            _timing['guidance_outside_seconds']+=time.perf_counter()-started
        if route_guidance is None:
            centers, route_info = relative_route(rng, search_actions, spec["motion_mode"], turn_radius_range, tracking_transitions//2,step_m=target_step)
        else:
            centers, route_info = relative_route(rng, search_actions, spec["motion_mode"], turn_radius_range,
                tracking_transitions//2,route_guidance=route_guidance,attempt=attempt,timing=_timing,step_m=target_step)
        try:
            track_reference, maximum_behind_angle = tracking_reference(centers, spec, route_info, following_camera_distance)
            observer, navigation_steps = navigation_and_tracking(centers, track_reference, spec, navigation_search_cap,
                bridge_sign=1 if attempt % 2 else -1, initial_vertical_offset_m=initial_height-center_height)
        except RuntimeError:
            reject("navigation_intercept")
            continue
        frame_count = navigation_steps+tracking_transitions+1
        if frame_count in excluded_frame_counts:
            reject("duplicate_derived_frame_count")
            continue
        actions = frame_count-1
        centers = centers[:frame_count]
        observer = observer[:frame_count]
        track_reference = track_reference[:frame_count]
        bearings = centers-observer
        observer_yaw = np.arctan2(-bearings[:, 1], bearings[:, 0])
        maximum_yaw_step = float(np.max(np.abs(np.degrees(np.angle(np.exp(1j*np.diff(observer_yaw)))))))
        if maximum_yaw_step > 30.+1e-8:
            reject("observer_yaw_step")
            continue
        if spec["motion_mode"] == "mixed":
            clipped, remaining = [], actions
            for segment in route_info["mixed_segments"]:
                used = min(segment["action_count"], remaining)
                if used:
                    clipped.append(dict(kind=segment["kind"], action_count=used))
                remaining -= used
            route_info["mixed_segments"] = clipped
            route_info["mixed_segment_action_counts"] = [s["action_count"] for s in clipped]
        orientation = choose_formation_orientation(centers, observer, navigation_steps, spec, policy)
        if orientation is None:
            reject("formation_projection")
            continue
        offsets, formation_plane, formation_azimuth, orientation_selection = orientation
        pairs = np.linalg.norm(offsets[:, None]-offsets[None, :], axis=-1)
        np.fill_diagonal(pairs, np.inf)
        pair_min = float(pairs.min())
        group = centers[:, None]+offsets[None]
        entities = np.concatenate([group, observer[:, None]], axis=1)
        low = minimum+edge_inset-entities.min(axis=(0, 1))
        high = maximum-edge_inset-entities.max(axis=(0, 1))
        translation = np.array([*(start_xy-observer[0, :2]), center_height])
        if np.any(translation < low) or np.any(translation > high):
            reject("bounds")
            continue
        centers += translation
        group += translation
        observer += translation
        entities += translation
        boundary_quality = validate_points_ned(entities*SIGN,boundary)
        endpoint_distances = field.distances(entities)
        if endpoint_distances.min() < 5.:
            reject("endpoint_clearance")
            continue
        if station_routes is not None:
            started=time.perf_counter()
            try:passed,reason=station_routes.quick_check(group*SIGN,navigation_steps,
                dict(start=start_xy.tolist(),height=center_height,
                     heading=route_info['initial_motion_heading_planner_rad'],
                     radius=route_info['turn_radius_m'] or sum(turn_radius_range)/2,
                     turn_sign=route_info['turn_direction']),observer_positions=observer*SIGN)
            finally:_timing['station_first_seconds']+=time.perf_counter()-started
            if not passed:
                reject(reason)
                continue
        alpha = np.linspace(0., 1., 21)
        swept = entities[:-1, :, None]*(1-alpha[None, None, :, None])+entities[1:, :, None]*alpha[None, None, :, None]
        chord_clearance = float(field.distances(swept).min())
        if chord_clearance < 5.:
            reject("swept_clearance")
            continue
        # The field is unsigned: a point inside a tall building can have a large
        # distance. Reject any route column with a roof/overhead surface above it.
        # Include swept-chord points in the roof test, rounded to a 1 m XY lattice.
        columns_xy, column_index = np.unique(np.round(swept[..., :2].reshape(-1, 2)), axis=0, return_inverse=True)
        column_floor = np.full(len(columns_xy), np.inf)
        np.minimum.at(column_floor, column_index, swept[..., 2].reshape(-1))
        ceiling_z = np.arange(float(entities[..., 2].min())+1., maximum[2]-2., 1.)
        overhead_min = float("inf")
        if len(ceiling_z):
            for start in range(0, len(columns_xy), 2048):
                xy = columns_xy[start:start+2048]
                columns = np.empty((len(xy), len(ceiling_z), 3))
                columns[..., :2] = xy[:, None]
                columns[..., 2] = ceiling_z[None]
                distances = field.distances(columns)
                # A climbing route only needs to be above surfaces at its local
                # height; using the global 10m start height rejects valid climbs.
                distances[ceiling_z[None] <= column_floor[start:start+len(xy), None]] = np.inf
                overhead_min = min(overhead_min, float(distances.min()))
                if overhead_min < 1.5:
                    break
        if overhead_min < 1.5:
            reject("overhead_surface")
            continue
        observer_ned, group_ned, centers_ned = observer*SIGN, group*SIGN, centers*SIGN
        fov_margins, los_clearances, camera_depths = [], [], []
        failed = False
        # Every planned frame is checked; all moving segments were checked above.
        for i in range(len(centers)):
            quality = policy.evaluate_pose(observer_ned[i], group_ned[i], tracking=i >= navigation_steps)
            if not quality["accepted"]:
                reject("fov_or_los")
                failed = True
                break
            # Project bounding balls to reject target-target angular overlap.
            yaw = quality["yaw_rad"]
            forward = np.array([np.cos(yaw), np.sin(yaw), 0.])
            right = np.array([-np.sin(yaw), np.cos(yaw), 0.])
            camera = observer_ned[i]+.46*forward
            rel = group_ned[i]-camera
            depth = rel@forward
            pixel = np.stack([policy.fx*(rel@right)/depth, policy.fy*rel[:, 2]/depth], axis=1)
            radius_px = max(policy.fx, policy.fy)*target_radius/(depth-target_radius)
            distances_px = np.linalg.norm(pixel[:, None]-pixel[None], axis=-1)
            np.fill_diagonal(distances_px, np.inf)
            if i >= navigation_steps and np.any(distances_px < radius_px[:, None]+radius_px[None]+2.):
                reject("target_angular_overlap")
                failed = True
                break
            fov_margins.append(quality["minimum_fov_margin_px"])
            los_clearances.append(quality["minimum_los_clearance_m"])
            camera_depths.append(quality["minimum_camera_forward_depth_m"])
        if failed:
            continue
        bearing_ned = centers_ned-observer_ned
        yaw = np.arctan2(bearing_ned[:, 1], bearing_ned[:, 0])
        motion_directions_ned = np.diff(centers_ned, axis=0)/target_step
        motion_directions_ned = np.vstack([motion_directions_ned, motion_directions_ned[-1]])
        rear_cosines = -np.sum((observer_ned[navigation_steps:]-centers_ned[navigation_steps:])*motion_directions_ned[navigation_steps:], axis=1)/following_body_distance
        maximum_behind_angle = float(np.degrees(np.arccos(np.clip(rear_cosines.min(), -1., 1.))))
        if rear_cosines.min() < .5-1e-9:
            reject("tracking_rear_sector")
            continue
        frames = [dict(frame_idx=i, group_positions_ned=group_ned[i].tolist(),
                       group_center_ned=centers_ned[i].tolist(), observer_reference_ned=observer_ned[i].tolist(),
                       observer_yaw_rad=float(yaw[i]), target_yaw_rad=float(yaw[0]),
                       group_motion_direction_ned=motion_directions_ned[i].tolist(),
                       phase="approach" if i < navigation_steps else "track",
                       next_observer_step_m=(navigation_step if i < navigation_steps else tracking_step) if i < actions else None,
                       next_target_step_m=target_step if i < actions else None) for i in range(actions+1)]
        target_error, observer_error = assert_steps(frames, navigation_steps,movement)
        actual_tracking_length = float(np.linalg.norm(np.diff(observer_ned[navigation_steps:], axis=0), axis=1).sum())
        if not math.isclose(actual_tracking_length, spec["tracking_path_length_m"], abs_tol=1e-8):
            raise AssertionError("Tracking cumulative path length does not match requested distance")
        ranges = np.linalg.norm(bearing_ned, axis=1)
        if abs(ranges[0]-spec["initial_distance_m"]) > 1e-8 or not np.allclose(ranges[navigation_steps:]-.46, following_camera_distance, rtol=0, atol=1e-8):
            raise AssertionError("Random range invariant failed")
        metadata = dict(seed=int(seed),
                        frame_count=actions+1, planned_frame_count=actions+1,
                        scenario_spec=spec, uniform_sampling=sampling_metadata(tracking_min_distance, tracking_max_distance,spec=spec),
                        group_size=count, group_structure=spec["formation_type"],
                        motion_mode=spec["motion_mode"], initial_distance_m=spec["initial_distance_m"],
                        tracking_path_length_m=spec["tracking_path_length_m"],
                        following_camera_distance_m=following_camera_distance,
                        initial_observer_azimuth_rad=-spec["observer_initial_azimuth_rad"],
                        initial_observer_azimuth_coordinate_system="AirSim NED",
                        member_ids=["member_%02d" % k for k in range(count)],
                        coordinate_system="AirSim world NED metres; planner XYZ -> [x,-y,-z]",
                        observer_motion_mode="direct_pose_discrete", target_motion_mode="scripted_kinematic_actors",
                        direct_pose_required=True, allow_hold=False,
                        navigation_steps=navigation_steps, navigation_step_m=navigation_step,
                        tracking_step_m=tracking_step, target_step_m=target_step,
                        motion_policy=copy.deepcopy(movement),frame_interval_s=movement['frame_interval_s'],
                        max_observer_yaw_step_deg=30., observer_initial_height_agl_m=10.,
                        observer_initial_ground_z_ned_m=-ground_height,
                        observer_initial_height_reference="vertical distance above local City10 mesh ground",
                        ground_surface_source=dict(vertices=ground.vertices_path, faces=ground.faces_path,
                            selection="single near-horizontal surface in lowest 5m mesh band; no layered/roof column"),
                        navigation_path_length_m=navigation_step*navigation_steps, navigation_step_count=navigation_steps,
                        tracking_step_count=tracking_transitions, track_frame_count=tracking_transitions+1,
                        tracking_start_frame=navigation_steps, tracking_frame_count=frame_count-navigation_steps,
                        total_transitions=actions, tracking_transition_count=actions-navigation_steps,
                        navigation_frame_count=navigation_steps, initial_frame_idx=0, terminal_frame_idx=actions,
                        motion_units=dict(translation="m/frame", yaw="deg/frame"),
                        length_derivation=dict(kind="path_length_and_step", formula="navigation_transitions + tracking_path_length_m / tracking_step_m + 1"),
                        trajectory_type="randomized_formation_and_motion_fixed_step",
                        following_camera_distance_policy=dict(kind="uniform_per_episode_fixed", value_m=following_camera_distance,
                            bounds_m=movement['following_camera_distance_bounds_m'],validation="actual_full_trajectory_checks", target_radius_m=target_radius, minimum_image_margin_px=8., minimum_target_separation_px=2.),
                        following_distance_reference="camera_to_group_center",
                        tracking_path_length_reference="cumulative observer path after entering track; each member travels the same path length",
                        tracking_max_behind_angle_deg=60.,
                        following_body_distance_m=following_body_distance,
                        observer_bearing_note="Initial horizontal azimuth is uniform and independent of target motion. Navigation uses the frozen navigation step and a two-action sphere-intersection bridge to the rear tracking path.",
                        observer_tracking_note="Tracking remains within 60 degrees of the rear direction of target motion. Straight/circular paths use an exact translated/lagged path; mixed paths use two-circle intersections. Camera range is exact despite the 0.46 m forward camera mount.",
                        formation_plane=formation_plane, formation_orientation="fixed world offsets, complete-route projection selects one orientation relative to midpoint tracking bearing; formation does not rotate through turns",
                        formation_orientation_planner_azimuth_rad=formation_azimuth,
                        formation_orientation_selection=orientation_selection,
                        formation_spacing_m=spec["formation_spacing_m"], target_bounding_radius_m=target_radius,
                        formation_spacing_policy=spec["formation_spacing_policy"],formation_geometry_version=spec["formation_geometry_version"],
                        formation_spacing_quality=validate_nearest_neighbours(spec,group_ned,tolerance=1e-6),
                        member_asset_ids=spec["member_asset_ids"],target_scale_multiplier=spec["target_scale_multiplier"],
                        asset_sampling=spec["asset_sampling"],
                        group_size_policy=spec["group_size_policy"],formation_member_counts=spec["formation_member_counts"],
                        group_asset_id=spec["group_asset_id"],asset_selection_policy=spec["asset_selection_policy"],
                        map_boundary=boundary,map_boundary_quality=boundary_quality,
                        target_orientation="constant initial camera-facing yaw",
                        altitude_band_planner_z_m=[low_z, high_z], center_altitude_m=float(translation[2]),
                        motion_note="Each frame transition directly sets the next pose. Route length and actions use frame counts, m/frame and deg/frame.",
                        udf_path=str(field.path), udf_resolution_m=field.resolution,
                        image_width=int(width), image_height=int(height), hfov_deg=float(hfov_deg), vfov_deg=policy.vfov_deg,
                        camera_offset_body_m=[.46, 0., 0.], minimum_image_margin_px=8.,
                        route_parameters=route_info,
                        quality=dict(search_attempts=attempt+1, rejection_counts=rejection_counts,
                                     minimum_udf_clearance_m=float(endpoint_distances.min()),
                                     minimum_chord_clearance_m=chord_clearance,
                                     minimum_los_udf_clearance_m=min(los_clearances),
                                     minimum_fov_margin_px=min(fov_margins), minimum_camera_forward_depth_m=min(camera_depths),
                                     minimum_member_separation_m=pair_min, target_angular_overlap_check=True,
                                     maximum_target_step_error_m=target_error, maximum_observer_step_error_m=observer_error,
                                     maximum_observer_yaw_step_deg=maximum_yaw_step,
                                     start_observer_group_distance_m=float(ranges[0]),
                                     tracking_observer_group_distance_m=float(ranges[navigation_steps]),
                                     following_camera_group_distance_m=float(ranges[navigation_steps]-.46),
                                     maximum_tracking_behind_angle_deg=maximum_behind_angle,
                                     actual_tracking_path_length_m=actual_tracking_length,
                                     maximum_tracking_range_error_m=float(np.max(np.abs(ranges[navigation_steps:]-.46-following_camera_distance))),
                                     all_targets_in_fov_all_frames=True, ceiling_surface_check=True,
                                     geometric_validation_only=True),
                        search_diagnostics=dict(navigation_search_cap=navigation_search_cap, navigation_search_cap_derivation="ceil((initial_distance_m + following_body_distance_m) / (navigation_step_m - target_step_m)) + 4", constructed_search_transitions=search_actions, discarded_search_transitions=search_actions-actions, excluded_derived_frame_counts=sorted(excluded_frame_counts)))
        if 'target_reference' in spec:metadata['target_reference']=copy.deepcopy(spec['target_reference'])
        geometric_candidates += 1
        metadata["search_diagnostics"]["geometry_candidate_index"] = geometric_candidates
        plan = dict(metadata=metadata, frames=frames)
        if geometric_candidates <= candidate_offset:
            if route_guidance is not None:
                started=time.perf_counter();route_guidance.replay(geometric_candidates,plan)
                _timing['guidance_outside_seconds']+=time.perf_counter()-started
            reject("radar_candidate_offset")
            continue
        if accept_plan_callback is not None:
            started=time.perf_counter()
            try:accepted=accept_plan_callback(plan)
            finally:_timing['acceptor_seconds']+=time.perf_counter()-started
            if not accepted:
                reject("radar_station")
                if isinstance(accept_plan_callback,JointPlanAcceptor) and accept_plan_callback.report['status']=='budget_exhausted':
                    raise JointPlanningExhausted(f"{accept_plan_callback.name}: joint planning candidate budget exhausted; "
                        f"next committed candidate offset {geometric_candidates}")
                continue
        progress(attempt+1,dict(rejection_counts))
        return plan
    raise RuntimeError("No safe route for frozen scenario %s after %d attempts; rejections=%s" %
                       (json.dumps(spec, sort_keys=True), attempts, rejection_counts))


class JointPlanningExhausted(RuntimeError):
    """The bounded joint search rejected all tested geometric candidates."""


class JointPlanAcceptor:
    """Audit candidates without redrawing the frozen episode or mutating IQ policy.

    A report advances its offset only after a station search finishes. An
    interrupted search is consequently retried on resume instead of skipped.
    """
    def __init__(self, config, name, seed, candidate_budget=8, candidate_offset=0,
                 station_candidates=1200, station_refinements=300, report_path=None,
                 geometry_attempts=None, ground=None, route_guidance=None, rebuild_context=None,
                 checkpoint_source_transition=None):
        if candidate_budget < 1 or candidate_offset < 0 or station_candidates < 1 or station_refinements < 0:
            raise ValueError("Invalid joint planning search budget")
        from joint_station_search import validate_fixed_station_planning
        validate_fixed_station_planning(config,name)
        self.config = json.loads(json.dumps(config))
        self.name = name
        self.seed = int(seed)
        self.report_path = report_path
        self.station_candidates = station_candidates
        self.station_refinements = station_refinements
        self.route_guidance=route_guidance
        self.rebuild_context=copy.deepcopy(rebuild_context)
        self.checkpoint_source_transition=checkpoint_source_transition
        self.station_routes=None
        self.timing=dict(station_search_seconds=0.,guidance_seconds=0.,io_seconds=0.)
        from station_ground import StationGround
        self.station_ground = ground if isinstance(ground, StationGround) else StationGround(ground)
        self.report = dict(status="searching", episode=name, seed=self.seed,
                           candidate_budget=candidate_budget, candidate_offset=candidate_offset,
                           candidates_tested=0, next_candidate_offset=candidate_offset,
                           geometry_attempts=geometry_attempts, rejections=[])
        if self.rebuild_context is not None:
            self.report['rebuild_context']=rebuild_context_identity(self.rebuild_context)
        if route_guidance is not None:
            from planning_guidance import ROUTE_GUIDANCE_VERSION
            self.report['route_guidance_version']=ROUTE_GUIDANCE_VERSION
        self._write()

    def prepare_planning(self,boundary,spec,state=None):
        """Solve flight geometry once, then condition the station search on it.

        A station no longer consumes thousands of map-rejected route draws.
        Exact navigation, group motion, visibility and map checks precede the
        independent station-only search. Repairs use the same route-first
        proposals, with pose-precision and rejected-pair checks at acceptance.
        """
        from joint_station_search import planning_backend_manifest
        from planning_guidance import ROUTE_GUIDANCE_VERSION
        manifest=planning_backend_manifest()
        if self.checkpoint_source_transition is not None:
            from joint_station_search import _planning_backend_contract
            old_backend=self.checkpoint_source_transition['backend']
            if _planning_backend_contract(old_backend)!=_planning_backend_contract(manifest):
                raise ValueError('Source-transition checkpoint requires the original numerical backend and physical GPU')
        self.report['planning_backend_manifest']=manifest
        self.report['route_guidance_version']=ROUTE_GUIDANCE_VERSION
        if self.route_guidance is None:raise ValueError('Joint planning requires replayable route guidance')
        if self.rebuild_context is not None:
            if (spec!=self.rebuild_context['scenario_spec'] or
                    str(manifest.get('gpu_uuid','')).removeprefix('GPU-')!=self.rebuild_context['compute_gpu_uuid'].removeprefix('GPU-')):
                raise ValueError('Rebuild requires its original frozen specification and physical GPU UUID')
            self.report['rebuild_search_policy']='route_first_with_per_site_pose_precision_v1'
        if state is not None:raise ValueError('Route-first search cannot resume an old station-first controller')
        if any('station_first' in row for row in self.route_guidance.history):
            raise ValueError('Route-first search requires its own compatible history')
        self.station_routes=None
        self.route_guidance.station_routes=None
        self.report['planning_order']='exact_complete_flight_then_conditional_ground_station'
        return None

    def save_checkpoint(self,state):
        self.report['planning_checkpoint']=state
        # generate() accounts the complete checkpoint operation as progress IO.
        self._write(account=False)

    def _write(self,account=True):
        if self.station_routes is not None:
            self.report['station_first']=self.station_routes.statistics()
        if self.report_path is not None:
            from generate_echoes import atomic_text
            started=time.perf_counter()
            try:
                self.report_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_text(self.report_path,json.dumps(self.report,separators=(',', ':'),
                    ensure_ascii=False,allow_nan=False)+'\n')
            finally:
                if account:self.timing['io_seconds']+=time.perf_counter()-started

    def finish(self, status, error):
        self.report.update(status=status, error=str(error))
        self._write()

    def _event(self,value):
        started=time.perf_counter()
        try:print(json.dumps(value),flush=True)
        finally:self.timing['io_seconds']+=time.perf_counter()-started

    def __call__(self, plan):
        from joint_station_search import resolve_joint_station, StationSearchExhausted
        validate_plan(plan)
        candidate = self.report["next_candidate_offset"]+1
        if self.report["candidates_tested"] >= self.report["candidate_budget"]:
            raise JointPlanningExhausted(f"{self.name}: joint planning candidate budget exhausted")
        actual = plan["metadata"]["search_diagnostics"]["geometry_candidate_index"]
        if actual != candidate:
            raise RuntimeError(f"Geometric candidate sequence changed: {actual} != {candidate}")
        spec = json.loads(json.dumps(plan["metadata"]["scenario_spec"]))
        if "scenario_spec" in self.report and self.report["scenario_spec"] != spec:
            raise RuntimeError("Joint planning must preserve the frozen episode specification")
        self.report.update(status="searching", active_candidate_index=candidate, scenario_spec=spec,
                           last_geometric_attempt=plan["metadata"]["quality"]["search_attempts"])
        self._write()
        self._event(dict(event="joint_candidate_start", episode=self.name,
                              candidate_index=candidate, scenario_spec=spec))
        trajectory = dict(name=self.name, number=int(self.name.rsplit('_',1)[-1]),
            ids=list(plan['metadata']['member_ids']),
            positions=np.asarray([f["group_positions_ned"] for f in plan["frames"]]),
            observer_positions=np.asarray([f['observer_reference_ned'] for f in plan['frames']]),
            tracking_start_frame=plan['metadata']['tracking_start_frame'],
            phases=[f['phase'] for f in plan['frames']],source_timestamps=[None]*len(plan['frames']))
        if plan['metadata'].get('target_reference') is not None:
            trajectory['target_reference']=copy.deepcopy(plan['metadata']['target_reference'])
        if spec.get('motion_policy',{}).get('version') in ('clear_approach_v4','expert_follow_v1'):
            from group_visibility import camera_position_from_body
            trajectory.update(camera_positions=np.asarray([camera_position_from_body(f['observer_reference_ned'],
                f['observer_orientation_wxyz'],plan['metadata']['camera_offset_body_m']) for f in plan['frames']]),
                sampling_assignment=copy.deepcopy(spec.get('sampling_assignment')),
                station_sampling_policy=copy.deepcopy(spec['station_sampling_policy']))
        try:
            kwargs=dict(candidate_budget=self.station_candidates,refinement_budget=self.station_refinements,
                seed=self.seed+candidate-1,ground=self.station_ground)
            if self.route_guidance is not None:kwargs['failure_frames']=self.route_guidance.failure_frames
            from echo_config_compat import scope_episode_config
            search_config=scope_episode_config(self.config,self.name)
            if self.station_routes is not None:
                search_config.setdefault('stations',{})[self.name]=self.station_routes.station_for_candidate()
            if self.rebuild_context is not None:
                kwargs['repair_policy']=self.rebuild_context['repair_policy']
            started=time.perf_counter()
            try:
                resolved, selection = resolve_joint_station(search_config,trajectory,**kwargs)
            finally:self.timing['station_search_seconds']+=time.perf_counter()-started
            if self.rebuild_context is not None:
                # The station is selected only after the legal flight route.
                # Check physical pose, ignoring changing proposal diagnostics.
                site=resolved['stations'][self.name]
                route_hash=rebuild_geometry_digest(plan)
                for rejected in self.rebuild_context['rejected_candidates']:
                    if rejected['geometry_sha256']!=route_hash:continue
                    evidence=Path(rejected['plan_path'])
                    if hashlib.sha256(evidence.read_bytes()).hexdigest()!=rejected['plan_sha256']:
                        raise ValueError('Rejected plan evidence changed during search')
                    old_site=json.loads(evidence.read_text())['metadata']['radar_station']
                    if (site['position_ned_m']==old_site['position_ned_m']
                            and float(site['heading_deg'])%360==float(old_site['heading_deg'])%360):
                        failed=sorted({frame for evidence in rejected['failure_evidence']
                                       for frame in evidence['failed_frames']})
                        raise StationSearchExhausted(dict(passed=False,
                            failure_reason='previous_actual_capture_rf_rejection',
                            failed_frames=failed,best_station=copy.deepcopy(site),
                            rebuild_context_sha256=self.rebuild_context['context_sha256'],
                            rejected_plan_sha256=rejected['plan_sha256'],
                            external_failure_evidence=copy.deepcopy(rejected['failure_evidence'])))
        except StationSearchExhausted as exc:
            self.report["candidates_tested"] += 1
            self.report["next_candidate_offset"] = candidate
            self.report["active_candidate_index"] = None
            rejection=dict(candidate_index=candidate,
                geometry_attempt=plan["metadata"]["quality"]["search_attempts"],
                error=str(exc), station_search=exc.report)
            if self.route_guidance is not None:
                started=time.perf_counter()
                try:rejection['route_guidance']=self.route_guidance.reject(candidate,plan,exc.report)
                finally:self.timing['guidance_seconds']+=time.perf_counter()-started
            self.report["rejections"].append(rejection)
            exhausted = self.report["candidates_tested"] >= self.report["candidate_budget"]
            self.report["status"] = "budget_exhausted" if exhausted else "searching"
            self._write()
            self._event(dict(event="joint_candidate_rejected", episode=self.name,
                                  candidate_index=candidate, scenario_spec=spec,
                                  station_search=exc.report))
            return False
        # A resolver must never relax the physical/noisy-IQ quality policy.
        if resolved.get("range_separation") != self.config.get("range_separation"):
            raise RuntimeError("Station search changed the range separation policy")
        from joint_station_search import validate_fixed_station_planning
        validate_fixed_station_planning(resolved,self.name)
        if self.station_routes is not None:
            self.station_routes.validate_resolved_station(resolved['stations'][self.name])
        plan['metadata']['radar_station']=json.loads(json.dumps(resolved['stations'][self.name]))
        plan['metadata']['range_separation_policy']=json.loads(json.dumps(resolved.get('range_separation',{})))
        if resolved.get('radar_dataset_policy') is not None:plan['metadata']['radar_dataset_policy']=resolved['radar_dataset_policy']
        from plan_validation import observer_detectability_policy
        observer_policy=observer_detectability_policy(resolved)
        if observer_policy is not None:
            plan['metadata']['observer_detectability_policy']=observer_policy
            plan['metadata']['observer_detectability_acceptance']=copy.deepcopy(selection['observer_detectability'])
        validate_plan(plan)
        # Standalone multi-episode runs retain unrelated frozen stations. Copy
        # them only once on acceptance, never for each rejected route/site.
        unrelated={key:value for key,value in self.config.get('stations',{}).items() if key!=self.name}
        if unrelated:
            resolved['stations']={**copy.deepcopy(unrelated),**resolved.get('stations',{})}
        self.config = resolved
        if self.rebuild_context is not None:
            plan['metadata']['rebuild_context']=rebuild_context_identity(self.rebuild_context)
        self.report.update(status="accepted", candidates_tested=self.report["candidates_tested"]+1,
                           next_candidate_offset=candidate, active_candidate_index=None,
                           station_search=selection)
        self._write()
        plan["metadata"]["joint_planning"] = json.loads(json.dumps(
            {key:value for key,value in self.report.items() if key!='planning_checkpoint'}))
        self._event(dict(event="joint_candidate_accepted", episode=self.name,
                              candidate_index=candidate, scenario_spec=spec,
                              station_search=selection))
        return True


def check_existing(plan, args, index):
    """Reuse only a valid, compatible frozen scenario; never overwrite its file."""
    validate_plan(plan)
    meta = plan["metadata"]
    if meta.get('motion_policy',{}).get('version')=='expert_follow_v1':
        for key,value in dict(seed=args.seed+index-1,image_width=args.width,image_height=args.height,hfov_deg=args.hfov).items():
            if meta.get(key)!=value:raise ValueError('Existing expert plan differs from requested '+key)
        if Path(meta['udf_path']).resolve()!=Path(args.udf).resolve():raise ValueError('Existing expert plan uses another map')
        current=json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text())
        if (meta.get('formation_geometry_version')!=current.get('formation_geometry_version')
                or meta.get('formation_member_count_choices')!=formation_member_choices(current)
                or meta.get('observer_view_policy')!=current.get('observer_view_policy')
                or meta.get('expert_follow_policy')!=current.get('expert_follow')):
            raise ValueError('Existing expert plan uses different formation/view/motion settings; use a new output root')
        return
    if meta.get('motion_policy',{}).get('version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1'):
        for key,value in dict(seed=args.seed+index-1,image_width=args.width,image_height=args.height,hfov_deg=args.hfov).items():
            if meta.get(key)!=value:raise ValueError('Existing clear-approach plan differs from requested '+key)
        if Path(meta['udf_path']).resolve()!=Path(args.udf).resolve():raise ValueError('Existing clear-approach plan uses another map')
        current=json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text())
        bounds=current['formation_spacing_distribution_m']
        if meta.get('formation_spacing_bounds_m')!=[bounds['low'],bounds['high']]:raise ValueError('Existing continuous spacing bounds differ')
        if meta.get('formation_member_count_choices')!=formation_member_choices(current):raise ValueError('Existing count distribution differs')
        clarity=current['clear_approach'];recorded=meta['motion_policy']
        for key in ('min_target_bbox_size_px','min_target_visible_pixels','initial_height_agl_bounds_m','minimum_frames','maximum_frames'):
            if recorded.get(key)!=clarity[key]:raise ValueError('Existing clear-view setting differs: '+key)
        for key in ('navigation_step_m','tracking_step_m','target_step_m','frame_interval_s'):
            if recorded.get(key)!=current[key]:raise ValueError('Existing movement differs: '+key)
        return
    # validate_plan already checks the frozen count against this plan's own
    # mapping. New defaults must not invalidate or rewrite historical plans.
    if meta.get("group_size_policy") != "fixed_per_formation":
        raise ValueError("Existing plan uses a different formation-count policy; preserve it and regenerate")
    if meta.get("observer_initial_height_agl_m") != 10. or "observer_initial_ground_z_ned_m" not in meta:
        raise ValueError("Existing plan predates the 10m local-ground start rule; preserve it and use new episode numbers (--start 6)")
    expected = dict(seed=args.seed+index-1, image_width=args.width,
                    image_height=args.height, hfov_deg=args.hfov)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Existing plan {key}={meta.get(key)!r} differs from requested {value!r}; "
                             "choose new episode numbers or a new --output-dir")
    if Path(meta["udf_path"]).resolve() != Path(args.udf).resolve():
        raise ValueError("Existing plan uses a different UDF; choose a new --output-dir")
    if meta.get("formation_spacing_policy") != SPACING_POLICY or meta.get("formation_geometry_version") != GEOMETRY_VERSION:
        raise ValueError("Existing plan uses a different spacing/geometry policy; preserve it and regenerate")
    spacing_sampling = meta.get("uniform_sampling", {}).get("formation_spacing_m", {})
    if spacing_sampling != sampling_metadata()["formation_spacing_m"]:
        raise ValueError("Existing plan uses different formation spacing bounds; preserve it and regenerate")
    sampling = meta.get("uniform_sampling", {}).get("tracking_path_length_m", {})
    values = sampling_metadata(args.tracking_min_distance, args.tracking_max_distance)["tracking_path_length_m"]["values"]
    if sampling.get("values") != values:
        raise ValueError("Existing plan uses different tracking path sampling bounds; choose new episode numbers")
    radius = meta.get("route_parameters", {}).get("turn_radius_m")
    if radius is not None and not args.turn_radius_min <= radius <= args.turn_radius_max:
        raise ValueError("Existing plan turn radius is outside requested bounds; choose new episode numbers")


def main(argv=None, *, resources=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--udf", default="/data7/ysq/OurVLN/Plandataset/udf_cache/city_10_udf_1.0m.npy")
    from runtime_layout import directory
    parser.add_argument("--output-dir", type=Path, default=directory(Path(__file__).resolve().parents[1],"plans"))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--echo-config", type=Path,
                        default=Path(__file__).resolve().parents[1]/"configs/echo_config.json",
                        help="Fixed-station range-separation requirements checked before accepting plans")
    default_movement=motion_parameters()
    available=default_movement['tracking_path_length_values_m']
    clear_motion=default_movement.get('version') in ('clear_approach_v3','clear_approach_v4','expert_follow_v1')
    parser.add_argument("--tracking-min-distance", type=float, default=min(available))
    parser.add_argument("--tracking-max-distance", type=float, default=max(available))
    parser.add_argument("--start", "--start-index", dest="start_index", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=15000,
                        help="Geometry search budget; low ground starts need more placement attempts")
    parser.add_argument("--radar-candidates", type=int, default=8,
                        help="Maximum geometrically valid routes to test per joint planning round")
    parser.add_argument("--radar-candidate-offset", type=int, default=0,
                        help="Skip this many deterministic geometric candidates already tested")
    parser.add_argument("--route-guidance-history", type=Path,
                        help="Replayable feedback for every previously rejected route")
    parser.add_argument("--station-candidates", type=int, default=1200,
                        help="Legacy route-first station budget; random station-first mode uses planning_search.json")
    parser.add_argument("--station-refinements", type=int, default=300,
                        help="Legacy station refinement budget; station-first routes keep each drawn site fixed")
    parser.add_argument("--joint-report", type=Path,
                        help="Incremental joint planning report for a single episode")
    parser.add_argument("--rebuild-context",type=Path,
                        help="Immutable actual-capture failure evidence for a fresh frozen-spec generation")
    parser.add_argument('--frozen-scenario',type=Path,
                        help='Fresh route/station search preserving exact episode, seed and complete scenario_spec JSON')
    parser.add_argument('--planning-resampling-context',type=Path,
                        help='Journaled bounded-search redraw provenance; never changes acceptance rules')
    parser.add_argument("--resume-attempts",type=Path,
                        help="Resume a compatible committed attempt checkpoint from an existing joint report")
    parser.add_argument('--checkpoint-source-transition',type=Path,
                        help='Audited configuration-scope source transition for the exact --resume-attempts report')
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--hfov", type=float, default=90.)
    parser.add_argument("--turn-radius-min", type=float, default=1000.)
    parser.add_argument("--turn-radius-max", type=float, default=1500.)
    parser.add_argument("--no-progress", action="store_true", help="Disable terminal progress bars")
    parser.add_argument("--no-plots", action="store_true", help="Skip offline plan previews")
    parser.add_argument("--plot-dir", type=Path,
                        help="Override per-capture plan PNG locations with a flat directory")
    args = parser.parse_args(argv)
    if args.count < 1 or args.start_index < 1 or args.attempts < 1:
        parser.error("count, start and attempts must be positive")
    if (args.radar_candidates < 1 or args.radar_candidate_offset < 0 or
            args.station_candidates < 1 or args.station_refinements < 0):
        parser.error("Invalid joint planning search budget")
    if args.joint_report is not None and args.count != 1:
        parser.error("--joint-report requires --count 1")
    frozen_scenario=None
    if args.frozen_scenario is not None:
        if args.count!=1:parser.error('--frozen-scenario requires --count 1')
        frozen_scenario=load_frozen_scenario(args.frozen_scenario,
            f'episode_{args.start_index:06d}',args.seed+args.start_index-1)
    resampling_context=None
    if args.planning_resampling_context is not None:
        from planning_resampling import digest
        resampling_context=json.loads(args.planning_resampling_context.read_text())
        scenario=dict(episode=f'episode_{args.start_index:06d}',seed=args.seed+args.start_index-1,
                      scenario_spec=frozen_scenario)
        if (args.count!=1 or frozen_scenario is None or resampling_context.get('version')!=1
                or resampling_context.get('episode')!=scenario['episode']
                or resampling_context.get('seed')!=scenario['seed']
                or resampling_context.get('scenario_sha256')!=digest(scenario)):
            parser.error('Resampling provenance differs from the requested frozen scenario')
    if args.route_guidance_history is not None and args.count != 1:
        parser.error("--route-guidance-history requires --count 1")
    rebuild_context=None
    if args.rebuild_context is not None:
        if args.count!=1:
            parser.error('--rebuild-context requires --count 1')
        existing_rebuild=args.output_dir/f'episode_{args.start_index:06d}.json'
        if args.joint_report is None and not existing_rebuild.is_file():
            parser.error('A fresh rebuild search requires --joint-report')
        rebuild_context=load_rebuild_context(args.rebuild_context,
            episode=f'episode_{args.start_index:06d}',seed=args.seed+args.start_index-1)
        if args.resume_attempts is not None:
            previous=json.loads(args.resume_attempts.read_text())
            if previous.get('rebuild_context')!=rebuild_context_identity(rebuild_context):
                parser.error('A rebuild may only resume its own generation; never migrate an old checkpoint')
    if args.resume_attempts is not None:
        if args.count!=1 or args.joint_report is None:parser.error('--resume-attempts requires --count 1 and a new --joint-report')
        if args.resume_attempts.resolve()==args.joint_report.resolve():parser.error('Resume input report must be preserved; choose a new --joint-report')
    checkpoint_source_transition=None
    if args.checkpoint_source_transition is not None:
        if args.resume_attempts is None or args.rebuild_context is not None:
            parser.error('--checkpoint-source-transition requires --resume-attempts and cannot migrate a rebuild controller')
        checkpoint_source_transition=load_checkpoint_source_transition(args.checkpoint_source_transition,
            args.resume_attempts,f'episode_{args.start_index:06d}',args.seed+args.start_index-1)
    tracking_bounds_valid=(0 <= args.tracking_min_distance <= args.tracking_max_distance if clear_motion else
                           0 < args.tracking_min_distance <= args.tracking_max_distance)
    if (args.width < 1 or args.height < 1 or not 0 < args.hfov < 180 or
            not tracking_bounds_valid or
            any(x not in available for x in (args.tracking_min_distance, args.tracking_max_distance)) or
            not 500. <= args.turn_radius_min < args.turn_radius_max):
        parser.error("Invalid image/FOV, tracking path bounds/configured grid, or turn radius bounds; zero tracking tail is allowed only for clear-approach policies")
    args.output_dir = args.output_dir.resolve()
    if args.plot_dir is not None:args.plot_dir = args.plot_dir.resolve()
    destinations = [args.output_dir/("episode_%06d.json" % i) for i in range(args.start_index, args.start_index+args.count)]
    from generate_echoes import write_json
    from generate_echoes_fast import resolve_config
    echo_config=json.loads(args.echo_config.read_text())
    from group_visibility import render_quality_policy
    quality=render_quality_policy(json.loads((Path(__file__).resolve().parents[1]/'configs/dataset_config.json').read_text()))
    import os
    if quality is not None and quality['enabled'] and os.environ.get('CGT_RENDER_QUALIFIED_PLANNING')!='1':
        parser.error('Render qualification is enabled: use build_dataset.sh --planning-root NEW_ROOT --phase plan --render-qualified-planning; standalone geometry is not an accepted dataset plan')
    from joint_station_search import validate_fixed_station_planning
    validate_fixed_station_planning(echo_config)
    if rebuild_context is not None:
        from echo_config_compat import config_identity
        name=rebuild_context['episode']
        if rebuild_rf_instrument_identity(echo_config)!=rebuild_context['rf_instrument_identity']:
            raise ValueError('Rebuild RF instrument or formal quality policy changed')
        # A completed plan may carry normalized single-station settings from its
        # frozen IQ. Only new/resumed searches require the unselected input form.
        if not destinations[0].exists():
            if name in echo_config.get('stations',{}):
                raise ValueError('Fresh rebuild requires an unselected station, not the failed plan station')
            if config_identity(echo_config,name)!=rebuild_context['search_config_identity']:
                raise ValueError('Rebuild RF search configuration changed')
    def check_station(plan,name):
        from echo_config_compat import preserve_plan_range_policy,scope_episode_config
        from plan_validation import observer_detectability_policy,frozen_observer_detectability_policy
        requested=observer_detectability_policy(echo_config)
        if requested is not None and frozen_observer_detectability_policy(plan['metadata']) is None:
            raise ValueError('Existing plan lacks the new detectability acceptance; create a genuine fresh plan')
        if frozen_scenario is not None and plan['metadata']['scenario_spec']!=frozen_scenario:
            raise ValueError('Existing plan differs from the requested complete frozen scenario')
        trajectory=dict(name=name,positions=np.asarray([f["group_positions_ned"] for f in plan["frames"]]),
            observer_positions=np.asarray([f['observer_reference_ned'] for f in plan['frames']]))
        if plan['metadata'].get('target_reference') is not None:
            trajectory['target_reference']=copy.deepcopy(plan['metadata']['target_reference'])
        if plan['metadata'].get('motion_policy',{}).get('version') in ('clear_approach_v4','expert_follow_v1'):
            from group_visibility import camera_position_from_body
            trajectory.update(camera_positions=np.asarray([camera_position_from_body(f['observer_reference_ned'],
                f['observer_orientation_wxyz'],plan['metadata']['camera_offset_body_m']) for f in plan['frames']]),
                sampling_assignment=copy.deepcopy(plan['metadata'].get('sampling_assignment')),
                station_sampling_policy=copy.deepcopy(plan['metadata']['station_sampling_policy']))
        frozen = plan["metadata"].get("radar_station")
        candidate_config = preserve_plan_range_policy(scope_episode_config(echo_config,name),plan)
        if frozen is not None:
            configured = candidate_config.setdefault("stations", {}).get(name)
            if configured is not None and configured != frozen:
                raise ValueError(f"{name}: configured station differs from the existing frozen plan")
            candidate_config["stations"][name] = frozen
        station = dict(candidate_config["station_defaults"], **candidate_config.get("stations", {}).get(name, {}))
        if station.get("position_ned_m") is None:
            raise ValueError(f"{name}: existing plan has no frozen station; refusing to select a different site")
        from station_ground import validate_declared_station
        validate_declared_station(station)
        resolved,_=resolve_config(candidate_config,[trajectory])
        echo_config.setdefault('stations',{})[name]=resolved['stations'][name]
    # Check the entire selected existing batch before creating any new plans.
    existing = {}
    for index, destination in enumerate(destinations, start=args.start_index):
        if destination.exists() or destination.is_symlink():
            try:
                plan = json.loads(destination.read_text())
                check_existing(plan, args, index)
                if (rebuild_context is not None and
                        plan['metadata'].get('rebuild_context')!=rebuild_context_identity(rebuild_context)):
                    raise ValueError('Existing plan does not belong to the requested rebuild generation')
                check_station(plan,destination.stem)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                parser.error(f"Cannot reuse {destination}: {exc}")
            existing[destination] = plan
    # Historical unmarked stations need no new map load. New AGL records were
    # independently rechecked above; no frozen station is moved on reuse.
    field = ((resources.distance_field(args.udf) if resources is not None else DistanceField(args.udf))
             if len(existing) < len(destinations) else None)
    if field is not None:
        from station_ground import get_ground_surface
        ground = resources.ground_surface() if resources is not None else get_ground_surface()
    else:
        ground = None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clear_default=motion_parameters().get("version") in ("clear_approach_v3","clear_approach_v4","expert_follow_v1")
    used_frame_counts = set() if clear_default else {len(plan["frames"]) for plan in existing.values()}
    with tqdm(total=args.count, desc="Generate trajectories", unit="episode",
              dynamic_ncols=True, disable=args.no_progress) as overall:
        for index, destination in enumerate(destinations, start=args.start_index):
            if destination in existing:
                plan = existing[destination]
                status = "reused_validated"
            else:
                from planning_guidance import RouteGuidance,load_history,load_attempt_checkpoint
                guidance_seed=args.seed+index-1
                checkpoint_state=load_attempt_checkpoint(args.resume_attempts) if args.resume_attempts is not None else None
                if checkpoint_state is not None and args.route_guidance_history is None:
                    history=checkpoint_state['route_guidance_state']['history']
                else:history=load_history(args.route_guidance_history,guidance_seed,args.radar_candidate_offset)
                guidance=RouteGuidance(guidance_seed,history)
                acceptor = JointPlanAcceptor(echo_config, destination.stem, args.seed+index-1,
                    candidate_budget=args.radar_candidates, candidate_offset=args.radar_candidate_offset,
                    station_candidates=args.station_candidates, station_refinements=args.station_refinements,
                    report_path=args.joint_report, geometry_attempts=args.attempts, ground=ground,
                    route_guidance=guidance,rebuild_context=rebuild_context,
                    checkpoint_source_transition=checkpoint_source_transition)
                with tqdm(total=args.attempts, desc=f"{destination.stem} search budget", unit="try",
                          dynamic_ncols=True, position=1, leave=False, disable=args.no_progress) as search:
                    def on_attempt(completed, rejected):
                        search.update(completed-search.n)
                        search.set_postfix(rejected=sum(rejected.values()), refresh=False)
                    planning_timing={}
                    try:
                        plan = generate(field, args.seed+index-1, attempts=args.attempts,
                                        width=args.width, height=args.height, hfov_deg=args.hfov,
                                        turn_radius_range=(args.turn_radius_min, args.turn_radius_max),
                                        tracking_min_distance=args.tracking_min_distance,
                                        tracking_max_distance=args.tracking_max_distance,
                                        exclude_total_frame_counts=used_frame_counts,
                                        progress_callback=None if args.no_progress else on_attempt, ground=ground,
                                        accept_plan_callback=acceptor, candidate_offset=args.radar_candidate_offset,
                                        route_guidance=guidance,timing=planning_timing,checkpoint_state=checkpoint_state,
                                        frozen_scenario=frozen_scenario)
                    except JointPlanningExhausted:
                        raise
                    except Exception as exc:
                        status = "geometry_exhausted" if str(exc).startswith("No safe route for frozen scenario ") else "error"
                        acceptor.finish(status, exc)
                        raise
                    finally:
                        acceptor.report['planning_timing']=planning_timing
                        acceptor.report['timing_scope']='generate call; final report/plan/config/preview writes excluded'
                        acceptor._write()
                if resampling_context is not None:
                    plan['metadata']['planning_resampling']=copy.deepcopy(resampling_context)
                validate_plan(plan)
                echo_config = acceptor.config
                plan["metadata"]["radar_station"]=echo_config["stations"][destination.stem]
                plan["metadata"]["range_separation_policy"]=echo_config.get("range_separation",{})
                with destination.open("x", encoding="utf-8") as output:
                    output.write(json.dumps(plan, separators=(",", ":")))
                status = "generated"
            if not clear_default:used_frame_counts.add(len(plan["frames"]))
            if json.loads(args.echo_config.read_text())!=echo_config:
                write_json(args.echo_config,echo_config)
            overall.update(1)
            tqdm.write(json.dumps(dict(plan=str(destination), status=status,
                                      spec=plan["metadata"]["scenario_spec"], frame_count=len(plan["frames"]),
                                      quality=plan["metadata"]["quality"])), file=sys.stdout)
    if not args.no_plots:
        from plot_trajectories import save_plan_preview
        with tqdm(total=len(destinations), desc="Plot planned trajectories", unit="plot",
                  dynamic_ncols=True, disable=args.no_progress) as progress:
            for destination in destinations:
                save_plan_preview(destination, output_dir=args.plot_dir)
                progress.update(1)
        print(f"Plan previews: {args.plot_dir or 'data/episode_*/trajectory_plan.png (saved during planning)'}", flush=True)


if __name__ == "__main__":
    main()
