"""Frozen asset references, legacy actor origins and complete-mesh bounds."""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ASSET_IDS=tuple(f'UAV{i}' for i in range(1,21))
REFERENCE_SCHEMA='non_blade_mesh_aabb_v1'
REFERENCE_TABLE=ROOT/'configs/uav_reference_centers.json'
_REFERENCE_FIELDS=frozenset(('schema','asset_id','scale','center_local_ue_m_at_scale_1',
    'full_mesh_radius_about_center_m_at_scale_1','table_sha256','source_uasset_sha256',
    'source_uexp_sha256','selection_sha256'))
CORRECTION_VERSION='preserve_images_v1'
CORRECTION_ORIENTATION_SOURCE='frozen_plan_command_not_measured'
_CORRECTION_FIELDS=frozenset(('version','motion_reference','orientation_source','source_plan_path',
    'source_plan_sha256','source_metadata_sha256','source_frames_sha256','target_reference_schema',
    'images_and_observer_unchanged','legacy_constraints_reference'))


def _correction_contract(metadata,reference):
    planner=metadata.get('planner_metadata',{})
    scenario=metadata.get('scenario_spec',{})
    views=(metadata,planner,scenario,planner.get('scenario_spec',{}) if isinstance(planner,dict) else {})
    if any(not isinstance(value,dict) for value in views):
        raise ValueError('Correction metadata scopes must be objects')
    nested=[value['reference_center_correction'] for value in views[1:] if 'reference_center_correction' in value]
    if 'reference_center_correction' not in metadata:
        if nested:raise ValueError('Missing top-level reference-center correction contract')
        return None
    correction=metadata['reference_center_correction']
    if not isinstance(correction,dict) or set(correction)!=_CORRECTION_FIELDS:
        raise ValueError('Reference-center correction requires the complete known contract')
    expected=dict(version=CORRECTION_VERSION,motion_reference='legacy_actor_origin',
        orientation_source=CORRECTION_ORIENTATION_SOURCE,target_reference_schema=REFERENCE_SCHEMA,
        images_and_observer_unchanged=True,legacy_constraints_reference='legacy_actor_origin')
    if any(correction.get(key)!=value for key,value in expected.items()) or correction['images_and_observer_unchanged'] is not True:
        raise ValueError('Unknown or inconsistent reference-center correction policy')
    if reference is None:raise ValueError('Reference-center correction requires a frozen target reference')
    if any(value!=correction for value in nested):
        raise ValueError('Frozen reference-center correction contracts differ')
    if planner and planner.get('reference_center_correction')!=correction:
        raise ValueError('Captured correction contract differs from its frozen planner metadata')
    for value in views:
        if value and value.get('target_reference')!=reference:
            raise ValueError('Corrected metadata scopes must share the same frozen target reference')
    for key in ('source_plan_sha256','source_metadata_sha256','source_frames_sha256'):
        value=correction[key]
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid correction source digest: '+key)
    path=correction['source_plan_path']
    if not isinstance(path,str) or not path.strip() or '\x00' in path:
        raise ValueError('Correction source plan path must be a nonempty path string')
    return correction


def _positive(value,name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)):
        raise ValueError(name+' must be finite and positive')
    result=float(value)
    if not math.isfinite(result) or result<=0:raise ValueError(name+' must be finite and positive')
    return result


def _reference_values(reference):
    """Validate a frozen reference without I/O; geometry helpers stay pure."""
    if not isinstance(reference,dict) or set(reference)!=_REFERENCE_FIELDS:
        raise ValueError('Target reference must contain the complete frozen reference fields')
    if reference['schema']!=REFERENCE_SCHEMA or reference['asset_id'] not in ASSET_IDS:
        raise ValueError('Unknown target reference schema or asset')
    _positive(reference['scale'],'Target reference scale')
    _positive(reference['full_mesh_radius_about_center_m_at_scale_1'],'Full mesh radius about reference')
    center=reference['center_local_ue_m_at_scale_1']
    if (not isinstance(center,(list,tuple)) or len(center)!=3 or
            any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.integer,np.floating)) for v in center)
            or not np.isfinite(np.asarray(center,dtype=float)).all()):
        raise ValueError('Target reference offset must be three finite Unreal-local metres')
    for key in ('table_sha256','source_uasset_sha256','source_uexp_sha256','selection_sha256'):
        value=reference[key]
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid target reference '+key)
    return reference


def _asset_reference(asset,scale):
    scale=_positive(scale,'Target scale')
    try:raw=REFERENCE_TABLE.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError('New target-centred plans require '+str(REFERENCE_TABLE)) from exc
    table=json.loads(raw)
    if not isinstance(table,dict) or table.get('schema')!=REFERENCE_SCHEMA or not isinstance(table.get('assets'),dict):
        raise ValueError('Invalid UAV reference-centre table schema')
    entry=table['assets'].get(asset)
    if not isinstance(entry,dict):raise ValueError('Reference-centre table has no asset '+str(asset))
    fields=('center_local_ue_m_at_scale_1','full_mesh_radius_about_center_m_at_scale_1',
            'source_uasset_sha256','source_uexp_sha256','selection_sha256')
    if any(key not in entry for key in fields):raise ValueError('Incomplete reference-centre table entry for '+asset)
    reference=dict(schema=REFERENCE_SCHEMA,asset_id=asset,scale=scale,
                   table_sha256=hashlib.sha256(raw).hexdigest(),**{key:copy.deepcopy(entry[key]) for key in fields})
    _reference_values(reference)
    return reference


def reference_from_metadata(metadata):
    """Return a checked reference copy; absent everywhere means legacy origin.

    Nested frozen copies cannot be hidden by deleting the top-level declaration.
    Legacy metadata never reads the new asset table.
    """
    if not isinstance(metadata,dict):raise ValueError('Target reference metadata must be an object')
    raw_planner=metadata.get('planner_metadata',{})
    raw_scenario=metadata.get('scenario_spec',{})
    planner=raw_planner if isinstance(raw_planner,dict) else {}
    scenario=raw_scenario if isinstance(raw_scenario,dict) else {}
    raw_planner_scenario=planner.get('scenario_spec',{})
    planner_scenario=raw_planner_scenario if isinstance(raw_planner_scenario,dict) else {}
    views=(metadata,planner,scenario,planner_scenario)
    native_center_required=any(
        (isinstance(value.get('motion_policy'),dict) and value['motion_policy'].get('version') in ('clear_approach_v4','expert_follow_v1')) or
        str(value.get('schema_version','')).startswith(('city10_group_clear_approach_v8_',
            'city10_group_clear_approach_v9_','city10_group_expert_follow_v9_')) for value in views)
    declared_center=any(value.get('target_position_reference')==REFERENCE_SCHEMA or
        value.get('target_reference_schema')==REFERENCE_SCHEMA
        for value in views)
    if native_center_required and any('reference_center_correction' in value for value in views):
        raise ValueError('Native v4 centre-referenced data cannot use legacy Actor-origin correction')
    nested=[value['target_reference'] for value in (planner,scenario,planner_scenario) if 'target_reference' in value]
    if 'target_reference' not in metadata:
        if native_center_required or declared_center:raise ValueError('Native centre-referenced data requires its frozen non_blade_mesh_aabb_v1 target reference')
        if nested:raise ValueError('Missing top-level target reference for a centre-referenced frozen plan')
        _correction_contract(metadata,None)
        return None
    if any(not isinstance(value,dict) for value in (raw_planner,raw_scenario,raw_planner_scenario)):
        raise ValueError('Frozen planner/scenario metadata must be objects')
    reference=metadata['target_reference']
    _reference_values(reference)
    if any(value!=reference for value in nested):raise ValueError('Conflicting frozen target reference declarations')
    expected=_asset_reference(reference['asset_id'],reference['scale'])
    if reference!=expected:raise ValueError('Frozen target reference table SHA or asset values changed')
    for value in (metadata,planner,scenario,planner_scenario):
        if value.get('group_asset_id',reference['asset_id'])!=reference['asset_id']:
            raise ValueError('Target reference differs from the frozen group asset')
        assets=value.get('member_asset_ids')
        if assets is not None and (not isinstance(assets,list) or not assets or any(a!=reference['asset_id'] for a in assets)):
            raise ValueError('Target reference differs from the frozen member assets')
        if 'target_scale_multiplier' in value and _positive(value['target_scale_multiplier'],'Frozen target scale')!=reference['scale']:
            raise ValueError('Target reference differs from the frozen target scale')
    _correction_contract(metadata,reference)
    return copy.deepcopy(reference)


def correction_from_metadata(metadata):
    reference=reference_from_metadata(metadata)
    return copy.deepcopy(_correction_contract(metadata,reference))


def reference_offset_ned(reference,yaw):
    """Actor-to-reference world offset: yaw rotation after UE Z-up to NED."""
    if not np.isscalar(yaw) or isinstance(yaw,(bool,np.bool_)) or not math.isfinite(float(yaw)):
        raise ValueError('Target reference yaw must be finite')
    if reference is None:return np.zeros(3,dtype=float)
    _reference_values(reference)
    x,y,z=np.asarray(reference['center_local_ue_m_at_scale_1'],dtype=float)*reference['scale']
    c,s=math.cos(float(yaw)),math.sin(float(yaw))
    return np.array([c*x-s*y,s*x+c*y,-z],dtype=float)


def _positions(points):
    result=np.asarray(points,dtype=float)
    if result.ndim<1 or result.shape[-1]!=3 or not np.isfinite(result).all():
        raise ValueError('Target positions must be finite arrays with a final XYZ axis')
    return result


def actor_positions_for_reference(points,reference,yaw):
    """Convert requested centre positions to actor origins without mutation."""
    return _positions(points)-reference_offset_ned(reference,yaw)


def reference_positions_from_actor(points,reference,yaw):
    """Convert measured actor origins to reference positions without mutation."""
    return _positions(points)+reference_offset_ned(reference,yaw)


def motion_reference_positions(metadata,frame,*,source='actual'):
    """Use preserved origins only under the explicit image-preserving contract."""
    correction=correction_from_metadata(metadata)
    if source=='actual':
        group=frame.get('group',{})
        positions=_positions(group.get('positions_ned'))
        if correction is None:return positions
        validate_reference_frame(metadata,frame)
        origins=_positions(group.get('actor_origins_ned'))
    elif source=='plans':
        positions=_positions(frame.get('group_positions_ned'))
        if correction is None:return positions
        origins=_positions(frame.get('group_actor_origins_ned'))
        reference=reference_from_metadata(metadata)
        yaw=frame.get('target_yaw_rad',frame.get('observer_yaw_rad'))
        expected=reference_positions_from_actor(origins,reference,yaw)
        if expected.shape!=positions.shape or np.any(np.linalg.norm(expected-positions,axis=-1)>1e-8):
            raise ValueError('Corrected plan centers differ from preserved origins and commanded yaw')
        center=np.asarray(frame.get('group_center_ned'),float)
        if center.shape!=(3,) or np.linalg.norm(center-positions.mean(axis=0))>1e-8:
            raise ValueError('Corrected plan group center differs from member centers')
    else:raise ValueError('Motion-reference source must be actual or plans')
    if origins.shape!=positions.shape or origins.ndim!=2 or origins.shape[1:]!=(3,):
        raise ValueError('Corrected motion reference requires matching preserved actor origins')
    return origins


def validate_reference_frame(metadata,frame):
    """Check actual pose/centre consistency without moving or rewriting a row."""
    reference=reference_from_metadata(metadata)
    correction=_correction_contract(metadata,reference)
    group=frame.get('group') if isinstance(frame,dict) else None
    if not isinstance(group,dict):raise ValueError('Reference validation requires an actual group frame')
    if reference is None:
        if group.get('position_reference') not in (None,''):
            raise ValueError('Legacy metadata cannot declare centre-referenced group positions')
        return None
    if correction is None and group.get('orientation_source')==CORRECTION_ORIENTATION_SOURCE:
        raise ValueError('Command-inferred target orientations require a correction contract')
    if group.get('position_reference')!=reference['schema']:
        raise ValueError('Group positions do not declare the frozen target reference schema')
    positions=np.asarray(group.get('positions_ned'),dtype=float)
    origins=np.asarray(group.get('actor_origins_ned'),dtype=float)
    orientations=np.asarray(group.get('orientations_wxyz'),dtype=float)
    if (positions.ndim!=2 or positions.shape[1:]!=(3,) or len(positions)<1 or
            origins.shape!=positions.shape or orientations.shape!=(len(positions),4) or
            not all(np.isfinite(value).all() for value in (positions,origins,orientations))):
        raise ValueError('Require finite matching centre/origin[N,3] and quaternion[N,4] arrays')
    assets=metadata.get('member_asset_ids',metadata.get('target_asset_names'))
    if (not isinstance(assets,list) or len(assets)!=len(positions) or group.get('asset_ids')!=assets or
            any(asset!=reference['asset_id'] for asset in assets)):
        raise ValueError('Captured group assets differ from the frozen reference metadata')
    norms=np.linalg.norm(orientations,axis=1)
    if np.any(np.abs(norms-1.)>1e-6):raise ValueError('Actor orientations must be unit wxyz quaternions')
    orientations=orientations/norms[:,None]
    if correction is not None:
        if group.get('orientation_source')!=CORRECTION_ORIENTATION_SOURCE:
            raise ValueError('Corrected target orientation source must identify the frozen plan command')
        yaw=group.get('orientation_command_yaw_rad')
        if isinstance(yaw,(bool,np.bool_)) or not isinstance(yaw,(int,float)) or not math.isfinite(yaw):
            raise ValueError('Corrected target orientations require the finite original command yaw')
        expected=np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)])
        if np.any(np.minimum(np.linalg.norm(orientations-expected,axis=1),
                             np.linalg.norm(orientations+expected,axis=1))>1e-7):
            raise ValueError('Corrected target quaternions differ from the declared plan command')
    offset=np.asarray(reference['center_local_ue_m_at_scale_1'],dtype=float)*[1.,1.,-1.]*reference['scale']
    vector=orientations[:,1:]
    rotated=offset+2*np.cross(vector,np.cross(vector,offset)+orientations[:,0,None]*offset)
    if np.any(np.linalg.norm(origins+rotated-positions,axis=1)>1e-6):
        raise ValueError('Recorded centres differ from actor poses and the frozen reference offset')
    return reference

def random_asset_ids(seed,count):
    # Separate random stream: adding model selection does not redraw the route.
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),0x554156]))
    if count < 1:raise ValueError('Group must contain at least one member')
    asset=str(rng.choice(ASSET_IDS))
    return [asset]*count

def required_radius(assets,scale=3.,reference=None):
    if not assets or any(a not in ASSET_IDS for a in assets):
        raise ValueError('Asset IDs must be UAV1..UAV20')
    if not math.isfinite(scale) or scale<=0:raise ValueError('Target scale must be positive')
    if reference is not None:
        reference=reference_from_metadata(dict(target_reference=reference))
        if reference['scale']!=scale or any(a!=reference['asset_id'] for a in assets):
            raise ValueError('Reference radius requires the frozen asset and scale')
        return float(reference['full_mesh_radius_about_center_m_at_scale_1'])*scale
    catalog=json.loads((ROOT/'configs/uav_appearance.json').read_text())['assets']
    return max(float(catalog[a]['bounding_radius_m_at_scale_1'])*scale for a in assets)

def plan_asset_spec(seed,count,*,legacy_reference=False,asset_id=None):
    if asset_id is not None and asset_id not in ASSET_IDS:raise ValueError('Unknown assigned UAV asset')
    assets=random_asset_ids(seed,count) if asset_id is None else [asset_id]*count
    if type(legacy_reference) is not bool:raise ValueError('legacy_reference must be boolean')
    reference=None if legacy_reference else _asset_reference(assets[0],3.)
    result=dict(member_asset_ids=assets,group_asset_id=assets[0],asset_selection_policy='one_model_per_episode',target_scale_multiplier=3.,
        target_bounding_radius_m=max(1.5,required_radius(assets,reference=reference)+.10),
        asset_sampling=dict(distribution='uniform_one_model_per_episode',scope='episode',same_asset_for_all_members=True,choices=list(ASSET_IDS),
            seed=int(seed),stream_salt=0x554156,frozen_for_episode=True))
    if reference is not None:result['target_reference']=reference
    if asset_id is not None:result['asset_sampling'].update(distribution='assigned_balanced_scene_cell',assigned_asset_id=asset_id)
    return result

def resolve_asset_ids(metadata,selection='random',scale=3.):
    reference=reference_from_metadata(metadata)
    n=len(metadata['member_ids'])
    planned=metadata.get('member_asset_ids')
    if selection=='random':
        assets=list(planned) if planned is not None else random_asset_ids(metadata['seed'],n)
    else:
        choices=[x.strip() for x in selection.split(',') if x.strip()]
        if not choices:raise ValueError('Empty asset selection')
        assets=[choices[i%len(choices)] for i in range(n)]
    if len(assets)!=n:raise ValueError('One asset ID is required per group member')
    if len(set(assets))!=1:
        raise ValueError('All group members must use the same UAV asset; regenerate mixed-asset plans')
    if metadata.get('group_asset_id',assets[0])!=assets[0]:
        raise ValueError('Group asset ID differs from the member asset IDs')
    if planned is not None and assets!=planned:
        raise ValueError('Asset selection differs from the frozen plan; generate a new plan')
    if reference is not None and (reference['asset_id']!=assets[0] or reference['scale']!=scale):
        raise ValueError('Selected asset or scale differs from the frozen target reference')
    if required_radius(assets,scale,reference=reference)>float(metadata.get('target_bounding_radius_m',1.5))+1e-6:
        raise ValueError('Selected UAV mesh exceeds planned visibility bounds; generate a new plan with the 20-asset planner')
    return assets
