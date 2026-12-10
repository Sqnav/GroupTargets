"""Conservative inter-member visibility from the frozen complete render mesh.

All positions and quaternion rotations use AirSim NED. Local body coordinates
are forward/right/down. Complete mesh convex hulls include the original blades;
disjoint projected hulls are sufficient for zero inter-member occlusion at a
saved pinhole-camera pose. The check does not certify detector recall, surface
texture, or visibility between unsaved frames.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt, maximum_filter
from scipy.spatial import ConvexHull

ROOT=Path(__file__).resolve().parents[1]
SELECTION_MANIFEST=ROOT/'configs/visibility_mesh_sources.json'
VERSION='full_render_mesh_projected_hulls_v1'
RENDER_QUALITY_VERSION='local_instance_contrast_v1'
RENDER_MEASUREMENT_VERSION='external_silhouette_support_v2'


def default_render_quality_policy():
    """Explicit initial engineering gates, not measured detector thresholds.

    A pilot with the packaged renderer is required before claiming a calibrated
    image-quality or detection acceptance rate. Dark target materials alone are
    never a rejection: all exposure checks compare target/background pairs.
    """
    return dict(enabled=True,version=RENDER_QUALITY_VERSION,
        calibration_status='engineering_initial_uncalibrated',
        minimum_instance_pixels=64,background_inner_radius_px=2,
        background_outer_radius_px=8,minimum_background_pixels=64,
        minimum_boundary_pixels=8,minimum_boundary_coverage=.8,
        minimum_boundary_contrast_fraction=.5,minimum_boundary_luma_delta=10.,
        minimum_boundary_color_delta=12.,underexposed_luma=12.,overexposed_luma=250.,
        maximum_joint_underexposed_fraction=.95,maximum_joint_overexposed_fraction=.95)


def validate_render_quality_policy(value,expected=None):
    """Validate a complete frozen policy; reject missing/unknown fields/drift."""
    template=default_render_quality_policy()
    if not isinstance(value,dict) or set(value)!=set(template):
        raise ValueError('Render quality policy must contain the complete known schema')
    if (type(value['enabled']) is not bool or value['version']!=RENDER_QUALITY_VERSION
            or value['calibration_status']!='engineering_initial_uncalibrated'):
        raise ValueError('Unknown render-quality version or unsupported calibration claim')
    for key in ('minimum_instance_pixels','background_inner_radius_px','background_outer_radius_px',
                'minimum_background_pixels','minimum_boundary_pixels'):
        if type(value[key]) is not int or not 1<=value[key]<=100000:
            raise ValueError('Render quality policy requires a positive integer: '+key)
    if (value['background_outer_radius_px']>64 or
            value['background_inner_radius_px']>=value['background_outer_radius_px']):
        raise ValueError('Render quality background ring must have 1 <= inner < outer <= 64 pixels')
    for key in ('minimum_boundary_coverage','minimum_boundary_contrast_fraction',
                'maximum_joint_underexposed_fraction','maximum_joint_overexposed_fraction'):
        if type(value[key]) not in (int,float) or not math.isfinite(value[key]) or not 0<value[key]<=1:
            raise ValueError('Render quality fraction must lie in (0,1]: '+key)
    for key in ('minimum_boundary_luma_delta','minimum_boundary_color_delta','underexposed_luma','overexposed_luma'):
        if type(value[key]) not in (int,float) or not math.isfinite(value[key]) or not 0<value[key]<=255:
            raise ValueError('Render quality threshold must lie in (0,255]: '+key)
    if value['underexposed_luma']>=value['overexposed_luma']:
        raise ValueError('Render quality dark threshold must precede the clipping threshold')
    if expected is not None and value!=validate_render_quality_policy(expected):
        raise ValueError('Frozen render-quality policy differs from its requested configuration')
    return copy.deepcopy(value)


def render_quality_policy(config_or_metadata,*,required=False):
    """Read an explicit policy, preserving legacy captures without this field.

    Dataset config may mirror the policy under clear_approach, but inconsistent
    mirrors fail rather than silently choosing one. Captured metadata stores the
    frozen complete policy at the top level.
    """
    if not isinstance(config_or_metadata,dict):raise ValueError('Render quality source must be a mapping')
    direct=config_or_metadata.get('render_quality_policy')
    nested=config_or_metadata.get('clear_approach',{})
    nested=nested.get('render_quality_policy') if isinstance(nested,dict) else None
    if direct is not None and nested is not None and direct!=nested:
        raise ValueError('Conflicting render-quality policy mirrors')
    value=direct if direct is not None else nested
    if value is None:
        if required:raise ValueError('An explicit render-quality policy is required')
        return None
    return validate_render_quality_policy(value)


def render_quality_policy_digest(value):
    policy=validate_render_quality_policy(value)
    return hashlib.sha256(json.dumps(policy,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _quality_masks(segmentation,shape,instance_ids,segmentation_colors_rgb,background_label,background_color_rgb):
    """Decode exact labels/masks without applying color tolerance or morphology."""
    seg=np.asarray(segmentation)
    if seg.ndim==3 and seg.dtype==np.bool_:
        if seg.shape[1:]!=shape:raise ValueError('Instance masks must be boolean N x H x W')
        masks=seg
        ids=list(range(1,len(masks)+1)) if instance_ids is None else list(instance_ids)
        if len(ids)!=len(masks):raise ValueError('Instance IDs and masks differ in length')
        occupied=np.any(masks,axis=0)
        if np.any(masks.sum(axis=0)>1):raise ValueError('Instance masks overlap; segmentation identity is ambiguous')
    elif seg.ndim==2 and np.issubdtype(seg.dtype,np.integer) and seg.dtype!=np.bool_:
        if seg.shape!=shape or instance_ids is None:raise ValueError('Integer segmentation requires matching H x W and explicit instance IDs')
        ids=list(instance_ids)
        if type(background_label) is not int:raise ValueError('Integer background label must be explicit')
        if background_label in ids:raise ValueError('A target instance ID cannot be the background label')
        masks=np.asarray([seg==identity for identity in ids],dtype=bool)
        occupied=seg!=background_label
    elif seg.ndim==3 and seg.shape==(*shape,3) and seg.dtype==np.uint8:
        if segmentation_colors_rgb is None:raise ValueError('RGB segmentation requires an exact target palette')
        colors=np.asarray(segmentation_colors_rgb)
        if (colors.ndim!=2 or colors.shape[1:]!=(3,) or not np.issubdtype(colors.dtype,np.integer)
                or np.any(colors<0) or np.any(colors>255)):
            raise ValueError('Segmentation colors must be an N x 3 integer RGB palette')
        background=np.asarray(background_color_rgb)
        if (background.shape!=(3,) or not np.issubdtype(background.dtype,np.integer)
                or np.any(background<0) or np.any(background>255)):
            raise ValueError('Segmentation background color must contain three RGB bytes')
        tuples=[tuple(map(int,color)) for color in colors]
        if len(set(tuples))!=len(tuples) or tuple(map(int,background)) in tuples:
            raise ValueError('Target palette colors must be unique and differ from background')
        ids=list(range(1,len(colors)+1)) if instance_ids is None else list(instance_ids)
        if len(ids)!=len(colors):raise ValueError('Instance IDs and RGB palette differ in length')
        # Lossless 24-bit RGB matching: avoid N full-image three-channel
        # comparisons and implicit int64 promotion of uint8 pixels.
        codes=((seg[:,:,0].astype(np.uint32)<<16)
               |(seg[:,:,1].astype(np.uint32)<<8)|seg[:,:,2].astype(np.uint32))
        packed=((colors[:,0].astype(np.uint32)<<16)
                |(colors[:,1].astype(np.uint32)<<8)|colors[:,2].astype(np.uint32))
        masks=np.asarray([codes==color for color in packed],dtype=bool)
        # Every non-background label is excluded, including unknown instances.
        occupied=codes!=((int(background[0])<<16)|(int(background[1])<<8)|int(background[2]))
    else:
        raise ValueError('Expected integer H x W labels, boolean N x H x W masks, or uint8 RGB labels')
    if not ids or len(ids)>100 or any(type(identity) not in (int,np.int32,np.int64) for identity in ids):
        raise ValueError('One to 100 integer target IDs are required')
    ids=[int(identity) for identity in ids]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate target IDs are ambiguous')
    return masks,occupied,ids


def evaluate_render_quality(image,segmentation,instance_ids=None,*,policy,channel_order='RGB',
        segmentation_colors_rgb=None,expected_pixels=None,expected_boxes_xywh=None,
        background_label=0,background_color_rgb=(0,0,0)):
    """Measure local target/background contrast on synchronized real renders.

    ``image`` is uint8 H x W x 3; channel order must be explicit. Segmentation
    colors always use RGB order, matching the collector's existing palette.
    Masks/labels are transient acceptance inputs, never detector/model inputs.

    A ring outside each actual instance mask supplies background pixels, with
    every other known label excluded. Background coverage is measured on the
    external silhouette: enclosed holes are not required to contain a clean
    background ring. Hole filling is used ONLY to select this coverage boundary;
    instance area, boxes, background samples and contrast retain the exact mask.
    All supported original boundary pixels (including internal edges) remain
    paired to their nearest valid ring pixel within the configured radius. Both
    luminance and RGB difference are measured; a textured whole-image mean or
    a mostly-empty bounding-box mean cannot substitute for target pixels.
    These are reproducible byte-space heuristics, not photometric calibration,
    detector recall, or a guarantee of visual recognition.
    """
    if policy is None:
        return dict(enabled=False,accepted=True,status='not_required_legacy',targets=[],
                    interpretation='No new image-quality claim for legacy data')
    settings=validate_render_quality_policy(policy)
    if not settings['enabled']:
        return dict(enabled=False,accepted=True,status='explicitly_disabled',targets=[])
    rgb=np.asarray(image)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or min(rgb.shape[:2])<2:
        raise ValueError('Render quality requires uint8 H x W x 3 image bytes')
    if channel_order not in ('RGB','BGR'):raise ValueError('Image channel_order must be RGB or BGR')
    if channel_order=='BGR':rgb=rgb[:,:,::-1]
    masks,occupied,ids=_quality_masks(segmentation,rgb.shape[:2],instance_ids,
        segmentation_colors_rgb,background_label,background_color_rgb)
    if expected_pixels is not None:
        if (len(expected_pixels)!=len(ids) or any(type(v) not in (int,np.int32,np.int64) or v<0 for v in expected_pixels)):
            raise ValueError('Expected instance pixel counts must be matching nonnegative integers')
    if expected_boxes_xywh is not None and len(expected_boxes_xywh)!=len(ids):
        raise ValueError('Expected instance boxes must match the target count')
    radius=settings['background_outer_radius_px'];inner=settings['background_inner_radius_px']
    # Square dilation establishes a Chebyshev ring; pairing below applies an
    # additional Euclidean-radius check to avoid accepting corner-only support.
    targets=[]
    for index,(mask,identity) in enumerate(zip(masks,ids)):
        yy,xx=np.nonzero(mask);count=int(len(xx));failures=[]
        measured_box=None if not count else [int(xx.min()),int(yy.min()),int(xx.max()-xx.min()+1),int(yy.max()-yy.min()+1)]
        if expected_pixels is not None and count!=int(expected_pixels[index]):failures.append('instance_pixel_count_mismatch')
        if expected_boxes_xywh is not None:
            box=expected_boxes_xywh[index]
            if box is not None:
                expected=np.asarray(box)
                if (expected.shape!=(4,) or not (np.issubdtype(expected.dtype,np.integer)
                        or np.issubdtype(expected.dtype,np.floating)) or not np.isfinite(expected).all()):
                    raise ValueError('Expected boxes must contain four finite x/y/w/h values or None')
                box=expected.tolist()
            if measured_box!=box:failures.append('instance_bbox_mismatch')
        if count<settings['minimum_instance_pixels']:failures.append('insufficient_instance_pixels')
        detail=dict(instance_id=identity,instance_pixels=count,bbox_xywh=measured_box,failures=failures,
                    boundary_pixels=0,background_pixels=0)
        if not count:
            detail.update(accepted=False);targets.append(detail);continue
        x0=max(0,int(xx.min())-radius);x1=min(rgb.shape[1],int(xx.max())+radius+1)
        y0=max(0,int(yy.min())-radius);y1=min(rgb.shape[0],int(yy.max())+radius+1)
        local=mask[y0:y1,x0:x1];taken=occupied[y0:y1,x0:x1]
        color=rgb[y0:y1,x0:x1].astype(np.float64)
        background=(maximum_filter(local,size=2*radius+1,mode='constant',cval=False)
            &~maximum_filter(local,size=2*inner+1,mode='constant',cval=False)&~taken)
        boundary=local&~binary_erosion(local,structure=np.ones((3,3),bool),border_value=0)
        # Narrow enclosed openings in guards/rotors can lose their entire
        # background to the exclusion band. That is missing measurement support,
        # not evidence of poor contrast. Require coverage of the outer silhouette
        # instead, without inventing filled target pixels or background colors.
        silhouette=binary_fill_holes(local)
        outer_boundary=local&~binary_erosion(silhouette,structure=np.ones((3,3),bool),border_value=0)
        n_background=int(background.sum());n_boundary=int(boundary.sum())
        detail.update(boundary_pixels=n_boundary,background_pixels=n_background)
        luma=color@np.asarray([.2126,.7152,.0722])
        detail['target_luma_p10_p50_p90']=[float(v) for v in np.quantile(luma[local],[.1,.5,.9])]
        if n_boundary<settings['minimum_boundary_pixels']:failures.append('insufficient_boundary_pixels')
        if n_background<settings['minimum_background_pixels']:failures.append('insufficient_background_pixels')
        if not n_background or not n_boundary:
            detail.update(accepted=False);targets.append(detail);continue
        distances,nearest=distance_transform_edt(~background,return_indices=True)
        by,bx=np.nonzero(boundary);supported=distances[by,bx]<=radius
        n_outer=int(outer_boundary.sum())
        n_outer_supported=int(np.count_nonzero(distances[outer_boundary]<=radius))
        coverage=float(n_outer_supported/n_outer) if n_outer else 0.
        detail.update(boundary_coverage=coverage,all_boundary_coverage=float(supported.mean()),
            boundary_supported_pixels=int(supported.sum()),outer_boundary_pixels=n_outer,
            outer_boundary_supported_pixels=n_outer_supported)
        if n_outer_supported<settings['minimum_boundary_pixels']:
            failures.append('insufficient_supported_outer_boundary_pixels')
        detail['background_luma_p10_p50_p90']=[float(v) for v in np.quantile(luma[background],[.1,.5,.9])]
        if coverage<settings['minimum_boundary_coverage']:failures.append('insufficient_local_boundary_support')
        if not supported.any():
            detail.update(accepted=False);targets.append(detail);continue
        by,bx=by[supported],bx[supported];ny,nx=nearest[:,by,bx]
        target_color=color[by,bx];background_color=color[ny,nx]
        target_luma=luma[by,bx];background_luma=luma[ny,nx]
        luma_delta=np.abs(target_luma-background_luma)
        color_delta=np.max(np.abs(target_color-background_color),axis=1)
        contrast=(luma_delta>=settings['minimum_boundary_luma_delta'])|(color_delta>=settings['minimum_boundary_color_delta'])
        fraction=float(contrast.mean());detail['boundary_contrast_fraction']=fraction
        detail['boundary_luma_delta_p10_p50_p90']=[float(v) for v in np.quantile(luma_delta,[.1,.5,.9])]
        detail['boundary_color_delta_p10_p50_p90']=[float(v) for v in np.quantile(color_delta,[.1,.5,.9])]
        dark=float(np.mean((target_luma<=settings['underexposed_luma'])&(background_luma<=settings['underexposed_luma'])))
        clipped=float(np.mean((target_luma>=settings['overexposed_luma'])&(background_luma>=settings['overexposed_luma'])))
        detail.update(joint_underexposed_fraction=dark,joint_overexposed_fraction=clipped)
        if fraction<settings['minimum_boundary_contrast_fraction']:failures.append('insufficient_target_background_contrast')
        if dark>settings['maximum_joint_underexposed_fraction']:failures.append('target_and_background_underexposed')
        if clipped>settings['maximum_joint_overexposed_fraction']:failures.append('target_and_background_clipped')
        detail['accepted']=not failures;targets.append(detail)
    failed=[v['instance_id'] for v in targets if not v['accepted']]
    return dict(enabled=True,version=RENDER_QUALITY_VERSION,measurement_version=RENDER_MEASUREMENT_VERSION,
        policy_sha256=render_quality_policy_digest(settings),
        calibration_status=settings['calibration_status'],calibrated=False,accepted=not failed,failed_instance_ids=failed,
        targets=targets,channel_order=channel_order,
        color_measurement='Rec709 gamma-coded uint8 luminance proxy and maximum RGB channel difference',
        interpretation='Engineering image-contrast acceptance only; not calibrated recognition or detector recall')


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _identity(path):
    st=Path(path).stat()
    return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)


@lru_cache(maxsize=4)
def _selection(identity):
    data=json.loads(SELECTION_MANIFEST.read_text())
    if _identity(SELECTION_MANIFEST)!=identity:raise ValueError('Visibility source manifest changed while reading')
    return data


@lru_cache(maxsize=64)
def _mesh_cached(asset,reference_json,selection_identity,source_identity):
    from uav_assets import reference_from_metadata
    reference=reference_from_metadata(dict(target_reference=json.loads(reference_json)))
    source=_selection(selection_identity)
    matches=[v for v in source['assets'] if v['asset']==asset]
    if len(matches)!=1:raise ValueError('Require one frozen full-mesh source for '+asset)
    entry=matches[0];path=Path(entry['source_vertex_map'])
    if _identity(path)!=source_identity:raise ValueError('Full mesh source changed during read')
    if _sha(path)!=entry['source_vertex_map_sha256']:
        raise ValueError('Full render mesh vertex-map SHA mismatch for '+asset)
    for key in ('source_uasset_sha256','source_uexp_sha256'):
        if entry[key]!=reference[key]:raise ValueError('Visibility mesh differs from target reference: '+key)
    with np.load(path,allow_pickle=False) as arrays:
        points=np.asarray(arrays['original_position_ue_cm'],dtype=np.float64)*.01
    if points.shape!=(entry['vertex_count'],3) or not np.isfinite(points).all():
        raise ValueError('Invalid complete render-mesh position buffer')
    centered=(points-np.asarray(reference['center_local_ue_m_at_scale_1']))*reference['scale']
    measured=float(np.linalg.norm(centered,axis=1).max())
    expected=reference['full_mesh_radius_about_center_m_at_scale_1']*reference['scale']
    if not np.isclose(measured,expected,atol=1e-6,rtol=1e-6):
        raise ValueError('Complete mesh radius differs from frozen target reference')
    # UE local Z is up; actor quaternion rotates its corresponding NED-local
    # forward/right/down vector. Never apply planner SIGN to a body vector.
    local=centered*np.array([1.,1.,-1.])
    hull=ConvexHull(local)
    vertices=np.ascontiguousarray(local[hull.vertices]);vertices.setflags(write=False)
    receipt=dict(version=VERSION,asset_id=asset,scale=reference['scale'],
        reference_table_sha256=reference['table_sha256'],
        source_selection_manifest_sha256=_sha(SELECTION_MANIFEST),
        source_vertex_map=str(path),source_vertex_map_sha256=entry['source_vertex_map_sha256'],
        source_uasset_sha256=entry['source_uasset_sha256'],source_uexp_sha256=entry['source_uexp_sha256'],
        complete_vertex_count=int(len(points)),convex_hull_vertex_count=int(len(vertices)),
        full_mesh_radius_m=measured,includes_original_blades=True,
        coordinate_transform='(UE_vertices_cm*0.01-reference_UE_m)*scale*[1,1,-1]; actor wxyz then camera inverse',
        interpretation='disjoint projected complete-mesh hulls imply no member-to-member occlusion at saved poses')
    if _identity(path)!=source_identity or _identity(SELECTION_MANIFEST)!=selection_identity:
        raise ValueError('Visibility geometry sources changed during validation')
    return vertices,receipt


def _mesh(reference):
    from uav_assets import reference_from_metadata
    reference=reference_from_metadata(dict(target_reference=reference))
    data=_selection(_identity(SELECTION_MANIFEST))
    matches=[x for x in data['assets'] if x['asset']==reference['asset_id']]
    if len(matches)!=1:raise ValueError('Missing full-mesh source')
    path=matches[0]['source_vertex_map']
    return _mesh_cached(reference['asset_id'],json.dumps(reference,sort_keys=True),
        _identity(SELECTION_MANIFEST),_identity(path))


def visibility_contract(reference):
    return copy.deepcopy(_mesh(reference)[1])


def full_mesh_hull_vertices(reference):
    """Read-only complete convex-hull vertices about the target reference."""
    return _mesh(reference)[0]


def validate_visibility_contract(reference,contract):
    expected=visibility_contract(reference)
    if not isinstance(contract,dict):raise ValueError('Missing frozen visibility geometry')
    if contract!=expected:
        # The deleted selection manifest is not recreated or assigned a false SHA.
        # Historical geometry is readable only when all actual mesh identities,
        # dimensions, reference offsets and derived hull measurements still match.
        key='source_selection_manifest_sha256'
        historical=_selection(_identity(SELECTION_MANIFEST)).get('historical_selection_manifest_sha256')
        if (contract.get(key)!=historical or {k:v for k,v in contract.items() if k!=key}!={k:v for k,v in expected.items() if k!=key}):
            raise ValueError('Frozen complete visibility geometry changed or is incomplete')
    return expected


def quaternion_matrix(quaternion):
    q=np.asarray(quaternion,float)
    if q.shape!=(4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1.)>1e-5:
        raise ValueError('Expected a finite unit wxyz quaternion')
    w,x,y,z=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def yaw_pitch_quaternion(yaw,pitch=0.):
    if not np.isfinite([yaw,pitch]).all():raise ValueError('Finite yaw and pitch required')
    cy,sy=np.cos(yaw/2),np.sin(yaw/2);cp,sp=np.cos(pitch/2),np.sin(pitch/2)
    return np.array([cy*cp,-sy*sp,cy*sp,sy*cp])


def look_at_orientation(observer_position_ned,center_ned):
    vector=np.asarray(center_ned,float)-np.asarray(observer_position_ned,float)
    if vector.shape!=(3,) or not np.isfinite(vector).all() or np.linalg.norm(vector)<1e-9:
        raise ValueError('Nonzero finite look-at displacement required')
    yaw=float(np.arctan2(vector[1],vector[0]))
    pitch=float(-np.arctan2(vector[2],np.linalg.norm(vector[:2])))
    return yaw,pitch,yaw_pitch_quaternion(yaw,pitch)


def camera_position_from_body(position_ned,orientation_wxyz,offset_body_m=(.46,0.,0.)):
    position=np.asarray(position_ned,float);offset=np.asarray(offset_body_m,float)
    if position.shape!=(3,) or offset.shape!=(3,) or not np.isfinite([position,offset]).all():
        raise ValueError('Finite camera position and mounting offset required')
    return position+quaternion_matrix(orientation_wxyz)@offset


def _polygon_gap(a,b):
    # Separating-axis theorem. A positive maximum gap is a certified lower
    # bound on Euclidean polygon distance, so requiring it >= margin is safe.
    edges=np.concatenate((np.roll(a,-1,axis=0)-a,np.roll(b,-1,axis=0)-b))
    normals=np.stack((-edges[:,1],edges[:,0]),axis=1)
    length=np.linalg.norm(normals,axis=1);normals=normals[length>1e-10]/length[length>1e-10,None]
    pa,pb=a@normals.T,b@normals.T
    return float(np.maximum(pb.min(0)-pa.max(0),pa.min(0)-pb.max(0)).max())


def planning_size_limits(policy, reference):
    """Convert rendered gates to conservative hull proxies, for planning only.

    Legacy contracts have no calibration and retain their original semantics.
    The empirical coefficients are not a visibility guarantee; segmentation
    checks in the collector remain mandatory and keep their original limits.
    """
    limits = dict(short=float(policy.get('min_bbox_short_side_px', 0.)),
        long=float(policy.get('min_bbox_long_side_px', 0.)),
        area=float(policy.get('min_bbox_area_px', 0.)),
        hull=float(policy.get('min_projected_hull_area_px', 0.)))
    calibration = policy.get('rendered_size_prediction')
    if calibration is None:
        return limits
    if (calibration.get('version') != 'asset_rendered_size_lower_envelope_v1'
            or calibration.get('asset_id') != reference['asset_id']
            or calibration.get('actual_render_validation_required') is not True):
        raise ValueError('Invalid rendered-size planning calibration')
    coef = calibration['coefficients']
    names = ('short_side_ratio', 'long_side_ratio', 'bbox_area_ratio', 'visible_pixels_per_hull_area')
    if any(not isinstance(coef.get(k), (float, int)) or not 0 < coef[k] <= 1 for k in names):
        raise ValueError('Rendered-size coefficients must be finite, positive and conservative')
    for key, name in zip(('short', 'long', 'area'), names):
        limits[key] /= coef[name]
    pixels = float(calibration['min_target_visible_pixels'])
    if not math.isfinite(pixels) or pixels <= 0:
        raise ValueError('Positive rendered pixel gate required')
    limits['hull'] = max(limits['hull'], pixels / coef[names[-1]])
    return limits


def evaluate_group_visibility(camera_position_ned,camera_orientation_wxyz,group_positions_ned,
        group_orientations_wxyz,reference,*,width=1280,height=720,hfov_deg=90.,policy=None,
        include_polygons=False):
    """Check full mesh projected hull separation, image bounds and size proxies.

    ``policy`` is a frozen engineering policy, never a learned/calibrated claim.
    Actual segmentation counts and detection calibration are separate checks.
    """
    policy={} if policy is None else policy
    margin=float(policy.get('image_margin_px',8.));gap_limit=float(policy.get('minimum_projection_gap_px',2.))
    limits=planning_size_limits(policy,reference)
    short_limit=limits['short'];long_limit=limits['long']
    area_limit=limits['hull'];bbox_area_limit=limits['area']
    if (not np.isfinite([width,height,hfov_deg,margin,gap_limit,short_limit,long_limit,area_limit,bbox_area_limit]).all()
            or width<=0 or height<=0 or not 0<hfov_deg<180 or min(margin,gap_limit,short_limit,long_limit,area_limit,bbox_area_limit)<0):
        raise ValueError('Invalid projected visibility policy or intrinsics')
    centers=np.asarray(group_positions_ned,float);quaternions=np.asarray(group_orientations_wxyz,float)
    camera=np.asarray(camera_position_ned,float);rotation=quaternion_matrix(camera_orientation_wxyz)
    if centers.ndim!=2 or centers.shape[1:]!=(3,) or quaternions.shape!=(len(centers),4) or not len(centers):
        raise ValueError('Matching group centers[N,3] and actor orientations[N,4] required')
    if camera.shape!=(3,) or not np.isfinite(centers).all() or not np.isfinite(camera).all():
        raise ValueError('Finite complete visibility geometry required')
    local,_=_mesh(reference);focal=width/(2*math.tan(math.radians(hfov_deg)/2))
    boxes=[];polygons=[];areas=[];depth_min=math.inf
    for center,q in zip(centers,quaternions):
        world=local@quaternion_matrix(q).T+center
        body=(world-camera)@rotation
        depth_min=min(depth_min,float(body[:,0].min()))
        if np.any(body[:,0]<=1e-6):
            return dict(accepted=False,failure='mesh_behind_camera',minimum_camera_forward_depth_m=depth_min)
        uv=np.column_stack((focal*body[:,1]/body[:,0]+width/2,focal*body[:,2]/body[:,0]+height/2))
        hull=ConvexHull(uv);polygon=uv[hull.vertices]
        polygons.append(polygon);areas.append(float(hull.volume))
        lo,hi=uv.min(0),uv.max(0);boxes.append([*lo,*(hi-lo)])
    boxes=np.asarray(boxes);short=boxes[:,2:].min(1);long=boxes[:,2:].max(1)
    border=np.minimum.reduce((boxes[:,0],boxes[:,1],width-boxes[:,0]-boxes[:,2],height-boxes[:,1]-boxes[:,3]))
    gaps=[];overlaps=[]
    for i in range(len(polygons)):
        for j in range(i+1,len(polygons)):
            value=_polygon_gap(polygons[i],polygons[j]);gaps.append(value)
            if value<gap_limit:overlaps.append(dict(member_indices=[i,j],separating_axis_gap_px=value))
    minimum_gap=min(gaps) if gaps else None
    bbox_area=boxes[:,2]*boxes[:,3]
    failure=('full_mesh_outside_image' if float(border.min())<margin else
        'member_projection_overlap_or_gap' if overlaps else
        'projected_target_too_small' if np.any(short<short_limit) or np.any(long<long_limit) or min(areas)<area_limit or np.any(bbox_area<bbox_area_limit) else None)
    result=dict(accepted=failure is None,failure=failure,version=VERSION,
        bbox_xywh=boxes.tolist(),bbox_area_px=bbox_area.tolist(),projected_hull_area_px=areas,
        minimum_projected_bbox_short_side_px=float(short.min()),minimum_projected_bbox_long_side_px=float(long.min()),
        minimum_projected_hull_area_px=float(min(areas)),minimum_fov_margin_px=float(border.min()),
        minimum_camera_forward_depth_m=depth_min,minimum_member_projection_gap_px=minimum_gap,
        rejected_pairs=overlaps,group_occlusion_free=not overlaps,
        includes_original_blades=True,actual_rendered_visibility_validation_required=True)
    if 'rendered_size_prediction' in policy:
        result['planning_size_limits']=limits
        result['rendered_size_prediction_version']=policy['rendered_size_prediction']['version']
    if include_polygons:result['projected_hulls_px']=[p.tolist() for p in polygons]
    return result
