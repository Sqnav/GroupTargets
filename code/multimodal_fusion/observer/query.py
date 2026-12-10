"""One causal navigation-predicted CPI support region in existing joint power."""
import json
from pathlib import Path
import numpy as np
from ..diagnostics.vision_geometry import rotation_wxyz
from ..scripts.common import atomic_json,digest,sha_file
from ..scripts.geometry import C,wrap_difference,verify_same_base
from ..scripts.radar import RadarVolume,FEATURES
from ..diagnostics.windows import WindowGeometry
from ..artifacts import atomic_npz

SCHEMA='observer_conditioned_4d_query_v1'
OPTICAL_SCHEMA='group_plus_observer_camera_optical_center_v1'
PIPELINE_OPTICAL_SCHEMA='group_plus_observer_camera_optical_center_pipeline_v1'
OPTICAL_SCHEMAS=frozenset((OPTICAL_SCHEMA,PIPELINE_OPTICAL_SCHEMA))
OPTICAL_REFERENCE='reported camera optical center'


def validate_optical_center_reference(metadata,capture_frames,echo_frames,atol_m=1e-6):
    """Validate the source contract, separately from pose-only operational queries.

    Frames may be mappings keyed by integer frame_idx or lists of frame rows.
    Echo reference fields are certification/diagnostic inputs only: they never
    initialize navigation state, velocity, query support or radar features.
    """
    def indexed(rows):
        if isinstance(rows,dict):return rows
        indexed_rows={row['frame_idx']:row for row in rows}
        if len(indexed_rows)!=len(rows):raise ValueError('Duplicate optical reference frame index')
        return indexed_rows
    capture_frames=indexed(capture_frames);echo_frames=indexed(echo_frames)
    schema=metadata.get('schema_version',metadata.get('schema'))
    if schema not in OPTICAL_SCHEMAS:
        raise ValueError(f'Observer RF reference schema {schema!r} is unsupported; expected '
                         + ' or '.join(sorted(OPTICAL_SCHEMAS)))
    if schema==PIPELINE_OPTICAL_SCHEMA:
        # The dataset builder wraps the optical-center generator in a pipeline
        # adapter. Its file schema differs, while the RF point is still the
        # captured camera optical center, checked against every frame below.
        adapter=metadata.get('observer_reference_adapter',{})
        expected=dict(schema=PIPELINE_OPTICAL_SCHEMA,position_reference=OPTICAL_REFERENCE,
                      capture_position_field='camera.camera_position_ned')
        if not isinstance(adapter,dict) or any(adapter.get(k)!=v for k,v in expected.items()):
            raise ValueError('Observer pipeline adapter must use the reported camera optical center')
        if metadata.get('status')!='complete':
            raise ValueError('Observer optical-center pipeline IQ is incomplete')
    declared=metadata.get('observer_reference',{})
    if declared.get('position_reference')!=OPTICAL_REFERENCE or declared.get('included_in_group') is not False:
        raise ValueError('Observer metadata must declare the camera optical center outside the group')
    if set(capture_frames)!=set(echo_frames):raise ValueError('Capture/echo frame indices differ')
    body={};errors=[]
    for fid in sorted(capture_frames):
        camera=np.asarray(capture_frames[fid]['camera']['camera_position_ned'],float)
        reference=echo_frames[fid].get('observer_reference',{})
        if reference.get('position_reference') not in (OPTICAL_REFERENCE,OPTICAL_REFERENCE+'; body navigation retained separately'):
            raise ValueError('Observer frame reference is not the reported camera optical center')
        if reference.get('included_in_group') is not False or reference.get('included_in_iq') is not True:
            raise ValueError('Observer must occur in IQ and stay outside the group')
        position=np.asarray(reference.get('position_ned_m'),float)
        if camera.shape!=(3,) or position.shape!=(3,) or not np.isfinite(camera).all() or not np.isfinite(position).all():
            raise ValueError('Observer/camera reference positions must be finite three-vectors')
        error=float(np.linalg.norm(position-camera));errors.append(error)
        if not np.allclose(position,camera,atol=atol_m,rtol=0):
            raise ValueError('Observer RF reference position differs from captured camera optical center')
        if 'body_position_ned_m' in reference:
            value=np.asarray(reference['body_position_ned_m'],float)
            if value.shape!=(3,) or not np.isfinite(value).all():raise ValueError('Invalid separate observer body position')
            body[str(fid)]=value.tolist()
    return dict(schema=schema,position_reference=OPTICAL_REFERENCE,validated_frames=len(errors),
        maximum_position_error_m=max(errors,default=0.),tolerance_m=atol_m,
        reference_body_positions_ned_m=body,body_reference_used_for_query=False,
        role='source coordinate consistency only; not estimator input or independent navigation calibration')


def navigation_state(frames,fid,interval,coordinate):
    """Consume reported self pose only. Never access group or observer_reference."""
    current=frames[fid]['camera'];position=np.asarray(current['camera_position_ned'],float)
    quaternion=np.asarray(current['camera_orientation_wxyz'],float);rotation_wxyz(quaternion)
    origin=np.asarray(coordinate['origin_ned']);basis=np.asarray(coordinate['basis_columns_in_ned'])
    previous=max((index for index in frames if index<fid),default=None)
    velocity=np.full(3,np.nan);valid=False;dt=None
    if previous is not None:
        dt=(fid-previous)*interval
        if dt<=0:raise ValueError('Navigation time must increase')
        past=np.asarray(frames[previous]['camera']['camera_position_ned'],float)
        velocity=(position-past)/dt@basis;valid=bool(np.isfinite(velocity).all())
    if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('Invalid observer navigation position')
    return dict(position_base_local=(position-origin)@basis,velocity_base_local=velocity,velocity_valid=valid,
        orientation_wxyz=quaternion,velocity_interval_s=dt,previous_frame_idx=previous,
        physical_time_s=fid*interval,position_reference='reported camera optical center',
        navigation_source='capture camera pose; causal backward difference in physical time',
        attitude_role='RF point already at optical center; no second mount translation or attitude-dependent RCS model',
        uncertainty_status='navigation covariance unavailable; native-bin support margin is not calibrated uncertainty')


def cpi_support(record,nav,geometry):
    pulse_count=int(record['radar_processing'].get('iq_shape',[40])[0]);pri=float(record['radar_processing']['pulse_interval_s'])
    times=np.arange(pulse_count)*pri;position=np.asarray(nav['position_base_local']);velocity=np.asarray(nav['velocity_base_local'])
    positions=np.full((pulse_count,3),np.nan)
    if nav['velocity_valid']:positions=position+times[:,None]*velocity
    else:positions[0]=position
    queries=np.full((pulse_count,4),np.nan);core=[];halo=[];full_doppler=[]
    range_period=len(geometry.axes[0])*(geometry.axes[0][1]-geometry.axes[0][0])
    doppler_period=len(geometry.axes[1])*(geometry.axes[1][1]-geometry.axes[1][0])
    wave=C/record['radar_processing']['carrier_hz'];range_alias=False;doppler_alias=False
    for index,p in enumerate(positions):
        r=float(np.linalg.norm(p))
        if not np.isfinite(r) or r<=1e-8:continue
        fd=-2*float(p@velocity/r)/wave if nav['velocity_valid'] else np.nan
        range_alias|=bool(r>=range_period)
        in_band=bool(np.isfinite(fd) and geometry.axes[1][0]<=fd<geometry.axes[1][0]+doppler_period)
        doppler_alias|=bool(np.isfinite(fd) and not in_band)
        narrow=bool(in_band and (record['semantics']['velocity_axis_verified'] or record['config']['allow_unverified_doppler_prior']))
        q=np.asarray([r%range_period,fd,p[1]/r,p[2]/r]);queries[index]=q;full_doppler.append(not narrow)
        for half,output in ((record['config']['local_half_width_bins'],core),(record['config']['background_half_width_bins'],halo)):
            indices=[]
            for dimension,(value,width,axis) in enumerate(zip(q,half,geometry.axes)):
                if dimension==1 and not narrow:indices.append(range(len(axis)));continue
                period=len(axis)*(axis[1]-axis[0]);center=int(np.argmin(abs(wrap_difference(axis,value,period))))
                indices.append(np.arange(center-width,center+width+1)%len(axis))
            output.append(geometry.key(indices))
    core=list(dict.fromkeys(core));halo=list(dict.fromkeys(halo))
    def union(keys):
        parts=[geometry.cells(key) for key in keys]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0,np.int32)
    valid_keys=bool(core and any(geometry.count(key) for key in core))
    spacing_y=float(record.get('spacing_y_m',wave/2));spacing_z=float(record.get('spacing_z_m',wave/2))
    diagonal=np.hypot((geometry.shape[2]-1)*spacing_y,(geometry.shape[3]-1)*spacing_z)
    fraunhofer=2*diagonal*diagonal/wave
    ranges=np.linalg.norm(positions,axis=1);finite_ranges=ranges[np.isfinite(ranges)]
    return dict(times=times,positions=positions,queries=queries,core_keys=core,halo_keys=halo,
        core_ids=union(core),halo_ids=union(halo),full_doppler=all(full_doppler),range_aliased=range_alias,doppler_alias_possible=doppler_alias,
        valid=valid_keys,cpi_valid=bool(valid_keys and nav['velocity_valid']),
        near_field_possible=bool(len(finite_ranges) and finite_ranges.min()<fraunhofer),fraunhofer_distance_m=float(fraunhofer),
        support_certified=False,
        cpi_status='constant_velocity_CPI_prediction' if nav['velocity_valid'] else 'position_only_velocity_unavailable',
        support_definition='union of native local FFT windows over predicted pulse positions; planar two-sided directions',
        time_definition='t[p]=p*PRI; capture pose is CPI start, matching the existing synthesis convention')


def read_cells(volume,ids):
    if not len(ids):return np.empty(0,float)
    stride=volume.joint.shape[2]*volume.joint.shape[3];rd=ids//stride;r=rd//volume.joint.shape[1]
    d=rd%volume.joint.shape[1];uv=ids%stride;values=np.empty(len(ids),float)
    ranges=np.unique(r)
    for run in np.split(ranges,np.flatnonzero(np.diff(ranges)>1)+1):
        keep=np.isin(r,run)
        indices=[run,np.arange(volume.joint.shape[1]),np.arange(volume.joint.shape[2]),np.arange(volume.joint.shape[3])]
        slab,_=volume._slab(indices)
        local=(r[keep]-run[0])*volume.joint.shape[1]*stride+d[keep]*stride+uv[keep]
        values[keep]=slab.ravel()[local]
    return values


def cpi_interpolation(volume,support):
    """Interpolate every finite pulse hypothesis only after Doppler acceptance.

    The profile/window statistics retain their broad Doppler fallback. A finite
    velocity hypothesis alone must not silently reintroduce a narrow Doppler
    observation when its physical axis has not been verified.
    """
    queries=np.asarray(support['queries']);eligible=np.isfinite(queries).all(axis=1)
    values=np.full(len(queries),np.nan);weights=np.full(len(queries),np.nan)
    verified=bool(volume.velocity_axis_verified)
    if verified:
        for index in np.flatnonzero(eligible):
            value,coverage=volume.interpolate(queries[index]);weights[index]=coverage
            if value is not None and np.isfinite(value):values[index]=value
    valid=np.isfinite(values);count=int(valid.sum())
    return dict(pulse_power=values,pulse_valid_weight=weights,pulse_valid=valid,
        mean_power=float(values[valid].mean()) if count else None,
        max_power=float(values[valid].max()) if count else None,
        valid_pulse_fraction=float(count/len(queries)) if len(queries) else 0.,
        eligible_pulses=int(eligible.sum()),valid_pulses=count,
        mean_valid_weight=float(weights[np.isfinite(weights)].mean()) if np.isfinite(weights).any() else None,
        physical_velocity_axis_verified=verified,
        status='verified_doppler_CPI_aggregation' if verified else 'disabled_physical_velocity_axis_unverified',
        feature20_definition='mean valid four-dimensional interpolated power over all predicted CPI pulses',
        feature21_definition='mean positive-corner validity weight over all eligible CPI pulse hypotheses')


def support_features(volume,support,geometry,interpolation=None):
    ids=support['core_ids'];background=np.setdiff1d(support['halo_ids'],ids,assume_unique=True)
    features=np.full(24,np.nan);profile=np.full(40,np.nan);peak=np.full(4,np.nan)
    power=read_cells(volume,ids);bg=read_cells(volume,background)
    features[22:]=[len(ids),len(background)]
    if not len(ids):return features,profile,peak
    raw=[]
    for key in support['core_keys']:
        grid=np.meshgrid(*key,indexing='ij');raw.append(np.ravel_multi_index([g.ravel() for g in grid],geometry.shape))
    features[5]=len(ids)/len(np.unique(np.concatenate(raw)))
    features[:3]=[power.max(),power.mean(),power.sum()]
    if len(bg):features[3]=np.median(bg)
    if features[0]>0 and np.isfinite(features[3]):
        floor=volume.config['contrast_floor_power'];features[4]=10*np.log10((features[0]+floor)/(features[3]+floor))
    indices=np.asarray(np.unravel_index(ids,geometry.shape)).T
    for index in range(40):
        selected=indices[:,1]==index
        if selected.any():profile[index]=power[selected].mean()
    q=support['queries'][0]
    interpolation=cpi_interpolation(volume,support) if interpolation is None else interpolation
    if interpolation['mean_power'] is not None:features[20]=interpolation['mean_power']
    if interpolation['mean_valid_weight'] is not None:features[21]=interpolation['mean_valid_weight']
    if features[2]>0:
        weights=power/features[2];best=int(np.argmax(power));peak=np.asarray([axis[indices[best,j]] for j,axis in enumerate(volume.axes)])
        features[6]=features[0]/features[2];nonzero=weights>0
        features[7]=-float(weights[nonzero]@np.log(weights[nonzero]))/np.log(len(ids)) if len(ids)>1 else 0.
        for j,axis in enumerate(volume.axes):
            reference=q[j] if np.isfinite(q[j]) else peak[j]
            delta=wrap_difference(axis[indices[:,j]],reference,volume.periods[j]);bins=delta/volume.steps[j]
            mean=float(weights@bins);features[12+j]=np.sqrt(max(0,float(weights@((bins-mean)**2))))
            if np.isfinite(q[j]):features[8+j]=mean;features[16+j]=wrap_difference(peak[j],q[j],volume.periods[j])
            if j==1 and support['full_doppler']:
                moment=weights@np.exp(2j*np.pi*bins/len(axis));resultant=min(float(abs(moment)),1.)
                features[9]=features[13]=np.nan
                if resultant>1e-12:
                    features[13]=np.sqrt(-2*np.log(resultant))*len(axis)/(2*np.pi)
                    if np.isfinite(q[j]):features[9]=np.angle(moment)*len(axis)/(2*np.pi)
    return features,profile,peak


def ensure_observer_query(record,arrays,nav,directory):
    directory=Path(directory);fid=record['frame_idx'];path=directory/f'frame_{fid:05d}.npz';receipt_path=path.with_suffix('.json')
    module=Path(__file__).resolve().parents[1]
    dependencies=('observer/query.py','scripts/radar.py','scripts/geometry.py','diagnostics/windows.py')
    binding=dict(schema=SCHEMA,implementation_sha256=digest({name:sha_file(module/name) for name in dependencies}),navigation=nav,
        radar_source=record['radar_source'],radar_processing=record['radar_processing'],config=record['config'])
    # JSON normalization gives arrays/nonfinite values one stable identity.
    key=digest(binding)
    try:
        saved=json.loads(receipt_path.read_text());signature=saved.pop('content_sha256')
        if digest(saved)==signature and saved['binding_sha256']==key and sha_file(path)==saved['npz_sha256']:
            with np.load(path,allow_pickle=False) as f:result={name:f[name] for name in f.files}
            return saved,result,True
    except (OSError,ValueError,KeyError,TypeError):pass
    source=Path(record['radar_source']['file'])
    if sha_file(source)!=record['radar_source']['sha256']:raise ValueError('Observer query HDF5 source SHA changed')
    geometry=WindowGeometry([arrays[k] for k in ('range_axis','doppler_axis','u_axis','v_axis')],arrays['rd_valid'],arrays['ae_valid'])
    support=cpi_support(record,nav,geometry)
    with RadarVolume(source,record['config']) as volume:
        verify_same_base(record['coordinate_transform'],volume.attrs)
        if any(not np.array_equal(a,b) for a,b in zip(volume.axes,geometry.axes)) or not np.array_equal(volume.rd,geometry.rd) or not np.array_equal(volume.ae,geometry.ae):
            raise ValueError('D1/HDF5 axes or validity masks differ')
        interpolation=cpi_interpolation(volume,support)
        features,profile,peak=support_features(volume,support,geometry,interpolation)
    output=dict(core_bin_ids=support['core_ids'],halo_bin_ids=support['halo_ids'],pulse_time_s=support['times'],
        pulse_position_base_local=support['positions'],pulse_query_r_fD_u_v=support['queries'],features=features,
        feature_valid=np.isfinite(features),feature_names=np.asarray([f[0] for f in FEATURES]),
        doppler_profile_power=profile,doppler_profile_valid=np.isfinite(profile),peak_r_fD_u_v=peak,
        pulse_interpolated_power=interpolation['pulse_power'],pulse_interpolation_valid=interpolation['pulse_valid'],
        pulse_interpolation_valid_weight=interpolation['pulse_valid_weight'])
    directory.mkdir(parents=True,exist_ok=True)
    atomic_npz(path,output)
    saved=dict(schema=SCHEMA,binding_sha256=key,binding=binding,npz_sha256=sha_file(path),episode_id=record['episode_id'],frame_idx=fid,
        navigation=nav,coordinate_frame='base_local',support={k:v for k,v in support.items() if k not in ('core_ids','halo_ids','positions','queries','times')},
        interpolation={k:v for k,v in interpolation.items() if k not in ('pulse_power','pulse_valid_weight','pulse_valid')},
        doppler_hypothesis_status=('verified_physical_axis' if interpolation['physical_velocity_axis_verified'] else
            'unverified_velocity_hypothesis_only; full Doppler support and no conditioned interpolation'),
        GT_group_used=False,observer_reference_used_for_query=False,trained_network=False,
        power_semantics='mixed IQ power support; no isolated observer echo power attribution',
        range_offset_rule='circular folded native range; D1 member range policy is unchanged')
    saved['content_sha256']=digest(saved);atomic_json(receipt_path,saved);saved.pop('content_sha256')
    return saved,output,False
