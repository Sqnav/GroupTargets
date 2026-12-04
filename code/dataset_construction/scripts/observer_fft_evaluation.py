"""Shared planning reference evaluation, independent of spectrum export."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def evaluate(detections,label,gate):
    truth=np.asarray(label["target_positions_ned_m"],float)
    result=dict(truth_count=len(truth),truth_positions_ned_m=truth.tolist(),truth_ids=label["target_ids"],
                gate_m=gate,matched_count=0,matches=[],missed_truth_count=len(truth),unmatched_candidate_count=len(detections))
    if not detections:return result
    estimate=np.array([d["position_ned_m"] for d in detections])
    distance=np.linalg.norm(estimate[:,None]-truth[None,:],axis=2)
    a,b=linear_sum_assignment(np.where(distance<=gate,distance,1e6))
    matches=[dict(candidate_id=int(detections[i].get('candidate_id',i+1)),truth_id=label["target_ids"][j],position_error_m=float(distance[i,j]))
             for i,j in zip(a,b) if distance[i,j]<=gate]
    result.update(matches=matches,matched_count=len(matches),missed_truth_count=len(truth)-len(matches),
                  unmatched_candidate_count=len(detections)-len(matches))
    return result

def evaluate_mixture(detections,label,gate,instrument=None):
    """Post-hoc group/observer metrics from one joint scatterer assignment.

    This function runs only after IQ-only detection. A matched observer peak is
    never reported as an estimated group member or a group false positive.
    Unmatched spectral components remain unclassified; truth does not label
    them as group detections in the online output.
    """
    reference=label.get('observer_reference')
    if reference is None:return dict(evaluation=evaluate(detections,label,gate))
    if not isinstance(reference,dict):raise ValueError('Invalid observer_reference')
    included=reference.get('included_in_iq')
    if type(included) is not bool:raise ValueError('observer_reference.included_in_iq must be explicit bool')
    position=np.asarray(reference.get('position_ned_m'),float)
    if position.shape!=(3,) or not np.isfinite(position).all():raise ValueError('Invalid observer reference position')
    ids=list(label['target_ids']);positions=list(label['target_positions_ned_m'])
    observer_id='__observer_reference__'
    if observer_id in ids:raise ValueError('Reserved observer reference ID conflicts with a group member')
    if included:ids.append(observer_id);positions.append(position.tolist())
    all_result=evaluate(detections,dict(target_ids=ids,target_positions_ned_m=positions),gate)
    all_result['reference_position_convention']='all physical NED scatterer positions; aliases are not unwrapped by FFT'
    apparent=np.asarray(reference.get('apparent_position_ned_m',position),float)
    if apparent.shape!=(3,) or not np.isfinite(apparent).all():raise ValueError('Invalid apparent observer reference position')
    observable_positions=list(label['target_positions_ned_m'])+([apparent.tolist()] if included else [])
    observable=evaluate(detections,dict(target_ids=ids,target_positions_ned_m=observable_positions),gate)
    observable['reference_position_convention']='physical group positions + observer apparent range/array-mirror position; evaluation only'
    observer_matches=[item for item in observable['matches'] if item['truth_id']==observer_id]
    physical_observer_matches=[item for item in all_result['matches'] if item['truth_id']==observer_id]
    group_matches=[item for item in observable['matches'] if item['truth_id']!=observer_id]
    group=dict(truth_count=len(label['target_ids']),truth_positions_ned_m=label['target_positions_ned_m'],
        truth_ids=label['target_ids'],gate_m=gate,matched_count=len(group_matches),matches=group_matches,
        missed_truth_count=len(label['target_ids'])-len(group_matches),
        unmatched_candidate_count=observable['unmatched_candidate_count'],
        assignment_scope='joint observable group+included observer apparent-position assignment, partitioned for evaluation only',
        observer_matched_candidate_ids_excluded_evaluation_only=[m['candidate_id'] for m in observer_matches],
        estimated_group_count=None,
        count_note='Online FFT candidates include all scatterers; no group/observer classification is inferred')
    observer=dict(included_in_iq=included,truth_count=int(included),position_ned_m=position.tolist(),
        matched_count=len(observer_matches),matches=observer_matches,missed_truth_count=int(included)-len(observer_matches),
        physical_doppler_hz=reference.get('physical_doppler_hz'),apparent_doppler_hz=reference.get('apparent_doppler_hz'),
        apparent_radial_velocity_m_s=reference.get('apparent_radial_velocity_m_s'),
        doppler_aliased=reference.get('doppler_aliased'),doppler_error_reference='apparent sampled Doppler, not unwrapped physical velocity',
        physical_matched_count=len(physical_observer_matches),physical_matches=physical_observer_matches,
        apparent_position_ned_m=apparent.tolist(),
        matched_apparent_position_error_m=observer_matches[0]['position_error_m'] if observer_matches else None)
    by_id={int(d.get('candidate_id',i+1)):d for i,d in enumerate(detections)}
    if observer_matches:
        selected=by_id[observer_matches[0]['candidate_id']]
        observer['physical_position_error_of_apparent_match_m']=float(np.linalg.norm(np.asarray(selected['position_ned_m'])-position))
    else:observer['physical_position_error_of_apparent_match_m']=None
    if observer_matches and reference.get('apparent_doppler_hz') is not None:
        selected=by_id[observer_matches[0]['candidate_id']]
        error=float(selected['doppler_hz'])-float(reference['apparent_doppler_hz'])
        if instrument is not None:
            prf=1/float(instrument['pulse_interval_s']);error=(error+prf/2)%prf-prf/2
        observer['matched_apparent_doppler_error_hz']=abs(error)
    else:
        observer['matched_apparent_doppler_error_hz']=None
    return dict(evaluation=group,evaluation_all_scatterers=all_result,evaluation_observable_scatterers=observable,evaluation_observer=observer,
        observer_reference_evaluation_only={key:reference[key] for key in
            ('included_in_iq','position_ned_m','physical_doppler_hz','apparent_doppler_hz','apparent_radial_velocity_m_s','doppler_aliased',
             'apparent_position_ned_m','apparent_range_m','range_aliased','front_back_ambiguous') if key in reference})
