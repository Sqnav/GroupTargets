"""Deterministic observed-group state. Never updates the individual observations."""
import numpy as np
from .robust_aggregation import aggregate


def group_state(members):
    n=len(members.ids);active=np.flatnonzero(members.valid)
    relative=np.zeros((n,3));relative_velocity=np.zeros((n,3));lomo=[]
    if not len(active):return dict(valid=False,member_count=0,center=None,spatial_covariance=None,
        center_measurement_covariance=None,eigenvalues=None,principal_axis=None,principal_axis_valid=False,
        bounds_min=None,bounds_max=None,observed_min=None,observed_max=None,aggregation_weights=np.empty(0),
        velocity=None,velocity_valid=False,velocity_member_count=0,
        relative_positions=relative,relative_position_valid=members.valid.copy(),
        relative_velocities=relative_velocity,relative_velocity_valid=np.zeros(n,bool),
        leave_one_out=[dict(excluded_track_id=int(tid),valid=False,peer_count=0,center=None,
            spatial_covariance=None,relative_position=None,velocity=None,velocity_valid=False,
            velocity_member_count=0,relative_velocity=None,relative_velocity_valid=False) for tid in members.ids])
    positions=members.positions[active];confidence=members.confidence[active]
    state=aggregate(positions,confidence);center=state['center'];weights=state.pop('weights')
    # Shape covariance measures spatial spread, not confidence in the center.
    state['spatial_covariance']=state.pop('covariance')
    state['center_measurement_covariance']=(weights[:,None,None]**2*members.covariance[active]).sum(axis=0)
    state['center_covariance_assumption']='independent member errors; shared camera/extrinsic errors not modeled'
    state['bounds_kind']='coordinate-wise 5th/95th percentiles; observed_min/max also saved'
    state['aggregation_weights']=weights
    relative[active]=positions-center
    vi=np.flatnonzero(members.velocity_valid&(members.association_confidence>=.1))
    velocity=aggregate(members.velocities[vi],members.confidence[vi]) if len(vi) else None
    velocity_vector=velocity['center'] if velocity else np.zeros(3)
    relative_velocity[vi]=members.velocities[vi]-velocity_vector
    for i in range(n):
        peers=active[active!=i]
        peer=aggregate(members.positions[peers],members.confidence[peers])
        peer_vi=vi[vi!=i]
        peer_velocity=aggregate(members.velocities[peer_vi],members.confidence[peer_vi]) if len(peer_vi) else None
        peer_velocity_vector=peer_velocity['center'] if peer_velocity else None
        relative_velocity_valid=peer_velocity is not None and bool(members.velocity_valid[i] and members.association_confidence[i]>=.1)
        lomo.append(dict(excluded_track_id=int(members.ids[i]),valid=peer is not None,
            peer_count=len(peers),center=peer['center'] if peer else None,
            spatial_covariance=peer['covariance'] if peer else None,
            relative_position=members.positions[i]-peer['center'] if peer and members.valid[i] else None,
            velocity=peer_velocity_vector,velocity_valid=peer_velocity is not None,
            velocity_member_count=len(peer_vi),
            relative_velocity=members.velocities[i]-peer_velocity_vector if relative_velocity_valid else None,
            relative_velocity_valid=relative_velocity_valid))
    state.update(valid=True,member_count=len(active),velocity=velocity_vector,velocity_valid=velocity is not None,
        velocity_member_count=len(vi),relative_positions=relative,relative_position_valid=members.valid.copy(),
        relative_velocities=relative_velocity,relative_velocity_valid=members.velocity_valid&(members.association_confidence>=.1),
        leave_one_out=lomo,scope='currently observed valid members; missing members are not imputed')
    return state
