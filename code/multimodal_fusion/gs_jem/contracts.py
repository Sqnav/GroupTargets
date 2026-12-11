"""GS-JEM observation contract; unknown navigation errors remain unknown."""

SCHEMA = 'continuous_group_joint_echo_inputs_v2'
OBSERVER_FEATURE_NAMES = (
    [f'position_base_{axis}_m' for axis in 'xyz']
    + [f'velocity_base_{axis}_m_s' for axis in 'xyz']
    + [f'camera_to_base_{i}{j}' for i in range(3) for j in range(3)]
    + [f'position_covariance_{i}{j}_m2' for i, j in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))]
    + [f'velocity_covariance_{i}{j}_m2_s2' for i, j in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))]
    + ['navigation_minus_iq_time_s', 'velocity_interval_s', 'physical_time_s', 'support_certified']
)
OBSERVER_DIM = len(OBSERVER_FEATURE_NAMES)
RELATION_FEATURE_NAMES = [
    'image_dx', 'image_dy', 'ray_angle_rad', 'appearance_cosine',
    'relative_x', 'relative_y', 'relative_z', 'relative_vx', 'relative_vy', 'relative_vz',
    'source_std_trace', 'target_std_trace', 'source_association', 'target_association',
]
PAIR_FIELDS = frozenset(('relation_edges', 'relation_edge_valid',
                        'relation_velocity_valid', 'relation_appearance_valid'))
MEMBER_FIELDS = frozenset(('roi','geometry','mu','sigma','ray_origin','ray_direction','member_valid',
    'detection_confidence','member_velocity','member_velocity_valid','group_features','relation_context',
    'lomo_center_measurement_covariance','lomo_center_covariance_valid'))

