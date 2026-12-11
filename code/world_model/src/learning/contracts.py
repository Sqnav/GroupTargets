"""Shared physical definitions; changing these invalidates G2 caches/weights."""

GROUP_CONTRACT = 'fixed_origin_cohort_arithmetic_moments_v1'
MOTION_CONTRACT = 'independent_position_velocity_acceleration_support_v1'
GROUP_DEFINITION = (
    'cohort fixed by origin-alive tracks with a real observation in the history; '
    'center is the arithmetic mean and spatial covariance uses 1/N; '
    'group supervision requires unique GT anchors and future labels for every '
    'cohort member; incomplete cohorts retain individual supervision only'
)
