#!/usr/bin/env bash
set -euo pipefail
# GPU jobs use every memory/lock-eligible device, regardless of utilization.
export CGT_GPU_MAX_UTIL=none
export CGT_GPU_MIN_FREE_GIB=20
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd -- "$ROOT/../.." && pwd)"
cd "$PROJECT/code"
# Match PyTorch's GNU OpenMP runtime before NumPy/MKL is loaded; torchrun and
# spawned extraction/OOF workers inherit this setting.
export MKL_THREADING_LAYER=GNU
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
PYTHON="${UAV_VISION_PYTHON:-${RVL_PYTHON:-$PROJECT/.envs/uav_detection_deimv2/bin/python}}"
# Inference order: detection -> image-space association -> single-frame localization -> group -> images.
# Training uses configs/dataset_split.json: episodes 000001-000800 train, 000801-001000 validation.
# Default inference uses the final depth head for every episode; OOF is an explicit development option.
# Error frames are saved separately: detection/dinov3_rgb_errors and association/association_errors.
# Completed artifacts are validated and reused; CPU rendering defaults to 16 threads.
# Finally render group_state/visualizations/episode_XXXXXX/frame_XXXXX.png:
# 3-D predicted members/center/spatial spread/velocity compared with GT; repair missing images.
RESULTS_ROOT="${UAV_VISION_RESULTS_ROOT:-${RVL_RESULTS_ROOT:-$PROJECT/results/uav_vision}}"
exec "$PYTHON" -B -u -m uav_vision.scripts.workflow --results-root "$RESULTS_ROOT" "$@"
