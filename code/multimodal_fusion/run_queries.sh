#!/usr/bin/env bash
set -euo pipefail
# Fusion only: calibrated inputs -> D1/observer/D2 -> shared evidence -> B1/B2.
# Stops after localization training/evaluation; world_model has its own entry.
# Pictures: results/joint_processing/visualizations; --visualize-only skips training.
# B1/B2 use persistent DDP workers on all eligible GPUs; --parallel-mode single opts out.
# Existing checkpoints retain their global batch schedule; fresh runs use configs/training.json.
# Availability: no utilization threshold, free GPU memory > 20 GiB.
export CGT_GPU_MAX_UTIL=none
export CGT_GPU_MIN_FREE_GIB=20
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${MULTIMODAL_FUSION_PYTHON:-/home/ysq/.conda/envs/ysq_eval/bin/python}"
exec "$PYTHON" -B -u -m multimodal_fusion.workflow "$@"
