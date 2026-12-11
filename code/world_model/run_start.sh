#!/usr/bin/env bash
# Raw fusion observations -> group state -> G3-A/B fixed-cohort G2.
# Source/schema checks rebuild stale sequence caches and preserve incompatible old G2 checkpoints.
# No IMM/Kalman observation update; all eligible GPUs train with DDP.
set -euo pipefail
export CGT_GPU_MAX_UTIL=none
export CGT_GPU_MIN_FREE_GIB=20
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU
export PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON="${WORLD_MODEL_PYTHON:-${MULTIMODAL_FUSION_PYTHON:-/home/ysq/.conda/envs/ysq_eval/bin/python}}"
exec "$PYTHON" -B -u -m world_model.scripts.workflow "$@"
