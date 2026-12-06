#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${MULTIMODAL_FUSION_PYTHON:-/home/ysq/.conda/envs/ysq_eval/bin/python}"
exec "$PYTHON" -B -u -m multimodal_fusion.workflow "$@"
