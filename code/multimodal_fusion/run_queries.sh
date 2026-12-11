#!/usr/bin/env bash
set -euo pipefail
# Continuous GS-JEM: frozen vision/group + native radar -> Individual / Full.
# Fixed-depth D1/Phase E inputs are used only for frozen B2 comparison.
# Stops after localization training/evaluation; world_model has its own entry.
# Pictures: localization/GS_JEM_CONTINUOUS/visualizations; --visualize-only skips training.
# Training uses DDP on all eligible GPUs; --parallel-mode single opts out.
# GS-JEM configuration: configs/gs_jem.json; outputs: localization/GS_JEM_CONTINUOUS.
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
