#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${MULTIMODAL_FUSION_PYTHON:-${ECHO_PROCESSING_PYTHON:-/opt/anaconda3/bin/python}}"
exec "$PYTHON" -B runtime_resources.py --kind cpu -- \
  "$PYTHON" -B -u -m multimodal_fusion.plotting "$@"
