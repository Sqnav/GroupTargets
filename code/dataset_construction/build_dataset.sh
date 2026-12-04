#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
PYTHON=/data7/ysq/GroupTargets/.venv/bin/python
# All generation phases are scheduled by one coordinator. Monitoring shares
# this entry point and never initializes a batch or starts a simulator.
if [[ ${1:-} == --monitor ]]; then
  shift
  exec "$PYTHON" -B ../runtime_resources.py --kind cpu -- "$PYTHON" -u scripts/monitor_dataset.py "$@"
fi
exec "$PYTHON" -B ../runtime_resources.py --kind dataset -- "$PYTHON" -u scripts/build_dataset_parallel.py "$@"
