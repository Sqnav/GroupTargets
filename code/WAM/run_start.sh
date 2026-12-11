#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU
export CGT_GPU_MAX_UTIL=none
export CGT_GPU_MIN_FREE_GIB=20
WAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WAM_PROJECT="$(cd -- "$WAM_ROOT/../.." && pwd)"
cd -- "$WAM_PROJECT/code"
WAM_EXECUTABLE="${WAM_PYTHON:-$WAM_PROJECT/.venv/bin/python}"
for argument in "$@"; do
    if [[ "$argument" == cuda || "$argument" == cuda:* || "$argument" == --device=cuda* ]]; then
        exec "$WAM_EXECUTABLE" -B -u runtime_resources.py --kind training -- \
            "$WAM_EXECUTABLE" -B -u -m WAM.scripts.workflow "$@"
    fi
done
exec "$WAM_EXECUTABLE" -B -u -m WAM.scripts.workflow "$@"
