#!/usr/bin/env bash
set -euo pipefail
# GPU jobs use every memory/lock-eligible device, regardless of utilization.
export CGT_GPU_MAX_UTIL=none
export CGT_GPU_MIN_FREE_GIB=20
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
  exec "$PYTHON" -B progress_display.py --watch "$@"
fi
# Runtime render cap; explicit user arguments later in argv may override it.
# Keep the frozen planner/capture sources and historical receipts unchanged.
set -- --render-max-fps 30 "$@"
# Default: build an isolated replacement, then publish only after all checks.
# Explicit independent/stage/read-only modes keep their existing semantics.
isolated=0
overwrite=0
readonly_mode=0
for argument in "$@"; do
  case "$argument" in
    --output-root|--output-root=*|--planning-root|--planning-root=*|--production-root|--production-root=*|--rebuild-all|--rebuild-failed|--rebuild-failed=*|--correct-reference-centers) isolated=1 ;;
    --overwrite) overwrite=1 ;;
    --validate|--help|-h|--data-root|--data-root=*) readonly_mode=1 ;;
  esac
done
if (( isolated == 0 && readonly_mode == 0 )); then
  # Fixed counts require a fresh complete batch; old variable-count episodes
  # retain their original provenance and are never reused in this replacement.
  set -- --output-root /data7/ysq/GroupTargets/results/joint_processing/dataset_construction/replacement_fixed_speed5_30_60 "$@"
  if (( overwrite == 0 )); then set -- --overwrite "$@"; overwrite=1; fi
fi
# Check the scene dependency before acquiring GPUs or creating a new batch.
# Read-only commands and publication-only recovery do not need a simulator.
check_scene=1
show_status=0
output_root=''
previous=''
for argument in "$@"; do
  if [[ $previous == --output-root ]]; then output_root=$argument; fi
  case "$argument" in
    --output-root=*) output_root=${argument#*=} ;;
    --status) check_scene=0; show_status=1 ;;
    --validate|--help|-h|--resource-plan|--data-root|--data-root=*) check_scene=0 ;;
  esac
  previous=$argument
done
# Status is a read-only receipt query, not reinitialization of a planning
# workspace (whose rendered/geometry-only mode must never be inferred here).
if (( show_status == 1 )) && [[ -n $output_root ]]; then
  exec "$PYTHON" -B - "$output_root" "$overwrite" <<'PY'
import json
import os
import sys
from pathlib import Path
root = Path(sys.argv[1]).absolute()
def read(path):
    return json.loads(path.read_text())
if (root / 'publication.json').is_file():
    state = read(root / 'publication.json')
elif (root / 'planning_workspace.json').is_file():
    marker = read(root / 'planning_workspace.json')
    stage = 'production' if (root / 'production_workspace.json').exists() else 'build'
    path = root / 'reports' / f"{stage}_{marker['start']:06d}_{marker['count']}" / 'status.json'
    state = read(path) if path.is_file() else dict(status='not_started')
    state.pop('episodes', None)
else:
    state = dict(status='not_started')
state['output_root'] = str(root)
state['overwrite'] = sys.argv[2] == '1'
if state['overwrite']:
    state['data_root'] = '/data7/ysq/GroupTargets/data'
    state['publication_policy'] = 'replace_original_after_full_validation'
if state.get('pid'):
    try:
        os.kill(state['pid'], 0)
        state['process_alive'] = True
    except ProcessLookupError:
        state['process_alive'] = False
print(json.dumps(state, indent=2, ensure_ascii=False))
PY
fi
if (( overwrite == 1 )) && [[ -n $output_root ]]; then
  echo '[dataset] 覆盖模式：全部验收通过后，自动替换 /data7/ysq/GroupTargets/data（RGB＋混合 IQ）；提交完成后清理被替换的旧数据。'
fi
if [[ -n $output_root && -f "$output_root/publication.json" ]]; then check_scene=0; fi
if (( check_scene == 1 && overwrite == 1 )) && [[ -n $output_root ]]; then
  if "$PYTHON" -B - "$output_root" <<'PY'
import sys
sys.path.insert(0, '..')
from runtime_resources import dataset_publication_only
raise SystemExit(0 if dataset_publication_only(['--overwrite', '--output-root', sys.argv[1]]) else 1)
PY
  then
    check_scene=0
    echo '[dataset] RGB＋IQ 已完成，直接进入发布检查，无需场景或 GPU。'
  fi
fi
if (( check_scene == 1 )); then
  "$PYTHON" -B - <<'PY'
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from uav_appearance import load_appearance
try:
    profile = load_appearance()
    scene = Path(profile['scene_script'])
    if profile.get('mode') == 'original_black':
        subprocess.run(['bash', str(scene), '--check-only'], check=True)
except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
    raise SystemExit('[scene] 启动依赖检查失败，尚未申请 GPU 或开始规划：' + str(error))
PY
fi
exec "$PYTHON" -B progress_display.py -- "$PYTHON" -B ../runtime_resources.py --kind dataset -- "$PYTHON" -u scripts/build_dataset_parallel.py "$@"
