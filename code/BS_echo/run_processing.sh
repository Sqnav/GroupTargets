#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLCONFIGDIR="/data7/ysq/GroupTargets/results/BS_echo/.cache/echo_processing/matplotlib"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${ECHO_PROCESSING_PYTHON:-/opt/anaconda3/bin/python}"
output=/data7/ysq/GroupTargets/results/BS_echo/radar_spectra
custom_output=0
window=both
resource_plan=0
args=()
while (($#)); do
  case "$1" in
    --output-dir)
      if (($# < 2)); then
        echo '--output-dir requires a directory' >&2
        exit 2
      fi
      output=$2
      custom_output=1
      shift 2
      ;;
    --output-dir=*) output=${1#*=}; custom_output=1; shift ;;
    --window)
      if (($# < 2)); then
        echo '--window requires rectangular, hann or both' >&2
        exit 2
      fi
      window=$2
      shift 2
      ;;
    --window=*) window=${1#*=}; shift ;;
    --resource-plan) resource_plan=1; args+=("$1"); shift ;;
    --help|-h)
      echo 'run_processing.sh supports --window rectangular|hann|both (default: both).'
      exec "$PYTHON" -B scripts/process_echoes.py --help
      ;;
    *) args+=("$1"); shift ;;
  esac
done
if [[ -z "$output" ]]; then
  echo '--output-dir requires a nonempty directory' >&2
  exit 2
fi
while [[ "$output" == */ && "$output" != / ]]; do output=${output%/}; done
run_mode() {
  local mode=$1
  local destination=$2
  local lock_path="$destination/.processing.lock"
  local lock_status
  if ((resource_plan == 0)) && [[ -f "$lock_path" ]]; then
    if flock --shared --nonblock --conflict-exit-code 75 9 9<"$lock_path"; then
      :
    else
      lock_status=$?
      if ((lock_status == 75)); then
        printf '输出目录仍被已有回波处理进程占用：%s\n' "$destination" >&2
        printf '请等持锁的进程退出后重试。已完成的帧会在校验后复用。\n' >&2
      fi
      return "$lock_status"
    fi
  fi
  echo "Processing $mode RD, AE and joint power"
  "$PYTHON" -B ../runtime_resources.py --kind cpu -- "$PYTHON" -B -u scripts/launch_processing.py \
    --workers 32 --window "$mode" --output-dir "$destination" "${args[@]}"
}
case "$window" in
  both)
    run_mode rectangular "$output"
    run_mode hann "${output}_hann"
    ;;
  rectangular) run_mode rectangular "$output" ;;
  hann)
    if ((custom_output == 0)); then output=${output}_hann; fi
    run_mode hann "$output"
    ;;
  *) echo '--window must be rectangular, hann or both' >&2; exit 2 ;;
esac
