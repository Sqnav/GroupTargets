#!/usr/bin/env bash
set -euo pipefail
# GPU jobs use every memory/lock-eligible device, regardless of utilization.
export CGT_GPU_MAX_UTIL=none
export CGT_GPU_MIN_FREE_GIB=20
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export MPLCONFIGDIR="/data7/ysq/GroupTargets/results/BS_echo/.cache/echo_processing/matplotlib"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PYTHON="${ECHO_PROCESSING_PYTHON:-/opt/anaconda3/bin/python}"
output=/data7/ysq/GroupTargets/results/BS_echo/radar_spectra
window=rectangular
resource_plan=0
spectra_only=0
visualize_only=0
detection_args=()
args=()
while (($#)); do
  case "$1" in
    --spectra-only) spectra_only=1; shift ;;
    --visualize-only) visualize_only=1; detection_args+=("$1"); shift ;;
    --detection-output|--detection-config)
      if (($# < 2)); then echo "$1 requires a value" >&2; exit 2; fi
      detection_args+=("$1" "$2"); shift 2 ;;
    --detection-output=*|--detection-config=*) detection_args+=("$1"); shift ;;
    --output-dir)
      if (($# < 2)); then
        echo '--output-dir requires a directory' >&2
        exit 2
      fi
      output=$2
      shift 2
      ;;
    --output-dir=*) output=${1#*=}; shift ;;
    --window)
      if (($# < 2)); then
        echo '--window requires rectangular' >&2
        exit 2
      fi
      window=$2
      shift 2
      ;;
    --window=*) window=${1#*=}; shift ;;
    --resource-plan) resource_plan=1; args+=("$1"); shift ;;
    --help|-h)
      echo 'run_processing.sh supports --window rectangular (default: rectangular).'
      echo 'After spectra: native FFT detection/localization and GT evaluation (no training).'
      echo 'FFT detection saves only visualizations; evaluation metrics are printed to the terminal.'
      echo 'Extra options: --spectra-only, --visualize-only, --detection-output DIR, --detection-config JSON.'
      echo 'All selected episodes/frames are visualized by default (plot_episodes=0, plot_frames=0).'
      echo '--visualize-only uses existing spectra; it skips spectrum generation and still evaluates all frames by default.'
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
if [[ "$window" != rectangular ]]; then
  echo 'Only rectangular (unwindowed) processing is supported' >&2
  exit 2
fi
if ((spectra_only && visualize_only)); then
  echo '--spectra-only and --visualize-only cannot be used together' >&2
  exit 2
fi
if ((visualize_only == 0 || resource_plan)); then run_mode rectangular "$output"; fi
if ((resource_plan == 0 && spectra_only == 0)); then
  "$PYTHON" -B ../runtime_resources.py --kind cpu -- "$PYTHON" -B -u scripts/fft_detection.py \
    --workers 32 --output-dir "$output" "${args[@]}" "${detection_args[@]}"
fi
