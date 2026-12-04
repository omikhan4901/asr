#!/usr/bin/env bash
# Live captions on the 6 development recordings without the second decode of short leftovers (PROGRESS 143).
# Deploys the committed code to Modal and starts one A100 job (8 runs, cap $4). Safe to close the window afterwards.
# Usage (Git Bash): bash runs/stream_leftover_dev.sh        (DRY=1 only prints the commands)
set -euo pipefail
cd "$(dirname "$0")/.."
export MODAL_PROFILE=mehboobehsankhan PYTHONIOENCODING=utf-8 PYTHONPATH=src
export MSYS_NO_PATHCONV=1   # keep /vol/... as it is
PY=.venv/Scripts/python.exe

BASE="pipeline/stream_sim.py --mode recording --recordings_dir /vol/longform-dev --max_seconds 600 --model /vol/models/distill_k4-ct2 --compute_type float16 --prompt none --min_leftover_s 1 --out_dir results/stream"
TRIM="--vad --trim_silence --endpoint_s 1.5"
args=()
for c in 1 2; do
  args+=(--cmd "$BASE --chunk_s $c --name dev600_k4_c${c}_lo")
  args+=(--cmd "$BASE --chunk_s $c --repeat_guard 5 --name dev600_k4_c${c}_lo_guard")
  args+=(--cmd "$BASE --chunk_s $c $TRIM --name dev600_k4_c${c}_lo_trim")
  args+=(--cmd "$BASE --chunk_s $c $TRIM --repeat_guard 5 --name dev600_k4_c${c}_lo_trimguard")
done

if [ -n "${DRY:-}" ]; then printf '%s\n' "${args[@]}"; exit 0; fi
"$PY" pipeline/modal_launch.py deploy
"$PY" pipeline/modal_launch.py run --run s5_leftover_dev --sets longform-eval --out stream --budget 4 "${args[@]}"
