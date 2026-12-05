#!/usr/bin/env bash
# v1.0 live on the 22 eval recordings with 1 s chunks and the fixes chosen for the student (PROGRESS 145), run once.
# One A100 job on Modal (about $3.50, cap $4.50). Safe to close the window afterwards; running it again continues.
# Usage (Git Bash): bash runs/stream_v1_fixes_eval.sh        (DRY=1 only prints the commands)
set -euo pipefail
cd "$(dirname "$0")/.."
export MODAL_PROFILE="${MODAL_PROFILE:-mehboobehsankhan}" PYTHONIOENCODING=utf-8 PYTHONPATH=src
export MSYS_NO_PATHCONV=1   # keep /vol/... as it is

BASE="pipeline/stream_sim.py --mode recording --recordings_dir {longform} --max_seconds 600 --compute_type float16 --prompt none --min_leftover_s 1 --out_dir results/stream --model {v1ct2}"
args=(
  --cmd "$BASE --chunk_s 1 --vad --trim_silence --endpoint_s 1.5 --repeat_guard 5 --name rec600_v1_c1_lo_trimguard"
)

if [ -n "${DRY:-}" ]; then printf '%s\n' "${args[@]}"; exit 0; fi
.venv/Scripts/python.exe pipeline/modal_launch.py deploy
.venv/Scripts/python.exe pipeline/modal_launch.py run --run s5_v1_fixes_eval --sets longform-eval --out stream --budget 4.5 "${args[@]}"
