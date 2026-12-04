#!/usr/bin/env bash
# Live captions on the 22 eval recordings without the second decode of short leftovers (PROGRESS 143), run once.
# Student: that fix alone at 0.5, 1, 2 and 3 s, plus the development winner at 1 s and 2 s. v1.0: the fix alone at 1 and 2 s.
# One A100 job on Modal (8 runs, cap $14). Safe to close the window afterwards; running it again continues.
# Usage (Git Bash): bash runs/stream_leftover_eval.sh        (DRY=1 only prints the commands)
set -euo pipefail
cd "$(dirname "$0")/.."
export MODAL_PROFILE=mehboobehsankhan PYTHONIOENCODING=utf-8 PYTHONPATH=src
export MSYS_NO_PATHCONV=1   # keep /vol/... as it is
PY=.venv/Scripts/python.exe

BASE="pipeline/stream_sim.py --mode recording --recordings_dir {longform} --max_seconds 600 --compute_type float16 --prompt none --min_leftover_s 1 --out_dir results/stream"
K4="$BASE --model /vol/models/distill_k4-ct2"
V1="$BASE --model {v1ct2}"
args=(
  --cmd "$K4 --chunk_s 1 --name rec600_k4_c1_lo"
  --cmd "$K4 --chunk_s 2 --name rec600_k4_c2_lo"
  --cmd "$K4 --chunk_s 1 --vad --trim_silence --endpoint_s 1.5 --repeat_guard 5 --name rec600_k4_c1_lo_trimguard"
  --cmd "$K4 --chunk_s 2 --repeat_guard 5 --name rec600_k4_c2_lo_guard"
  --cmd "$K4 --chunk_s 3 --name rec600_k4_c3_lo"
  --cmd "$K4 --chunk_s 0.5 --name rec600_k4_c0.5_lo"
  --cmd "$V1 --chunk_s 2 --name rec600_v1_c2_lo"
  --cmd "$V1 --chunk_s 1 --name rec600_v1_c1_lo"
)

if [ -n "${DRY:-}" ]; then printf '%s\n' "${args[@]}"; exit 0; fi
"$PY" pipeline/modal_launch.py run --run s5_leftover_eval --sets longform-eval --out stream --budget 14 "${args[@]}"
