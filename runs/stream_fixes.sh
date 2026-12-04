#!/usr/bin/env bash
# Live captions with the silence filter and the repeat guard (PROGRESS §140), on the home RTX 3060.
# Resumable: finished recordings are kept, run it again after an interruption.
#   bash runs/stream_fixes.sh dev                      all four settings at 1 s and 2 s chunks
#   bash runs/stream_fixes.sh eval <setting> <chunk>   one eval row; setting = none | vad | guard | vadguard
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=.venv/bin/python
DATA=${LONGFORM_DIR:-E:/asr_data/longform}

run() {  # run <set> <prefix> <setting> <chunk seconds>
  local flags=()
  case "$3" in
    none) ;;
    vad) flags=(--vad) ;;
    guard) flags=(--repeat_guard 5) ;;
    vadguard) flags=(--vad --repeat_guard 5) ;;
    *) echo "unknown setting $3" >&2; exit 1 ;;
  esac
  echo "== $2 c=$4 $3 $(date +%H:%M)"
  "$PY" pipeline/stream_sim.py --mode recording --recordings_dir "$DATA/$1" --max_seconds 600 \
    --model checkpoints/modal/distill_k4-ct2 --compute_type float16 --prompt none --chunk_s "$4" \
    ${flags[@]+"${flags[@]}"} --name "$2_k4_c$4_$3_3060" | grep --line-buffered -v '^  chunk'
}

case "${1:-}" in
  dev) for c in 1 2; do for s in none vad guard vadguard; do run longform-dev dev600 "$s" "$c"; done; done ;;
  eval) run longform-eval rec600 "$2" "$3" ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
