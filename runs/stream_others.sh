#!/usr/bin/env bash
# All live systems on the same test: first 600 s of each recording (PROGRESS 147).
# Home RTX 3060, no cost, resumable. One job at a time; each run starts when the GPU is at most 60 C.
# Usage (Git Bash):
#   bash runs/stream_others.sh sravaani dev|eval <lookahead_ms>     SraVaani-0.5-live
#   bash runs/stream_others.sh spring dev|eval                      SPRING Lab Bengali
#   bash runs/stream_others.sh ours <name> <ct2 model> <chunk_s> <early_s>    a Whisper-type model with our live method, eval
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
MODELS="${MODELS:-E:/asr_data/models}"
DATA="${DATA:-E:/asr_data/longform}"
cool() {
  while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | cut -d. -f1)" -gt 60 ]; do sleep 15; done
}
todo() { [ ! -f "results/stream/$1/metrics.json" ] || { echo "$1 done"; return 1; }; }
prefix() { [ "$1" = dev ] && echo dev600 || echo rec600; }
native() {  # set name args
  todo "$2" || return 0
  cool
  .venv/Scripts/python.exe pipeline/stream_native.py --recordings_dir "$DATA/longform-$1" --max_seconds 600 --name "$2" "${@:3}"
}
case "${1:-}" in
  sravaani) native "$2" "$(prefix "$2")_sravaani_la$3" --engine sravaani --model_dir "$MODELS/sravaani-live" --lookahead_ms "$3" ;;
  spring) native "$2" "$(prefix "$2")_spring" --engine spring --model_dir "$MODELS/spring-k2/bengali" ;;
  ours)
    todo "$2" || exit 0
    cool
    .venv/Scripts/python.exe pipeline/stream_sim.py --mode recording --recordings_dir "$DATA/longform-eval" --max_seconds 600 \
      --model "$3" --compute_type float16 --prompt none --min_leftover_s 1 --vad --trim_silence --endpoint_s 1.5 \
      --repeat_guard 5 --chunk_s "$4" --early_s "$5" --name "$2" | grep -v "^  chunk" ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
