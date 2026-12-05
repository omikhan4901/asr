#!/usr/bin/env bash
# Faster live captions: chunk size x early commit on the 6 development recordings (PROGRESS 146).
# Home RTX 3060, no cost, resumable: run it again after an interruption.
# Usage (Git Bash): bash runs/stream_faster_dev.sh [name chunk early]...    without arguments: the 6 runs of the plan
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
cool() {  # wait until the GPU is at most 60 C before the next run
  while [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | cut -d. -f1)" -gt 60 ]; do sleep 15; done
}
run() {  # name chunk early
  [ -f "results/stream/$1/metrics.json" ] && { echo "$1 done"; return; }
  cool
  .venv/Scripts/python.exe pipeline/stream_sim.py --mode recording --recordings_dir E:/asr_data/longform/longform-dev \
    --max_seconds 600 --model checkpoints/modal/distill_k4-ct2 --compute_type float16 --prompt none --min_leftover_s 1 \
    --vad --trim_silence --endpoint_s 1.5 --repeat_guard 5 --chunk_s "$2" --early_s "$3" --name "$1" \
    | grep -v "^  chunk"
}
if [ $# -eq 0 ]; then
  set -- dev600_3060_c1 1 0  dev600_3060_c0.5 0.5 0  dev600_3060_c1_e0.5 1 0.5 \
         dev600_3060_c1_e0.3 1 0.3  dev600_3060_c0.5_e0.5 0.5 0.5  dev600_3060_c0.5_e0.3 0.5 0.3
fi
while [ $# -ge 3 ]; do run "$1" "$2" "$3"; shift 3; done
