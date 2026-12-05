#!/usr/bin/env bash
# Vosk's Bangla live model on our live caption windows (PROGRESS 145). CPU only, no cost, resumable.
# Usage (Git Bash): bash runs/stream_vosk.sh dev          the 4 settings on the 6 development recordings
#                   bash runs/stream_vosk.sh eval <decoding> [--endpoint]   the chosen setting, once
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
MODEL="${MODEL:-E:/asr_data/models/vosk-small-streaming-bn}"
DATA="${DATA:-E:/asr_data/longform}"
run() { .venv/Scripts/python.exe pipeline/stream_native.py --recordings_dir "$DATA/longform-$1" --max_seconds 600 --model_dir "$MODEL" --name "$2" "${@:3}"; }

case "${1:-}" in
  dev)
    for d in greedy beam; do
      run dev "dev600_vosk_$d" --decoding "$d"
      run dev "dev600_vosk_${d}_pause" --decoding "$d" --endpoint
    done ;;
  eval) run eval "${NAME:-rec600_vosk}" --decoding "${@:2}" ;;
  *) echo "usage: bash runs/stream_vosk.sh dev | eval <greedy|beam> [--endpoint]"; exit 1 ;;
esac
