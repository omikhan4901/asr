#!/usr/bin/env bash
# Speed baseline (PLAN §14 S0) and the vocabulary-trim gate (S1) on the home 3060. Sequential, resumable:
# the harness skips finished clips and finished benches are skipped. PROGRESS §121 fixes the protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
EVAL() { "$PY" -X utf8 pipeline/eval_zero_shot.py "$@"; }

# S1 gate P40: v1.0 vs trim on all of DL Sprint dev
EVAL --manifest data/local_clips/splits_fa-dev.csv --set_name splits_fa-dev --model data/release/model --family whisper --name v1 --out_dir results/s1trim
EVAL --manifest data/local_clips/splits_fa-dev.csv --set_name splits_fa-dev --model data/release/model-trim --family whisper --name trim --out_dir results/s1trim

# S0 speed: 5 warm-up + 200 timed eval clips, batch 1, audio preloaded
bench() { local out=results/speed/bench/$1.json; shift; [ -f "$out" ] && { echo "skip $out"; return; }
  "$PY" -X utf8 analysis/speed_bench.py --manifest data/local_clips/splits_fa-eval.csv --limit 200 --warmup 5 --out "$out" "$@"; }
bench hf_fp16_b1 --model data/release/model --family whisper
bench hf_fp16_b8 --model data/release/model --family whisper --batch_size 8
bench ct2_float16 --model data/release/model-ct2 --family ct2 --compute_type float16
bench ct2_int8_float16 --model data/release/model-ct2 --family ct2 --compute_type int8_float16
bench ct2_int8 --model data/release/model-ct2 --family ct2 --compute_type int8
bench trim_fp16_b1 --model data/release/model-trim --family whisper

# S0 WER: every set, HF fp16 (3060) and the two ct2 compute types
for s in splits_fa-eval fleurs-test kathbath-valid cv-test; do
  EVAL --manifest data/local_clips/$s.csv --set_name $s --model data/release/model --family whisper --name hf_fp16 --out_dir results/speed/wer
  EVAL --manifest data/local_clips/$s.csv --set_name $s --model data/release/model-ct2 --family ct2 --compute_type float16 --name ct2_float16 --out_dir results/speed/wer
  EVAL --manifest data/local_clips/$s.csv --set_name $s --model data/release/model-ct2 --family ct2 --compute_type int8_float16 --name ct2_int8_float16 --out_dir results/speed/wer
done
echo "speed baseline done"
