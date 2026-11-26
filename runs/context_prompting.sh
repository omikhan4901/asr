#!/usr/bin/env bash
# S2 previous-text prompting (PROGRESS §122): dev k = 0, 1, 2 -> k chosen by the lowest dev WER (tie -> smaller k),
# then eval at k = 0 and the chosen k. CTranslate2 float16, prompt cap 128 tokens. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
run() { local set=$1 k=$2 name=$3
  "$PY" -X utf8 pipeline/eval_context.py --manifest data/local_clips/$set.csv --order_manifest data/splits_fa/${set#splits_fa-}.csv \
    --set_name $set --model data/release/model-ct2 --compute_type float16 --prompt_tokens 128 --k $k --name $name --out_dir results/context; }
for k in 0 1 2; do run splits_fa-dev $k dev_k$k; done
K=$("$PY" -c "
import json
w = {k: json.load(open(f'results/context/splits_fa-dev/dev_k{k}/metrics.json'))['wer'] for k in (0, 1, 2)}
print(min(w, key=lambda k: (round(w[k], 6), k)))")
echo "chosen k = $K"
run splits_fa-eval 0 eval_k0
[ "$K" = 0 ] || run splits_fa-eval $K eval_k$K
echo "context prompting done"
