#!/usr/bin/env python3
"""
Repair a CTranslate2 run made before the max_length fix (PROGRESS 119): ctranslate2 4.9.1 stopped decoding at
224 tokens, so long transcripts were cut. Only clips whose old hypothesis is near that cap can be affected (a
transcript that ended earlier was never cut), so only those are decoded again with the fixed harness
(`pipeline/eval_zero_shot.py`, family ct2); every other hypothesis is kept as it was. Then the set is re-scored with
the harness's own scoring. Output: <out>/predictions.jsonl (spliced), metrics.json, replaced.jsonl (old vs new).

  PYTHONPATH=src .venv/Scripts/python.exe analysis/rescore_ct2_capped.py \
      --pred results/kaggle/zeroshot/splits_fa-eval/teamvillagers__whisper-bengali-ct2_t4/predictions.jsonl \
      --model E:/asr_data/models/teamvillagers-whisper-bengali-ct2 --manifest data/local_clips/splits_fa-eval.csv \
      --set_name splits_fa-eval --out results/kaggle/zeroshot/splits_fa-eval/teamvillagers__whisper-bengali-ct2_fixed
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bangla_asr.common.safe_io import atomic_write_text, read_jsonl  # noqa: E402
from bangla_asr.common.stats import corpus_rates, edit_counts  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="old predictions.jsonl")
    p.add_argument("--model", required=True, help="the same CTranslate2 model folder")
    p.add_argument("--manifest", required=True, help="local clip manifest of the set")
    p.add_argument("--set_name", required=True)
    p.add_argument("--min_tokens", type=int, default=200, help="re-decode old hypotheses with at least this many tokens")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    old = read_jsonl(Path(args.pred))
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    n_tok = {r["utt_id"]: len(tok.encode(" " + r["hyp"], add_special_tokens=False).ids) for r in old}
    redo = sorted(u for u, n in n_tok.items() if n >= args.min_tokens)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.set_name}: {len(old)} old hypotheses, {len(redo)} with >= {args.min_tokens} tokens to decode again")

    new = {}
    if redo:
        df = pd.read_csv(args.manifest, encoding="utf-8-sig")
        sub = df[df["utt_id"].isin(redo)]
        if len(sub) != len(redo):
            sys.exit(f"{len(redo) - len(sub)} clips missing from {args.manifest}")
        with tempfile.TemporaryDirectory() as tmp:
            man = Path(tmp) / "redo.csv"
            sub.to_csv(man, index=False, encoding="utf-8-sig")
            cmd = [sys.executable, "-X", "utf8", str(ROOT / "pipeline" / "eval_zero_shot.py"), "--manifest", str(man),
                   "--set_name", "redo", "--model", args.model, "--family", "ct2", "--name", "redo", "--out_dir", tmp]
            subprocess.run(cmd, check=True, cwd=ROOT)
            new = {r["utt_id"]: r["hyp"] for r in read_jsonl(Path(tmp) / "redo" / "redo" / "predictions.jsonl")}

    rows, replaced = [], []
    for r in old:
        if r["utt_id"] in new:
            replaced.append({"utt_id": r["utt_id"], "old_tokens": n_tok[r["utt_id"]], "old": r["hyp"], "new": new[r["utt_id"]],
                             "changed": r["hyp"] != new[r["utt_id"]]})
            r = dict(r, hyp=new[r["utt_id"]])
        rows.append(r)
    atomic_write_text(out / "predictions.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    atomic_write_text(out / "replaced.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in replaced))

    scored = [dict(edit_counts(r["hyp"], r["ref"]), group=r["group"]) for r in rows]
    metrics = corpus_rates(scored, group_key="group")
    old_m = corpus_rates([dict(edit_counts(r["hyp"], r["ref"]), group=r["group"]) for r in old], group_key="group")
    metrics.update({"set": args.set_name, "model": args.model, "family": "ct2", "decoding": "greedy",
                    "normalizer": "bangla_asr.common.text.normalize_bangla_text",
                    "repair": {"old_predictions": args.pred, "min_tokens": args.min_tokens, "redecoded": len(replaced),
                               "changed": sum(x["changed"] for x in replaced), "old_wer": old_m["wer"],
                               "note": "only clips near the old 224-token cap re-decoded (local GPU); the rest kept"}})
    atomic_write_text(out / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"WER {100 * old_m['wer']:.2f} -> {100 * metrics['wer']:.2f}  ({len(replaced)} re-decoded, "
          f"{metrics['repair']['changed']} changed)")


if __name__ == "__main__":
    main()
