#!/usr/bin/env python3
"""
Bangladeshi-only retrain (retrain_bd, PROGRESS §109/§113) against the released model v1.0 (final_a100), both
scored on the Modal A100.

Per test set, paired cluster bootstrap (analysis/paired_compare.py, retrain_bd minus v1.0, percentage points):
  nodigit   clips whose reference has no digit (the primary metric: v1.0 writes digits, retrain_bd words)
  all       every clip (plain WER)
Number values right (reference digit values found in the hypothesis) for both models.
For BanSpeech and the RegSpeech12 sets the zero-shot base (tugstugi_a100) is compared too (dialect cost, §112).

Outputs: results/retrain_bd/{wer.csv,number_accuracy.csv} and results/retrain_bd/compare/*.json
  PYTHONPATH=src .venv/Scripts/python.exe analysis/retrain_bd_eval.py
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from number_fix_eval import DIGIT, load_jsonl, number_accuracy, write_jsonl  # noqa: E402

OUT = Path("results/retrain_bd")
NEW = "retrain_bd"
SETS = ["splits_fa-eval", "splits_fa-dev", "fleurs-test", "cv-test", "kathbath-valid", "subakko-test",
        "banspeech-test", "regspeech12-unseen", "regspeech12-seen"]
ZERO_SHOT_SETS = ["banspeech-test", "regspeech12-unseen", "regspeech12-seen"]


def pred(set_name: str, run: str) -> Path:
    out = "zeroshot" if run == "tugstugi_a100" else "finetuned"
    return Path("results/modal") / out / set_name / run / "predictions.jsonl"


def compare(set_name: str, base_run: str, subset: str, tmp: Path) -> dict:
    base = load_jsonl(pred(set_name, base_run))
    new = {r["utt_id"]: r for r in load_jsonl(pred(set_name, NEW))}
    if len(new) != len(base) or set(new) != {r["utt_id"] for r in base}:
        sys.exit(f"{set_name}: {NEW} and {base_run} cover different clips")
    keep = [r["utt_id"] for r in base if subset == "all" or not DIGIT.search(str(r["ref"]))]
    keep_set = set(keep)
    a, b = tmp / f"{set_name}_a.jsonl", tmp / f"{set_name}_b.jsonl"
    write_jsonl(a, [r for r in base if r["utt_id"] in keep_set])
    write_jsonl(b, [new[u] for u in keep])
    name = f"{subset}_{set_name}_vs_{base_run}"
    env = dict(os.environ, PYTHONPATH="src")
    subprocess.run([sys.executable, "analysis/paired_compare.py", "--a", str(a), "--b", str(b), "--name", name,
                    "--out_dir", str(OUT / "compare")], check=True, env=env, stdout=subprocess.DEVNULL)
    res = json.loads((OUT / "compare" / f"{name}.json").read_text(encoding="utf-8"))
    lo, hi = res["diff_ci95"]
    return {"set": set_name, "subset": subset, "baseline": base_run, "clips": int(res["n_utterances"]),
            "wer_base": 100 * res["wer_a"], "wer_retrain_bd": 100 * res["wer_b"],
            "diff": 100 * res["diff_b_minus_a"], "ci_lo": 100 * lo, "ci_hi": 100 * hi,
            "significant": not (lo <= 0 <= hi)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, acc = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for s in SETS:
            for subset in ("nodigit", "all"):
                rows.append(compare(s, "final_a100", subset, Path(tmp)))
            if s in ZERO_SHOT_SETS:
                rows.append(compare(s, "tugstugi_a100", "all", Path(tmp)))
            for run in ("final_a100", NEW):
                right, total = number_accuracy(pred(s, run))
                acc.append({"set": s, "model": run, "right": right, "total": total,
                            "share": right / total if total else float("nan")})
    wer, num = pd.DataFrame(rows), pd.DataFrame(acc)
    wer.to_csv(OUT / "wer.csv", index=False)
    num.to_csv(OUT / "number_accuracy.csv", index=False)
    pd.set_option("display.width", 200)
    print(wer.round(2).to_string(index=False))
    print(num.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
