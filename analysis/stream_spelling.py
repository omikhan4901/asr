"""
Spelling-aware WER of live captions (the rules of analysis/spelling_aware_wer.py), for other live models against ours.
Edits that are only a spelling convention or a space, and optionally digits against number words, are not counted.
95% paired bootstrap over recordings; a second look next to the unchanged WER.

Usage: PYTHONPATH=src .venv/Scripts/python.exe analysis/stream_spelling.py
Output: results/compare/stream_spelling.json
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "analysis")
from paired_compare import load_system  # noqa: E402

from bangla_asr.common.provenance import RunRecord  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text  # noqa: E402
from bangla_asr.common.stats import bootstrap_ratio  # noqa: E402
from bangla_asr.common.text import normalize_bangla_text  # noqa: E402
from bangla_asr.common.variants import classify_alignment  # noqa: E402

OURS = "rec600_k4_c1_lo_trimguard"
OTHERS = ("rec600_vosk",)
DROP = {"wer": set(), "no_spelling": {"convention", "segmentation"},
        "no_spelling_no_numbers": {"convention", "segmentation", "number"}}
OUT = Path("results/compare/stream_spelling.json")


def count(run):
    """Errors per recording for each entry of DROP, and the reference words; recordings sorted by id."""
    system = load_system(f"results/stream/{run}/streams.jsonl")[1]
    errors, words = [], []
    for uid in sorted(system):
        _group, ref, hyp = system[uid]
        r = normalize_bangla_text(ref).split()
        types = [e["type"] for e in classify_alignment(r, normalize_bangla_text(hyp).split())]
        errors.append([sum(t not in drop for t in types) for drop in DROP.values()])
        words.append(len(r))
    return sorted(system), np.array(errors), np.array(words)


def main():
    paths = [Path(f"results/stream/{r}/streams.jsonl") for r in (OURS, *OTHERS)]
    with RunRecord(OUT.with_suffix(".run_info.json"), inputs=paths) as rec:
        ids, ours, words = count(OURS)
        res = {OURS: {k: float(ours[:, i].sum() / words.sum()) for i, k in enumerate(DROP)}}
        for run in OTHERS:
            other_ids, errors, other_words = count(run)
            if other_ids != ids or (other_words != words).any():
                raise SystemExit(f"{run}: recordings or references differ")
            res[run] = {}
            for i, k in enumerate(DROP):
                b = bootstrap_ratio(ids, ours[:, i] - errors[:, i], words, n_boot=2000, seed=0)
                res[run][k] = float(errors[:, i].sum() / words.sum())
                res[run]["ours_minus_this_" + k] = {"value": b["value"], "ci95": list(b["ci95"])}
        atomic_write_text(OUT, json.dumps(res, indent=2))
        rec.outputs = [OUT]
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
