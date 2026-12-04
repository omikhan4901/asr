"""
What the streaming penalty is made of: substitutions, deletions and insertions of every stream run
against its own model's offline decode of the same 10-minute windows (paired bootstrap over recordings).

Also: the share from repetition loops. A loop is the same normalized word LOOP_MIN or more times in a row
in the hypothesis. "collapsed" re-scores with every loop cut to one word, in the offline decode too.
It is a diagnostic only, chosen after seeing the results; the reported WER never uses it.
The near-cut analysis in stream_sim.py counts wrong and dropped reference words, so it cannot see insertions.

Usage: PYTHONPATH=src .venv/Scripts/python.exe analysis/stream_error_types.py
"""

import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, "src")
sys.path.insert(0, "analysis")
from paired_compare import load_system  # noqa: E402

from bangla_asr.common.provenance import RunRecord  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text  # noqa: E402
from bangla_asr.common.stats import bootstrap_ratio  # noqa: E402
from bangla_asr.common.text import normalize_bangla_text  # noqa: E402

LOOP_MIN = 5
# "lo": without the second decode of a short leftover (PROGRESS 143)
RUNS = {"k4": ("c0.5", "c1", "c1_guard", "c2", "c2_guard", "c3",
               "c0.5_lo", "c1_lo", "c1_lo_trimguard", "c2_lo", "c2_lo_guard", "c3_lo"),
        "v1": ("c1", "c2", "c1_lo", "c2_lo")}
OUT = Path("results/compare/stream_error_types.json")
KINDS = ("replace", "delete", "insert")


def collapse_loops(words):
    out = []
    for word, run in groupby(words):
        n = len(list(run))
        out.extend([word] * (1 if n >= LOOP_MIN else n))
    return out


def count(path):
    """Per-recording arrays (recordings sorted by id): S, D, I, total, total with loops collapsed."""
    system = load_system(str(path))[1]
    rows, groups, refs = [], [], []
    for uid in sorted(system):
        group, ref, hyp = system[uid]
        r, h = normalize_bangla_text(ref).split(), normalize_bangla_text(hyp).split()
        ops = [op.tag for op in Levenshtein.editops(r, h)]
        rows.append([ops.count(k) for k in KINDS] + [len(ops), Levenshtein.distance(r, collapse_loops(h))])
        groups.append(group)
        refs.append((uid, tuple(r)))
    return np.array(rows), groups, refs


def main():
    base = Path("results/stream")
    paths = {(m, c): base / f"rec600_{m}_{c if c == 'offline' or '_' in c else c + '_none'}" / "streams.jsonl"
             for m, cs in RUNS.items() for c in ("offline", *cs)}
    with RunRecord(OUT.with_suffix(".run_info.json"), inputs=list(paths.values())) as rec:
        counts = {}
        groups = refs = None
        for key, path in paths.items():
            counts[key], g, r = count(path)
            if refs is not None and (r != refs or g != groups):
                raise SystemExit(f"{path}: recordings or references differ from the first run")
            groups, refs = g, r
        words = np.array([len(r) for _, r in refs])

        def ratio(values):
            b = bootstrap_ratio(groups, values, words, n_boot=2000, seed=0)
            return {"value": b["value"], "ci95": list(b["ci95"])}

        names = ("sub", "del", "ins", "wer", "wer_collapsed")
        res = {"loop_min": LOOP_MIN, "n_recordings": len(refs), "ref_words": int(words.sum()), "runs": {}, "gap": {}}
        for (m, c), x in counts.items():
            row = {n: float(x[:, i].sum() / words.sum()) for i, n in enumerate(names)}
            if c != "offline":
                d = x - counts[m, "offline"]
                row["cost"] = {"sub_del": ratio(d[:, 0] + d[:, 1]), "ins": ratio(d[:, 2]),
                               "wer": ratio(d[:, 3]), "wer_collapsed": ratio(d[:, 4])}
            res["runs"][f"{m}_{c}"] = row
        for c in RUNS["v1"]:  # cost for v1.0 minus cost for the student
            d = (counts["v1", c] - counts["v1", "offline"]) - (counts["k4", c] - counts["k4", "offline"])
            res["gap"][c] = {"wer": ratio(d[:, 3]), "wer_collapsed": ratio(d[:, 4])}
        atomic_write_text(OUT, json.dumps(res, indent=2))
        rec.outputs = [OUT]

    def show(d):
        return f"{100 * d['value']:+.2f} [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}]"

    for name, row in res["runs"].items():
        print(f"{name:11s} " + "  ".join(f"{n} {100 * row[n]:.2f}" for n in names))
        for k, d in row.get("cost", {}).items():
            print(f"{'':13s}cost {k:14s} {show(d)}")
    for c, g in res["gap"].items():
        print(f"v1.0 cost minus student cost, {c}: wer {show(g['wer'])}  collapsed {show(g['wer_collapsed'])}")


if __name__ == "__main__":
    main()
