#!/usr/bin/env python3
"""
Repeated-word errors for two context-prompt systems on the same clips.

A reference word (after normalize_bangla_text) is "repeated" when the same word
occurred in an earlier clip of the same recording and it is not one of the 200
most frequent reference words of the set. Each system's hypothesis is aligned to
the reference with the word-level Levenshtein aligner; substitutions and deletions
on repeated words and on the other words are counted separately.

The report is the two rates per system, the difference of differences
(b - a on repeated words, minus b - a on the other words), and a paired
cluster bootstrap over recordings (1,000 draws, seed 0) of (b - a) on each.

Usage:
  PYTHONPATH=src .venv/Scripts/python.exe -X utf8 analysis/context_errors.py \
      --a results/context/set/k0/predictions.jsonl --b results/context/set/k1/predictions.jsonl \
      --out results/context/set/repeated.json
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bangla_asr.common.metrics import align_tokens
from bangla_asr.common.safe_io import atomic_write_text, read_jsonl
from bangla_asr.common.stats import bootstrap_ratio
from bangla_asr.common.text import normalize_bangla_text

N_BOOT = 1000
SEED = 0
TOP_WORDS = 200


def words_of(text):
    return normalize_bangla_text(text).split()


def frequent_words(rows):
    """The 200 most common reference words. Equal counts keep first-seen order."""
    counts = Counter()
    for row in rows:
        counts.update(words_of(row["ref"]))
    return {word for word, _count in counts.most_common(TOP_WORDS)}


def repeated_flags(rows, common):
    """Per clip, one bool per reference word: seen in an earlier clip, and not a function word."""
    seen = {}
    flags = []
    for row in rows:
        earlier = seen.setdefault(str(row["group"]), set())
        words = words_of(row["ref"])
        flags.append([word in earlier and word not in common for word in words])
        earlier.update(words)
    return flags


def error_counts(ref_words, hyp, flags):
    """Substitution and deletion counts on repeated reference words and on the others."""
    ops = align_tokens(ref_words, words_of(hyp))
    wrong = [False] * len(ref_words)
    for op in ops:
        if op.op in ("substitute", "delete") and op.ref_index is not None:
            wrong[op.ref_index] = True
    rep = oth = n_rep = 0
    for is_rep, is_wrong in zip(flags, wrong):
        if is_rep:
            n_rep += 1
            rep += is_wrong
        else:
            oth += is_wrong
    return rep, n_rep, oth, len(flags) - n_rep


def _rate(errors, words):
    return (errors / words) if words else None


def _boot(groups, num, den):
    if not groups or all(d == 0 for d in den):
        return {"value": None, "ci95": None, "n_groups": len(set(groups)), "n_boot": N_BOOT, "seed": SEED}
    summary = bootstrap_ratio(groups, num, den, n_boot=N_BOOT, seed=SEED)
    value = summary["value"]
    if isinstance(value, float) and math.isnan(value):
        value = None
    return {"value": value, "ci95": summary["ci95"], "n_groups": summary["n_groups"],
            "n_boot": N_BOOT, "seed": SEED}


def _jsonable(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="baseline predictions.jsonl (k = 0)")
    p.add_argument("--b", required=True, help="compared predictions.jsonl")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows_a = read_jsonl(args.a)
    by_b = {r["utt_id"]: r for r in read_jsonl(args.b)}
    missing = [r["utt_id"] for r in rows_a if r["utt_id"] not in by_b]
    if missing:
        raise SystemExit(f"{len(missing)} utterances in --a are missing from --b (first: {missing[0]})")
    if not rows_a:
        raise SystemExit("no utterances in --a")

    common = frequent_words(rows_a)
    flags = repeated_flags(rows_a, common)
    groups, rep_a, rep_b, n_rep, oth_a, oth_b, n_oth = [], [], [], [], [], [], []
    for row, flag in zip(rows_a, flags):
        ref_words = words_of(row["ref"])
        ea, na, oa, no = error_counts(ref_words, row["hyp"], flag)
        eb, nb, ob, _no_b = error_counts(ref_words, by_b[row["utt_id"]]["hyp"], flag)
        if na != nb:
            raise SystemExit(f"repeated-word count differs for {row['utt_id']}")
        groups.append(str(row["group"]))
        rep_a.append(ea)
        rep_b.append(eb)
        n_rep.append(na)
        oth_a.append(oa)
        oth_b.append(ob)
        n_oth.append(no)

    sum_rep_a, sum_rep_b = sum(rep_a), sum(rep_b)
    sum_oth_a, sum_oth_b = sum(oth_a), sum(oth_b)
    sum_n_rep, sum_n_oth = sum(n_rep), sum(n_oth)
    rate_rep_a, rate_rep_b = _rate(sum_rep_a, sum_n_rep), _rate(sum_rep_b, sum_n_rep)
    rate_oth_a, rate_oth_b = _rate(sum_oth_a, sum_n_oth), _rate(sum_oth_b, sum_n_oth)
    if None in (rate_rep_a, rate_rep_b, rate_oth_a, rate_oth_b):
        did = None
    else:
        did = (rate_rep_b - rate_rep_a) - (rate_oth_b - rate_oth_a)

    num_rep = [b - a for a, b in zip(rep_a, rep_b)]
    num_oth = [b - a for a, b in zip(oth_a, oth_b)]
    report = {
        "a": str(args.a),
        "b": str(args.b),
        "n_utterances": len(rows_a),
        "n_recordings": len(set(groups)),
        "excluded_frequent_words": len(common),
        "repeated": {
            "a": {"errors": sum_rep_a, "words": sum_n_rep, "rate": rate_rep_a},
            "b": {"errors": sum_rep_b, "words": sum_n_rep, "rate": rate_rep_b},
        },
        "other": {
            "a": {"errors": sum_oth_a, "words": sum_n_oth, "rate": rate_oth_a},
            "b": {"errors": sum_oth_b, "words": sum_n_oth, "rate": rate_oth_b},
        },
        "difference_of_differences": did,
        "bootstrap": {
            "repeated_b_minus_a": _boot(groups, num_rep, n_rep),
            "other_b_minus_a": _boot(groups, num_oth, n_oth),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(_jsonable(report), ensure_ascii=False, indent=2))
    print(json.dumps(_jsonable(report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
