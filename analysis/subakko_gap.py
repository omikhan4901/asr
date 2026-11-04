#!/usr/bin/env python3
"""
Why SUBAK.KO is at 20.25%: break the final model's and zero-shot's errors down by
digits, spelling, error type, subset and vocabulary, next to the other read-speech
sets. Pre-registered in docs/PROGRESS.md §104. Saved predictions only (no GPU).

Inputs:
  results/modal/finetuned/subakko-test/final_a100/predictions.jsonl
  results/modal/zeroshot/subakko-test/tugstugi_a100/predictions.jsonl
  data/external/subakko/test.csv  (subset from source_id)
  results/kaggle/finetuned/{fleurs-test,cv-test,kathbath-valid}/soup_m1_full+m5_300+m5_300+m5_300_t4/predictions.jsonl
  data/backup/modal_friend/manifests/matrix/m5-300.csv  (training vocabulary, column text)

Outputs (rates in percent): results/subakko/{overall.csv, by_subset.csv, error_types.csv, vocabulary.csv, run_info.json}

  PYTHONPATH=src .venv/bin/python analysis/subakko_gap.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, "analysis")
from bangla_asr.common.provenance import RunRecord  # noqa: E402
from bangla_asr.common.text import normalize_bangla_text  # noqa: E402
from bangla_asr.common.variants import align_words, classify_alignment  # noqa: E402
from spelling_aware_wer import per_clip  # noqa: E402

OUT = Path("results/subakko")
MANIFEST = Path("data/external/subakko/test.csv")
TRAIN = Path("data/backup/modal_friend/manifests/matrix/m5-300.csv")
FINAL_DIR = Path("results/modal/finetuned/subakko-test/final_a100")
ZERO_DIR = Path("results/modal/zeroshot/subakko-test/tugstugi_a100")
SOUP = "soup_m1_full+m5_300+m5_300+m5_300_t4"
SYSTEMS = (("final", FINAL_DIR), ("zero-shot", ZERO_DIR))
COMPARE = (
    ("SUBAK.KO", FINAL_DIR),
    ("FLEURS", Path(f"results/kaggle/finetuned/fleurs-test/{SOUP}")),
    ("CV", Path(f"results/kaggle/finetuned/cv-test/{SOUP}")),
    ("Kathbath", Path(f"results/kaggle/finetuned/kathbath-valid/{SOUP}")),
)
SLICES = ("all", "no_digit", "digit")
SUBSETS = ("L2", "studio_read", "broadcast_other")
# Order named in the pre-registration; classify_alignment emits only these.
TYPES = ("convention", "segmentation", "number", "near_miss", "vowel_shift",
         "substitution", "deletion", "insertion", "script")
# spelling_aware_wer.boot_index / ratio_ci hardcode 1,000 draws, so the same
# cluster resample (groups with replacement, ratio of sums) is done here at 2,000.
N_BOOT, SEED = 2000, 0
DIGIT = re.compile(r"[0-9০-৯]")
STUDIO = re.compile(r"(^|/)TN[FM]\d")


def subset_name(source_id):
    source_id = str(source_id)
    if "/L2_speakers/" in source_id:
        return "L2"
    if STUDIO.search(source_id):
        return "studio_read"
    return "broadcast_other"


def ratio_ci(d, col):
    groups = d["group"].tolist()
    uniq = {g: k for k, g in enumerate(dict.fromkeys(groups))}
    gi = np.array([uniq[g] for g in groups])
    n_groups = len(uniq)
    samp = np.random.default_rng(SEED).integers(0, n_groups, size=(N_BOOT, n_groups))
    num = np.bincount(gi, d[col].to_numpy(float), n_groups)
    den = np.bincount(gi, d["words"].to_numpy(float), n_groups)
    reps = num[samp].sum(1) / den[samp].sum(1)
    point = float(d[col].sum() / d["words"].sum())
    lo, hi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
    return point, lo, hi


def rates(d):
    row = {"clips": int(len(d)), "words": int(d["words"].sum())}
    for col, name in (("edits", "wer"), ("sa_edits", "sa_wer"), ("sa_num_edits", "sa_wer_num")):
        point, lo, hi = ratio_ci(d, col)
        row[name], row[f"{name}_lo"], row[f"{name}_hi"] = 100 * point, 100 * lo, 100 * hi
    return row


def digit_flags(jsonl):
    flags = {}
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            flags[row["utt_id"]] = bool(DIGIT.search(row["ref"] or ""))
    return flags


def load_clip_table(directory, subsets, digits):
    d = per_clip(str(directory))
    d["has_digit"] = d["utt_id"].map(digits)
    d["subset"] = d["utt_id"].map(subsets)
    if d["has_digit"].isna().any() or d["subset"].isna().any():
        raise SystemExit(f"{directory}: a prediction utt_id is missing from the manifest or the digit flags")
    return d


def training_vocab(path):
    words = set()
    text = pd.read_csv(path, encoding="utf-8-sig", usecols=["text"])["text"].dropna()
    for row in text:
        words.update(normalize_bangla_text(row).split())
    return words


def pct(num, den):
    return 100 * num / den if den else float("nan")


def breakdown(jsonl, vocab):
    """Edit-type counts, and seen/unseen reference-word errors from align_words."""
    counts = Counter()
    ref_n = unseen_n = seen_err = unseen_err = 0
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ref = normalize_bangla_text(row["ref"]).split()
            hyp = normalize_bangla_text(row["hyp"]).split()
            for edit in classify_alignment(ref, hyp):
                counts[edit["type"]] += 1
            wrong = {op.ref_index for op in align_words(ref, hyp) if op.op in ("substitute", "delete")}
            for i, word in enumerate(ref):
                ref_n += 1
                missed = i in wrong
                if word in vocab:
                    seen_err += missed
                else:
                    unseen_n += 1
                    unseen_err += missed
    return counts, ref_n, unseen_n, seen_err, unseen_err


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig", usecols=["utt_id", "source_id"])
    subsets = dict(zip(manifest["utt_id"], manifest["source_id"].map(subset_name)))
    n_sub = Counter(subsets.values())
    print("subset counts: " + ", ".join(f"{name} {n_sub[name]}" for name in SUBSETS), flush=True)

    inputs = [MANIFEST, TRAIN, *(directory / "predictions.jsonl" for _, directory in SYSTEMS)]
    inputs += [directory / "predictions.jsonl" for name, directory in COMPARE if name != "SUBAK.KO"]
    with RunRecord(OUT / "run_info.json", inputs=inputs) as rec:
        tables = {}
        for label, directory in SYSTEMS:
            tables[label] = load_clip_table(directory, subsets, digit_flags(directory / "predictions.jsonl"))
            print(f"{label}: {len(tables[label])} clips", flush=True)

        overall, by_subset = [], []
        for label, d in tables.items():
            parts = {"all": d, "no_digit": d[~d["has_digit"]], "digit": d[d["has_digit"]]}
            for slice_name in SLICES:
                overall.append({"system": label, "slice": slice_name, **rates(parts[slice_name])})
            for subset in SUBSETS:
                by_subset.append({"system": label, "subset": subset, **rates(d[d["subset"] == subset])})

        vocab = training_vocab(TRAIN)
        error_rows, vocab_rows = [], []
        for set_name, directory in COMPARE:
            counts, ref_n, unseen_n, seen_err, unseen_err = breakdown(directory / "predictions.jsonl", vocab)
            unknown = set(counts) - set(TYPES)
            if unknown:
                raise SystemExit(f"{set_name}: unexpected error types {sorted(unknown)}")
            total_edits = sum(counts.values())
            seen_n = ref_n - unseen_n
            for typ in TYPES:
                n = counts[typ]
                error_rows.append({"set": set_name, "type": typ, "edits": n,
                                   "share": pct(n, total_edits), "wer_points": pct(n, ref_n)})
            vocab_rows.append({"set": set_name, "ref_words": ref_n, "unseen_words": unseen_n,
                               "unseen_share": pct(unseen_n, ref_n), "seen_words": seen_n,
                               "seen_errors": seen_err, "seen_error_rate": pct(seen_err, seen_n),
                               "unseen_errors": unseen_err, "unseen_error_rate": pct(unseen_err, unseen_n)})
            print(f"{set_name}: error types and vocabulary done", flush=True)

        frames = {"overall.csv": pd.DataFrame(overall), "by_subset.csv": pd.DataFrame(by_subset),
                  "error_types.csv": pd.DataFrame(error_rows), "vocabulary.csv": pd.DataFrame(vocab_rows)}
        for name, frame in frames.items():
            frame.to_csv(OUT / name, index=False)
        rec.outputs = [OUT / name for name in frames]

        for frame in frames.values():
            print(frame.round(2).to_string(index=False), flush=True)

        final = frames["overall.csv"].set_index(["system", "slice"])
        nod = float(final.loc[("final", "no_digit"), "wer"])
        discounted = float(final.loc[("final", "all"), "sa_wer_num"])
        sub_wer = frames["by_subset.csv"]
        sub_wer = sub_wer[sub_wer["system"] == "final"].set_index("subset")["wer"]
        l2, studio, broad = (float(sub_wer[name]) for name in SUBSETS)
        zero = float(final.loc[("zero-shot", "all"), "wer"])
        digit_clips = int(final.loc[("final", "digit"), "clips"])
        nod_clips = int(final.loc[("final", "no_digit"), "clips"])
        print(f"P35a {'held' if nod <= 16 else 'failed'}: final WER on no-digit clips is {nod:.2f} (at most 16)")
        print(f"P35b {'held' if discounted <= 12 else 'failed'}: final number-discounted SA-WER on all clips is {discounted:.2f} (at most 12)")
        print(f"P35c {'held' if l2 > studio and l2 > broad else 'failed'}: final subset WER L2 {l2:.2f}, studio_read {studio:.2f}, broadcast_other {broad:.2f}")
        print(f"sanity: final all WER {float(final.loc[('final', 'all'), 'wer']):.2f}, zero-shot all WER {zero:.2f}, "
              f"no_digit+digit clips {nod_clips + digit_clips} ({digit_clips} digit)")


if __name__ == "__main__":
    main()
