#!/usr/bin/env python3
"""
Out-of-corpus dialect test (UAP set, PROGRESS §115). No model is run.

Closed-set sentence identification is the primary metric. Content-word recall
is secondary. WER and CER are reported and not used for a claim. Uncertainty
is a paired cluster bootstrap: 2,000 resamples, seed 0, clusters = group
(region x category).

  PYTHONPATH=src .venv/Scripts/python.exe analysis/dialect_sentence_id.py
  PYTHONPATH=src .venv/Scripts/python.exe analysis/dialect_sentence_id.py --results_root <scratch> --out_dir <scratch>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from bangla_asr.common.provenance import RunRecord  # noqa: E402
from bangla_asr.common.safe_io import read_jsonl  # noqa: E402
from bangla_asr.common.text import normalize_bangla_text  # noqa: E402
from spelling_keys import fold  # noqa: E402

RUNS = ("final_a100", "retrain_bd", "tugstugi_a100")
PAIRS = (
    ("retrain_bd", "final_a100"),
    ("retrain_bd", "tugstugi_a100"),
    ("tugstugi_a100", "final_a100"),
)
TRAINING_REGIONS = ("barishal", "chittagong", "rangpur", "sylhet")
SCOPES = ("noakhali", "training_regions", "all", *TRAINING_REGIONS)
METRICS = ("identification", "content_word_recall", "wer", "cer")
N_BOOT, SEED = 2000, 0
MANIFEST = Path("data/external/uap_dialect/test.csv")


def _kind(run: str) -> str:
    return "zeroshot" if run == "tugstugi_a100" else "finetuned"


def identify(hyps, refs, sentences) -> list[float]:
    """Credit 1/k when the normalized reference is among k tied nearest script sentences.

    Script sentences are normalized and deduped first, so two raw sentences that
    normalize to one candidate are not double counted. Distance is character
    Levenshtein.
    """
    if len(hyps) != len(refs):
        raise ValueError(f"hyps ({len(hyps)}) and refs ({len(refs)}) differ")
    if not hyps:
        return []
    norm_h = [normalize_bangla_text(h) for h in hyps]
    norm_r = [normalize_bangla_text(r) for r in refs]
    unique = list(dict.fromkeys(normalize_bangla_text(s) for s in sentences))
    if not unique:
        return [0.0] * len(hyps)
    dist = process.cdist(norm_h, unique, scorer=Levenshtein.distance, workers=-1)
    index = {s: j for j, s in enumerate(unique)}
    credits = []
    for i, ref in enumerate(norm_r):
        row = dist[i]
        best = row.min()
        k = int((row == best).sum())
        j = index.get(ref)
        hit = j is not None and row[j] == best
        credits.append((1.0 / k) if hit else 0.0)
    return credits


def content_words(sentences) -> set[str]:
    """Normalized words in at most 1% of unique normalized sentences, length >= 3."""
    unique = list(dict.fromkeys(normalize_bangla_text(s) for s in sentences))
    n = len(unique)
    if n == 0:
        return set()
    df: dict[str, int] = {}
    for sentence in unique:
        for word in set(sentence.split()):
            df[word] = df.get(word, 0) + 1
    return {word for word, count in df.items() if len(word) >= 3 and count * 100 <= n}


def content_word_hits(ref: str, hyp: str, content: set[str]) -> tuple[int, int]:
    """Reference content-word tokens whose fold key appears on some hypothesis word."""
    ref_words = normalize_bangla_text(ref).split()
    hyp_keys = {fold(word) for word in normalize_bangla_text(hyp).split()}
    targets = [word for word in ref_words if word in content]
    hits = sum(fold(word) in hyp_keys for word in targets)
    return hits, len(targets)


def _wer_cer(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """Word edits as paired_compare.word_edits; character edits on the same normalized strings."""
    from paired_compare import word_edits

    word_n, ref_words = word_edits(ref, hyp)
    r, h = normalize_bangla_text(ref), normalize_bangla_text(hyp)
    return word_n, ref_words, Levenshtein.distance(r, h), len(r)


def cluster_bootstrap(groups, num, den, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Corpus ratio sum(num)/sum(den) with a cluster bootstrap.

    Clusters are resampled with replacement and the ratio is recomputed on the
    pooled rows. Same seed and same group order reproduce the same draws.
    """
    groups = list(groups)
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    if len(groups) != len(num) or len(groups) != len(den):
        raise ValueError("groups, num, and den must be the same length")
    clusters = sorted(set(groups))
    index = {g: i for i, g in enumerate(clusters)}
    gidx = np.fromiter((index[g] for g in groups), dtype=np.int32, count=len(groups))
    gnum = np.bincount(gidx, weights=num, minlength=len(clusters))
    gden = np.bincount(gidx, weights=den, minlength=len(clusters))
    rng = np.random.default_rng(seed)
    samp = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    draws = gnum[samp].sum(1) / np.maximum(1e-12, gden[samp].sum(1))
    total_den = float(den.sum())
    value = float(num.sum() / total_den) if total_den else float("nan")
    lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
    return {"value": value, "ci_lo": lo, "ci_hi": hi, "draws": draws}


def _significant(lo: float, hi: float) -> bool:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    return not (lo <= 0 <= hi)


def _load_run(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing predictions: {path}")
    rows = {}
    for rec in read_jsonl(path):
        utt = rec.get("utt_id")
        if not utt or "hyp" not in rec:
            raise SystemExit(f"{path}: a row is missing utt_id or hyp")
        if utt in rows:
            raise SystemExit(f"{path}: duplicate utt_id {utt}")
        rows[utt] = rec
    return rows


def _scope_ids(scope: str, utt_ids: list[str], region_of: dict[str, str]) -> list[str]:
    if scope == "all":
        return list(utt_ids)
    if scope == "training_regions":
        keep = set(TRAINING_REGIONS)
        return [u for u in utt_ids if region_of[u] in keep]
    return [u for u in utt_ids if region_of[u] == scope]


def score(results_root: Path, manifest_path: Path = MANIFEST) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not manifest_path.is_file():
        raise SystemExit(f"missing manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig", dtype=str)
    by_id = {}
    for rec in manifest.to_dict("records"):
        utt = rec["utt_id"]
        if utt in by_id:
            raise SystemExit(f"manifest duplicate utt_id {utt}")
        by_id[utt] = rec
    # Closed set is every script sentence, including clips a run did not score.
    sentences = [rec["text"] for rec in by_id.values()]
    content = content_words(sentences)

    runs = {name: _load_run(Path(results_root) / _kind(name) / "uap_dialect-test" / name / "predictions.jsonl") for name in RUNS}
    covered = [set(runs[name]) for name in RUNS]
    if not all(s == covered[0] for s in covered):
        detail = ", ".join(f"{name} {len(runs[name])}" for name in RUNS)
        raise SystemExit(f"runs do not cover the same clips ({detail})")
    if not covered[0]:
        raise SystemExit("runs do not cover the same clips (no clips)")
    missing = sorted(u for u in covered[0] if u not in by_id)
    if missing:
        raise SystemExit(f"{len(missing)} predicted clips are not in the manifest, e.g. {missing[0]}")

    utt_ids = sorted(covered[0])
    region_of = {u: by_id[u]["region"] for u in utt_ids}
    group_of = {u: str(by_id[u]["group"]) for u in utt_ids}
    text_of = {u: by_id[u]["text"] for u in utt_ids}
    hyps = {name: [runs[name][u]["hyp"] for u in utt_ids] for name in RUNS}
    refs = [text_of[u] for u in utt_ids]
    credits = {name: identify(hyps[name], refs, sentences) for name in RUNS}

    per = {name: {} for name in RUNS}
    for i, utt in enumerate(utt_ids):
        ref = text_of[utt]
        for name in RUNS:
            hyp = hyps[name][i]
            hits, words = content_word_hits(ref, hyp, content)
            word_n, ref_words, char_n, ref_chars = _wer_cer(ref, hyp)
            per[name][utt] = {
                "identification": (credits[name][i], 1.0),
                "content_word_recall": (float(hits), float(words)),
                "wer": (float(word_n), float(ref_words)),
                "cer": (float(char_n), float(ref_chars)),
            }

    score_rows, pair_rows = [], []
    for scope in SCOPES:
        ids = _scope_ids(scope, utt_ids, region_of)
        if not ids:
            raise SystemExit(f"scope {scope} has no clips")
        groups = [group_of[u] for u in ids]
        boot = {}
        for name in RUNS:
            for metric in METRICS:
                num = [per[name][u][metric][0] for u in ids]
                den = [per[name][u][metric][1] for u in ids]
                boot[(name, metric)] = cluster_bootstrap(groups, num, den)
                est = boot[(name, metric)]
                score_rows.append({
                    "scope": scope,
                    "model": name,
                    "metric": metric,
                    "value": est["value"],
                    "ci_lo": est["ci_lo"],
                    "ci_hi": est["ci_hi"],
                    "clips": len(ids),
                })
        for left, right in PAIRS:
            for metric in METRICS:
                a, b = boot[(left, metric)], boot[(right, metric)]
                draws = a["draws"] - b["draws"]
                lo, hi = (float(x) for x in np.percentile(draws, [2.5, 97.5]))
                pair_rows.append({
                    "scope": scope,
                    "pair": f"{left} - {right}",
                    "metric": metric,
                    "diff": a["value"] - b["value"],
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "significant": _significant(lo, hi),
                })
    return pd.DataFrame(score_rows), pd.DataFrame(pair_rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_root", default="results/modal")
    p.add_argument("--out_dir", default="results/uap_dialect")
    args = p.parse_args()

    out = Path(args.out_dir)
    paths = [Path(args.results_root) / _kind(name) / "uap_dialect-test" / name / "predictions.jsonl" for name in RUNS]
    with RunRecord(out / "run_info.json", inputs=[MANIFEST, *paths]) as rec:
        rec.extra = {"n_boot": N_BOOT, "seed": SEED, "clusters": "group"}
        scores, pairs = score(Path(args.results_root))
        out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(out / "scores.csv", index=False)
        pairs.to_csv(out / "pairs.csv", index=False)
        rec.outputs = [out / "scores.csv", out / "pairs.csv"]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    print(scores.round(4).to_string(index=False))
    print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
