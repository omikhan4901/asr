#!/usr/bin/env python3
"""WER by estimated SNR for predictions that already exist. No decoding.

Estimates each clip's SNR with WADA-SNR, bins the clips, and scores each
bin with the same edit counts and cluster bootstrap as pipeline/eval_zero_shot.py.

  PYTHONPATH=src .venv/Scripts/python.exe -X utf8 analysis/snr_bins.py ^
      --sets splits_fa-eval,fleurs-test,kathbath-valid,cv-test ^
      --systems final_a100=results/modal/finetuned,tugstugi_a100=results/modal/zeroshot ^
      --out results/snr
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

# A GPU eval may be running. Hide CUDA before torch is imported (audio.py
# imports it) and never clear a value the parent already set.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from bangla_asr.common.audio import load_row_audio
from bangla_asr.common.safe_io import atomic_write_text, read_jsonl
from bangla_asr.common.snr import wada_snr
from bangla_asr.common.stats import corpus_rates, edit_counts

FIXED_BINS = ("<5", "5-10", "10-15", "15-20", "20-30", ">=30")
SNR_FIELDS = ("utt_id", "group", "duration", "snr_db")
MANIFEST_DIR = REPO / "data" / "local_clips"


def _as_text(value) -> str:
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        if float(value).is_integer():
            return str(int(value))
    return str(value)


def _boundary(value) -> float:
    """Manifest start/end. Empty cells become nan so load_row_audio reads the whole file."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _cluster(recording, group, utt_id) -> str:
    if recording is not None and _as_text(recording):
        return _as_text(recording)
    if group is not None and _as_text(group):
        return _as_text(group)
    return _as_text(utt_id)


def _snr_worker(task: tuple) -> tuple:
    utt_id, group, audio_path, start, end = task
    row = {"audio_path": audio_path, "start": start, "end": end}
    try:
        audio = load_row_audio(row)
    except Exception as exc:
        return utt_id, group, "nan", "nan", f"{type(exc).__name__}: {exc}"
    duration = len(audio) / 16000.0
    estimate = wada_snr(audio)
    snr_text = "nan" if not math.isfinite(estimate) else f"{estimate:.6f}"
    return utt_id, group, f"{duration:.6f}", snr_text, ""


def _read_snr_csv(path: Path) -> dict:
    """utt_id -> {group, duration, snr}. Last complete row wins."""
    found = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return found
        fields = [name.strip() for name in reader.fieldnames]
        if tuple(fields[:4]) != SNR_FIELDS:
            raise SystemExit(f"{path} has columns {reader.fieldnames}, expected {','.join(SNR_FIELDS)}")
        for rec in reader:
            utt_id = (rec.get("utt_id") or "").strip()
            if not utt_id:
                continue
            try:
                duration = float(rec["duration"])
                snr = float(rec["snr_db"])
            except (TypeError, ValueError, KeyError):
                continue
            found[utt_id] = {"group": rec.get("group") or "", "duration": duration, "snr": snr}
    return found


def _tasks_for(df: pd.DataFrame, done: set) -> list:
    has_recording = "recording" in df.columns
    has_group = "group" in df.columns
    has_bounds = "start" in df.columns and "end" in df.columns
    tasks = []
    for rec in df.itertuples(index=False):
        utt_id = _as_text(rec.utt_id)
        if utt_id in done:
            continue
        recording = getattr(rec, "recording", None) if has_recording else None
        group = getattr(rec, "group", None) if has_group else None
        start = _boundary(getattr(rec, "start", None)) if has_bounds else float("nan")
        end = _boundary(getattr(rec, "end", None)) if has_bounds else float("nan")
        tasks.append((utt_id, _cluster(recording, group, utt_id), str(rec.audio_path), start, end))
    return tasks


def ensure_snr_csv(set_name: str, manifest: Path, out_dir: Path, workers: int) -> tuple:
    """Write results/snr/<set>_snr.csv. Returns (path, load_errors). Skips a complete cache."""
    df = pd.read_csv(manifest, encoding="utf-8-sig")
    path = out_dir / f"{set_name}_snr.csv"
    done = _read_snr_csv(path) if path.exists() and path.stat().st_size else {}
    want = {_as_text(utt) for utt in df["utt_id"]}
    if want and want <= set(done):
        print(f"{set_name}: SNR cache hit ({len(want)} clips) {path}", flush=True)
        return path, []

    missing = _tasks_for(df, set(done))
    print(f"{set_name}: estimating SNR for {len(missing)} clips ({len(done)} already cached)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    errors = []
    started = time.time()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(SNR_FIELDS)
        if workers <= 1:
            results = map(_snr_worker, missing)
            pool = None
        else:
            pool = mp.get_context("spawn").Pool(workers)
            results = pool.imap_unordered(_snr_worker, missing, chunksize=8)
        try:
            for count, (utt_id, group, duration, snr_db, error) in enumerate(results, start=1):
                if error:
                    errors.append(f"{set_name} {utt_id}: {error}")
                else:
                    writer.writerow([utt_id, group, duration, snr_db])
                if count % 50 == 0:
                    handle.flush()
                if count % 500 == 0 or count == len(missing):
                    print(
                        f"{set_name}: {count}/{len(missing)} "
                        f"({time.time() - started:.0f}s, {len(errors)} load errors)",
                        flush=True,
                    )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        handle.flush()
    if errors:
        print(f"{set_name}: {len(errors)} clips failed to load; first: {errors[0]}", flush=True)
    return path, errors


def _fixed_bin(snr: float) -> str:
    if not math.isfinite(snr):
        return "nan"
    if snr < 5:
        return "<5"
    if snr < 10:
        return "5-10"
    if snr < 15:
        return "10-15"
    if snr < 20:
        return "15-20"
    if snr < 30:
        return "20-30"
    return ">=30"


def _quintiles(table: dict) -> tuple:
    """Equal-count ranks of finite SNR. Returns (utt_id -> label, edge records)."""
    finite = sorted(
        ((utt_id, row["snr"]) for utt_id, row in table.items() if math.isfinite(row["snr"])),
        key=lambda item: (item[1], item[0]),
    )
    labels = {}
    edges = []
    n = len(finite)
    for q in range(5):
        chunk = finite[(q * n) // 5: ((q + 1) * n) // 5] if n else []
        name = f"Q{q + 1}"
        if not chunk:
            edges.append({"bin": name, "snr_min": None, "snr_max": None, "n": 0})
            continue
        lo, hi = chunk[0][1], chunk[-1][1]
        label = f"{name} [{lo:.1f}, {hi:.1f}]"
        for utt_id, _snr in chunk:
            labels[utt_id] = label
        edges.append({"bin": label, "snr_min": lo, "snr_max": hi, "n": len(chunk)})
    return labels, edges


def _summarize(name: str, pairs: list) -> dict:
    scored = [row for row, _duration in pairs]
    durations = [duration for _row, duration in pairs if math.isfinite(duration)]
    rates = corpus_rates(scored, group_key="group") if scored else {
        "wer": float("nan"),
        "cer": float("nan"),
        "n_utterances": 0,
        "ref_words": 0,
    }
    return {
        "bin": name,
        "n_clips": len(scored),
        "hours": float(sum(durations) / 3600.0) if durations else 0.0,
        "wer": rates["wer"],
        "cer": rates["cer"],
        "wer_ci95": rates.get("wer_ci95"),
        "cer_ci95": rates.get("cer_ci95"),
        "n_utterances": rates["n_utterances"],
        "n_groups": rates.get("n_groups", 0),
        "ref_words": rates["ref_words"],
    }


def _bin_rows(order: list, buckets: dict) -> list:
    names = list(order)
    if buckets.get("nan"):
        names.append("nan")
    return [_summarize(name, buckets.get(name, [])) for name in names]


def _spearman(snr_values: list, wer_values: list) -> dict:
    if len(snr_values) < 2:
        return {"n": len(snr_values), "rho": None, "pvalue": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = stats.spearmanr(snr_values, wer_values)
    rho = getattr(result, "statistic", None)
    if rho is None:
        rho = result.correlation
    pvalue = result.pvalue
    return {
        "n": len(snr_values),
        "rho": None if not math.isfinite(float(rho)) else float(rho),
        "pvalue": None if not math.isfinite(float(pvalue)) else float(pvalue),
    }


def _score_system(preds: list, table: dict, quintile_labels: dict) -> dict:
    fixed = defaultdict(list)
    quintile = defaultdict(list)
    overall = []
    spearman_snr = []
    spearman_wer = []
    for pred in preds:
        info = table.get(pred["utt_id"])
        if info is None:
            raise SystemExit(f"no SNR for {pred['utt_id']}")
        counts = edit_counts(pred["hyp"], pred["ref"])
        row = dict(counts, group=pred["group"])
        pair = (row, info["duration"])
        overall.append(pair)
        fixed[_fixed_bin(info["snr"])].append(pair)
        label = quintile_labels.get(pred["utt_id"], "nan")
        quintile[label].append(pair)
        if counts["ref_words"] > 0 and math.isfinite(info["snr"]):
            spearman_snr.append(info["snr"])
            spearman_wer.append(counts["word_edits"] / counts["ref_words"])
    q_order = []
    for label in quintile_labels.values():
        if label not in q_order:
            q_order.append(label)
    return {
        "overall": _summarize("all", overall),
        "fixed_bins": _bin_rows(list(FIXED_BINS), fixed),
        "quintile_bins": _bin_rows(q_order, quintile),
        "spearman_per_clip_wer_snr": _spearman(spearman_snr, spearman_wer),
    }


def _parse_systems(spec: str) -> list:
    systems = []
    for part in spec.split(","):
        if "=" not in part:
            raise SystemExit(f"--systems entry {part!r} is missing name=root")
        name, root = part.split("=", 1)
        name, root = name.strip(), root.strip()
        if not name or not root:
            raise SystemExit(f"--systems entry {part!r} is empty")
        systems.append((name, Path(root)))
    if not systems:
        raise SystemExit("--systems is empty")
    return systems


def _finite_or_none(value):
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _fmt_pct(value) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{100.0 * value:.2f}%"


def _fmt_ci(pair) -> str:
    if not pair or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in pair):
        return "n/a"
    return f"[{100.0 * pair[0]:.2f}, {100.0 * pair[1]:.2f}]"


def _fmt_num(value, digits: int) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_p(value) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "n/a"
    return f"{value:.2e}"


def _table(rows: list) -> list:
    lines = [
        "| bin | n | hours | WER | 95% CI | CER | 95% CI |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {bin} | {n} | {hours} | {wer} | {wer_ci} | {cer} | {cer_ci} |".format(
                bin=row["bin"],
                n=row["n_clips"],
                hours=_fmt_num(row["hours"], 3),
                wer=_fmt_pct(row["wer"]),
                wer_ci=_fmt_ci(row.get("wer_ci95")),
                cer=_fmt_pct(row["cer"]),
                cer_ci=_fmt_ci(row.get("cer_ci95")),
            )
        )
    return lines


def _render_md(report: dict) -> str:
    lines = [
        "# WER by estimated SNR",
        "",
        "WADA-SNR (Kim & Stern, Interspeech 2008) on the local clip audio.",
        "Fixed edges (dB): <5, 5-10, 10-15, 15-20, 20-30, >=30.",
        "Quintiles are equal-count ranks of each set's finite SNR (lowest fifth first).",
        "WER and CER use `edit_counts` and `corpus_rates` (cluster bootstrap by group, 1000 resamples, seed 0).",
        "The `all` row is every clip together. Its WER is checked against that run's `metrics.json` to 4 decimals.",
        "",
    ]
    for set_name, body in report["sets"].items():
        lines.append(f"## {set_name}")
        lines.append("")
        lines.append(
            f"{body['n_clips']} clips, {body['hours']:.3f} h, "
            f"SNR min {_fmt_num(body['snr_min'], 1)} / median {_fmt_num(body['snr_p50'], 1)} / "
            f"max {_fmt_num(body['snr_max'], 1)} dB"
            + (f", {body['n_nan_snr']} without an SNR." if body["n_nan_snr"] else ".")
        )
        lines.append("")
        for system, scored in body["systems"].items():
            rho = scored["spearman_per_clip_wer_snr"]
            status = "match" if scored["wer_matches_metrics_4dp"] else "MISMATCH"
            lines.append(f"### {system}")
            lines.append("")
            lines.append(
                f"Overall WER {_fmt_pct(scored['script_wer'])} "
                f"(script {_fmt_num(scored['script_wer'], 4)} vs metrics.json {_fmt_num(scored['metrics_wer'], 4)}: {status})."
            )
            lines.append(
                f"Spearman per-clip WER vs SNR (n={rho['n']}): "
                f"rho={_fmt_num(rho['rho'], 3)}, p={_fmt_p(rho['pvalue'])}."
            )
            lines.append("")
            lines.append("Fixed bins")
            lines.append("")
            lines.extend(_table(scored["fixed_bins"] + [scored["overall"]]))
            lines.append("")
            lines.append("Quintiles")
            lines.append("")
            lines.extend(_table(scored["quintile_bins"] + [scored["overall"]]))
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _build(sets: list, systems: list, out_dir: Path) -> tuple:
    report = {
        "method": "WADA-SNR",
        "citation": "Kim & Stern, Interspeech 2008",
        "fixed_edges_db": list(FIXED_BINS),
        "quintiles": "equal-count ranks of each set's finite WADA-SNR",
        "bootstrap": {"cluster": "group", "n_boot": 1000, "seed": 0},
        "normalizer": "bangla_asr.common.text.normalize_bangla_text",
        "sets": {},
    }
    mismatches = []
    for set_name in sets:
        table = _read_snr_csv(out_dir / f"{set_name}_snr.csv")
        manifest_ids = set(table)
        finite = [row["snr"] for row in table.values() if math.isfinite(row["snr"])]
        hours = sum(row["duration"] for row in table.values() if math.isfinite(row["duration"])) / 3600.0
        labels, edges = _quintiles(table)
        set_body = {
            "manifest": str(MANIFEST_DIR / f"{set_name}.csv"),
            "snr_csv": str(out_dir / f"{set_name}_snr.csv"),
            "n_clips": len(table),
            "hours": hours,
            "n_nan_snr": len(table) - len(finite),
            "snr_min": float(min(finite)) if finite else None,
            "snr_p50": float(np.median(finite)) if finite else None,
            "snr_max": float(max(finite)) if finite else None,
            "quintile_edges": edges,
            "systems": {},
        }
        for system, root in systems:
            run_dir = root / set_name / system
            pred_path = run_dir / "predictions.jsonl"
            metrics_path = run_dir / "metrics.json"
            if not pred_path.exists():
                raise SystemExit(f"missing predictions: {pred_path}")
            if not metrics_path.exists():
                raise SystemExit(f"missing metrics: {metrics_path}")
            manifest = pd.read_csv(MANIFEST_DIR / f"{set_name}.csv", encoding="utf-8-sig")
            ids = set(manifest["utt_id"].map(_as_text))
            if ids != manifest_ids:
                missing = len(ids - manifest_ids)
                extra = len(manifest_ids - ids)
                raise SystemExit(f"{set_name} SNR csv does not match the manifest ({missing} missing, {extra} extra)")
            preds = [row for row in read_jsonl(pred_path) if _as_text(row["utt_id"]) in ids]
            # Join on the text id written into the cache.
            for row in preds:
                row["utt_id"] = _as_text(row["utt_id"])
            scored = _score_system(preds, table, labels)
            official = float(json.loads(metrics_path.read_text(encoding="utf-8"))["wer"])
            script_wer = float(scored["overall"]["wer"])
            ok = math.isfinite(script_wer) and math.isfinite(official) and round(script_wer, 4) == round(official, 4)
            status = "PASS" if ok else "FAIL"
            print(
                f"CHECK {set_name} {system}: script={script_wer:.6f} metrics={official:.6f} "
                f"round4 {round(script_wer, 4):.4f} vs {round(official, 4):.4f} {status}",
                flush=True,
            )
            if not ok:
                mismatches.append(f"{set_name} {system}")
            scored.update({
                "predictions": str(pred_path),
                "metrics": str(metrics_path),
                "metrics_wer": official,
                "script_wer": script_wer,
                "wer_matches_metrics_4dp": ok,
            })
            set_body["systems"][system] = scored
        report["sets"][set_name] = set_body
    return report, mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description="Bin existing predictions by WADA-SNR and report WER.")
    parser.add_argument("--sets", required=True, help="Comma-separated local_clips manifest stems")
    parser.add_argument("--systems", required=True, help="name=results_root pairs, comma-separated")
    parser.add_argument("--out", default="results/snr")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    args = parser.parse_args()

    sets = [part.strip() for part in args.sets.split(",") if part.strip()]
    if not sets:
        raise SystemExit("--sets is empty")
    systems = _parse_systems(args.systems)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    load_errors = []
    for set_name in sets:
        manifest = MANIFEST_DIR / f"{set_name}.csv"
        if not manifest.exists():
            raise SystemExit(f"missing manifest {manifest}")
        _path, errors = ensure_snr_csv(set_name, manifest, out_dir, args.workers)
        load_errors.extend(errors)

    report, mismatches = _build(sets, systems, out_dir)
    payload = _finite_or_none(report)
    atomic_write_text(out_dir / "snr_bins.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    atomic_write_text(out_dir / "snr_bins.md", _render_md(payload))
    print(f"wrote {out_dir / 'snr_bins.json'}", flush=True)
    print(f"wrote {out_dir / 'snr_bins.md'}", flush=True)
    if load_errors or mismatches:
        print(f"FAILED load_errors={len(load_errors)} wer_mismatches={mismatches}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
