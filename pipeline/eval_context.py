#!/usr/bin/env python3
"""
Transcribe each recording in time order, prompting with the model's own previous hypotheses.

Clips are ordered by (recording, start) using --order_manifest (the local-clip manifests have
empty start/end). The prompt for a clip is the hypotheses of the previous k clips of the same
recording, joined with a space and cut to the last --prompt_tokens of the v1.0 tokenizer.
k = 0, or the first clip of a recording, uses the plain harness call (no prompt).

Outputs in --out_dir/<set name>/<name>/:
  predictions.jsonl   utt_id, group, ref, hyp, prompt, prompt_tokens (resumable)
  metrics.json        corpus WER/CER with the harness CI, plus repeat and carry-over rates

Example:
  CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src .venv/Scripts/python.exe -X utf8 pipeline/eval_context.py \
      --manifest data/local_clips/splits_fa-dev.csv --order_manifest data/splits_fa/dev.csv \
      --set_name splits_fa-dev --compute_type int8 --k 1 --limit 3 \
      --name cpu_k1 --out_dir results/context
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from tokenizers import Tokenizer
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bangla_asr.common.audio import load_row_audio
from bangla_asr.common.safe_io import atomic_write_text, read_jsonl, repair_jsonl
from bangla_asr.common.provenance import RunRecord
from bangla_asr.common.stats import corpus_rates, edit_counts
from bangla_asr.common.text import normalize_bangla_text

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_zero_shot import build


def ordered_clips(manifest, order_manifest):
    """Rows of the clip manifest sorted by (recording, start from the order manifest)."""
    df = pd.read_csv(manifest, encoding="utf-8-sig")
    order = pd.read_csv(order_manifest, encoding="utf-8-sig")
    if "utt_id" not in df.columns or "recording" not in df.columns:
        raise SystemExit("manifest needs utt_id and recording")
    if "utt_id" not in order.columns or "start" not in order.columns:
        raise SystemExit("order manifest needs utt_id and start")
    starts = order.drop_duplicates("utt_id").set_index("utt_id")["start"]
    df = df.copy()
    df["start"] = df["utt_id"].map(starts)
    missing = int(df["start"].isna().sum())
    if missing:
        raise SystemExit(f"{missing} clips have no start time in {order_manifest}")
    return df.sort_values(["recording", "start"], kind="mergesort").reset_index(drop=True)


def apply_limit(df, limit):
    """First `limit` clips of the first recording, already in time order. None keeps every clip."""
    if not limit:
        return df
    if df.empty:
        return df
    first = df["recording"].iloc[0]
    return df[df["recording"] == first].head(limit).reset_index(drop=True)


def cap_prompt(tok, text, n_tokens):
    """The longest run of whole last words of `text` that fits in n_tokens. Short text is returned unchanged.
    Cutting on a word (not token) boundary keeps a half word like 'ড়িটা' out of the prompt."""
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) <= n_tokens:
        return text, len(ids)
    words, kept, n = text.split(), "", 0
    for i in range(len(words) - 1, -1, -1):
        cand = " ".join(words[i:])
        m = len(tok.encode(cand, add_special_tokens=False).ids)
        if m > n_tokens:
            break
        kept, n = cand, m
    return kept, n


def make_prompt(tok, hyps, k, n_tokens):
    """Previous k hypotheses of this recording, or ('', 0) when there is nothing to prompt with."""
    if k <= 0 or not hyps:
        return "", 0
    joined = " ".join(h.strip() for h in hyps[-k:] if h and h.strip())
    if not joined:
        return "", 0
    return cap_prompt(tok, joined, n_tokens)


def has_repeated_4gram(hyp):
    """True when any normalized word 4-gram occurs at least three times."""
    words = normalize_bangla_text(hyp).split()
    seen = {}
    for i in range(len(words) - 3):
        gram = (words[i], words[i + 1], words[i + 2], words[i + 3])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] >= 3:
            return True
    return False


def carries_prompt(hyp, prompt, n=5):
    """True when the hypothesis starts with the last n words of the prompt."""
    tail = normalize_bangla_text(prompt).split()[-n:]
    if not tail:
        return False
    return normalize_bangla_text(hyp).split()[:len(tail)] == tail


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--order_manifest", required=True)
    p.add_argument("--set_name", required=True)
    p.add_argument("--model", default="data/release/model-ct2")
    p.add_argument("--compute_type", default="float16")
    p.add_argument("--k", type=int, required=True, help="previous clips of the same recording to prompt with; 0 = none")
    p.add_argument("--prompt_tokens", type=int, default=128, help="keep the last this many prompt tokens")
    p.add_argument("--name", required=True)
    p.add_argument("--out_dir", default="results/context")
    p.add_argument("--limit", type=int, default=None,
                   help="first N clips of the first recording in time order (CPU checks)")
    args = p.parse_args()
    if args.k < 0:
        raise SystemExit("--k must be >= 0")
    if args.prompt_tokens < 1:
        raise SystemExit("--prompt_tokens must be >= 1")

    man, order_man = Path(args.manifest), Path(args.order_manifest)
    out = Path(args.out_dir, args.set_name, args.name)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    tok_path = Path(args.model) / "tokenizer.json"
    if not tok_path.is_file():
        raise SystemExit(f"no tokenizer at {tok_path}")

    with RunRecord(out / "run_info.json", inputs=[man, order_man]) as rec:
        df = apply_limit(ordered_clips(man, order_man), args.limit)
        ref_col = "text" if "text" in df.columns else "gt"
        repair_jsonl(pred_path)
        done = {r["utt_id"]: r for r in read_jsonl(pred_path)}
        todo = [r for r in df.to_dict("records") if r["utt_id"] not in done]
        print(f"{args.set_name} | k={args.k}: {len(df)} utterances, {len(df) - len(todo)} done, "
              f"{len(todo)} to go -> {out}")

        tok = Tokenizer.from_file(str(tok_path))
        history = {}
        elapsed, audio_s = None, 0.0
        if todo:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, _family = build(args.model, "ct2", device, compute_type=args.compute_type)
            t0 = time.time()
            with pred_path.open("a", encoding="utf-8") as f:
                for r in tqdm(df.to_dict("records"), desc="transcribing"):
                    rec_id = str(r["recording"])
                    hist = history.setdefault(rec_id, [])
                    if r["utt_id"] in done:
                        hist.append(done[r["utt_id"]].get("hyp") or "")
                        continue
                    prompt, n_tok = make_prompt(tok, hist, args.k, args.prompt_tokens)
                    audio = load_row_audio(r)
                    audio_s += len(audio) / 16000
                    if prompt:
                        hyp = model.transcribe([audio], prompts=[prompt])[0]
                    else:
                        hyp = model.transcribe([audio])[0]
                    f.write(json.dumps({"utt_id": r["utt_id"], "group": rec_id, "ref": str(r[ref_col]),
                                        "hyp": hyp, "prompt": prompt, "prompt_tokens": n_tok},
                                       ensure_ascii=False) + "\n")
                    f.flush()
                    hist.append(hyp)
            elapsed = time.time() - t0

        ids = set(df["utt_id"])
        preds = [r for r in read_jsonl(pred_path) if r["utt_id"] in ids]
        scored = [dict(edit_counts(r["hyp"], r["ref"]), group=r["group"]) for r in preds]
        metrics = corpus_rates(scored, group_key="group")
        prompted = [r for r in preds if r.get("prompt")]
        metrics.update({
            "set": args.set_name,
            "model": args.model,
            "manifest": str(man),
            "order_manifest": str(order_man),
            "normalizer": "bangla_asr.common.text.normalize_bangla_text",
            "decoding": "greedy",
            "k": args.k,
            "prompt_tokens": args.prompt_tokens,
            "compute_type": args.compute_type,
            "repeat_rate": (sum(has_repeated_4gram(r["hyp"]) for r in preds) / len(preds)) if preds else None,
            "carryover_rate": (sum(carries_prompt(r["hyp"], r["prompt"]) for r in prompted) / len(prompted))
            if prompted else None,
        })
        if elapsed is not None:
            metrics.update({"last_run_seconds": round(elapsed, 1),
                            "last_run_audio_hours": round(audio_s / 3600, 3),
                            "last_run_rtf": round(elapsed / max(1e-9, audio_s), 4)})
        atomic_write_text(out / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))
        rec.extra.update({"k": args.k, "prompt_tokens": args.prompt_tokens, "compute_type": args.compute_type})
        rec.outputs = [pred_path, out / "metrics.json"]
        lo, hi = metrics.get("wer_ci95", [float("nan")] * 2)
        wer = metrics["wer"]
        print(f"WER {100 * wer:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]  CER {100 * metrics['cer']:.2f}%  "
              f"({metrics['n_utterances']} utt, {metrics.get('n_groups')} groups)")


if __name__ == "__main__":
    main()
