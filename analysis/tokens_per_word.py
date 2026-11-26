#!/usr/bin/env python3
"""
Tokens per word for v1.0's Bangla BPE versus the original Whisper tokenizer.

v1.0 (data/release/model) keeps a custom Bangla-only merge list, so English
falls apart into letters. The original tokenizer is openai/whisper-medium
(tokenizer files only).

On the paired FLEURS test sentences (bn_in / en_us, matched by sentence id):
  Bangla with v1.0, Bangla with the original tokenizer, English with the original.
The same Bangla measurements are repeated on DL Sprint dev text only
(data/splits_fa/dev.csv, column text). Eval and test are not read.

Paired ratios are token counts per sentence: original-Bangla / original-English,
and original-Bangla / v1.0-Bangla. A second block counts how many distinct ids
v1.0 produces on train_clean.csv + dev.csv, and how many vocab ids are reachable
(single bytes, merge results, and added special tokens).

Example:
  PYTHONPATH=src .venv/Scripts/python.exe analysis/tokens_per_word.py
"""

import csv
import json
import shutil
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from bangla_asr.common.safe_io import atomic_write_text  # noqa: E402

V1_DIR = REPO / "data" / "release" / "model"
TEXT_DIR = REPO / "data" / "external" / "fleurs_text"
DEV_CSV = REPO / "data" / "splits_fa" / "dev.csv"
TRAIN_CSV = REPO / "data" / "splits_fa" / "train_clean.csv"
OUT_JSON = REPO / "results" / "speed" / "tokens_per_word.json"
ORIGINAL_ID = "openai/whisper-medium"
LANGS = ("bn_in", "en_us")


def byte_symbols():
    """The 256 symbols GPT-2 / Whisper use for single bytes."""
    ordered = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = [chr(n) for n in ordered]
    seen = set(ordered)
    extra = 0
    for byte in range(256):
        if byte not in seen:
            chars.append(chr(256 + extra))
            extra += 1
    return set(chars)


def merge_result(merge):
    if isinstance(merge, str):
        parts = merge.split(" ")
    else:
        parts = list(merge)
    if len(parts) != 2:
        raise SystemExit(f"merge does not have two parts: {merge!r}")
    return parts[0] + parts[1]


def reachable_ids(tokenizer_json: Path):
    """Vocab ids BPE can emit: single bytes, merge results, added specials."""
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    merges = data["model"]["merges"]
    ids = set()
    missing_bytes = [ch for ch in byte_symbols() if ch not in vocab]
    if missing_bytes:
        raise SystemExit(f"{tokenizer_json} is missing {len(missing_bytes)} single-byte symbols")
    for ch in byte_symbols():
        ids.add(vocab[ch])
    hits = 0
    for merge in merges:
        piece = merge_result(merge)
        tid = vocab.get(piece)
        if tid is not None:
            ids.add(tid)
            hits += 1
    if hits < len(merges) * 0.9:
        raise SystemExit(f"only {hits} of {len(merges)} merges are vocab entries in {tokenizer_json}")
    for token, tid in vocab.items():
        if token.startswith("<|") and token.endswith("|>"):
            ids.add(tid)
    for added in data.get("added_tokens", []):
        ids.add(int(added["id"]))
    return {
        "reachable_ids": len(ids),
        "single_byte_ids": 256,
        "merge_results_in_vocab": hits,
        "merges": len(merges),
        "vocab_entries": len(vocab),
        "added_token_entries": len(data.get("added_tokens", [])),
    }, ids


def trim_keep_ids(tokenizer_json: Path, vocab_size: int) -> list:
    """Sorted old ids to keep: reachable BPE ids plus the timestamp block.

    ``reachable_ids`` is the 12,107 single-byte, merge-result and added-special ids.
    Whisper does not store timestamp strings in ``tokenizer.json``. Their ids are the
    contiguous range after ``<|notimestamps|>`` up to ``vocab_size - 1`` (1,501 tokens,
    0.00 through 30.00). Generation addresses them as ``no_timestamps_token_id + 1 + step``.
    """
    _, ids = reachable_ids(tokenizer_json)
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    notime = None
    for added in data.get("added_tokens", []):
        if added.get("content") == "<|notimestamps|>":
            notime = int(added["id"])
    if notime is None:
        raise SystemExit(f"{tokenizer_json} has no <|notimestamps|> token")
    if notime not in ids:
        raise SystemExit("<|notimestamps|> is outside the reachable id set")
    if notime + 1 > vocab_size:
        raise SystemExit(f"vocab_size {vocab_size} does not cover timestamps after <|notimestamps|> ({notime})")
    ids.update(range(notime + 1, vocab_size))
    for added in data.get("added_tokens", []):
        aid = int(added["id"])
        if aid not in ids:
            raise SystemExit(f"added token {added.get('content')!r} id {aid} is not in the kept set")
    return sorted(ids)


def fetch_tsv(code: str) -> Path:
    from huggingface_hub import hf_hub_download

    src = hf_hub_download(repo_id="google/fleurs", filename=f"data/{code}/test.tsv", repo_type="dataset")
    dest = TEXT_DIR / code / "test.tsv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def fleurs_sentences(path: Path) -> dict:
    """sentence id -> raw transcription. Repeated speaker rows keep the first text."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise SystemExit(f"{path} row has {len(parts)} columns, expected at least 3")
        sid = int(parts[0])
        if sid not in out:
            out[sid] = parts[2]
    return out


def read_text_column(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "text" not in reader.fieldnames:
            raise SystemExit(f"{path} has no text column")
        return [row["text"] for row in reader]


def encode_all(texts, tokenizer):
    return [tokenizer.encode(text, add_special_tokens=False) for text in texts]


def summarize(texts, id_lists):
    words = tokens = characters = 0
    for text, ids in zip(texts, id_lists):
        words += len(text.split())
        tokens += len(ids)
        characters += len(text)
    return {
        "sentences": len(texts),
        "words": words,
        "tokens": tokens,
        "tokens_per_word": round(tokens / words, 6) if words else None,
        "chars_per_token": round(characters / tokens, 6) if tokens else None,
    }


def ratio_summary(numerator, denominator):
    ratios = [n / d for n, d in zip(numerator, denominator) if d]
    if not ratios:
        raise SystemExit("no sentences with a non-zero token count in the denominator")
    return {
        "sentences": len(ratios),
        "mean": round(statistics.mean(ratios), 6),
        "median": round(statistics.median(ratios), 6),
    }


def counts(id_lists):
    return [len(ids) for ids in id_lists]


def print_row(label, row):
    print(f"{label:<28} {row['sentences']:>10} {row['words']:>8} {row['tokens']:>8} "
          f"{row['tokens_per_word']:>12.3f} {row['chars_per_token']:>12.3f}")


def print_ratio(label, row):
    print(f"{label}  n={row['sentences']}  mean={row['mean']:.3f}  median={row['median']:.3f}")


def main():
    paths = {code: fetch_tsv(code) for code in LANGS}
    by_lang = {code: fleurs_sentences(paths[code]) for code in LANGS}
    paired_ids = sorted(set(by_lang["bn_in"]) & set(by_lang["en_us"]))
    if not paired_ids:
        raise SystemExit("no FLEURS sentence ids in common between bn_in and en_us")
    bn_texts = [by_lang["bn_in"][i] for i in paired_ids]
    en_texts = [by_lang["en_us"][i] for i in paired_ids]

    dev_texts = read_text_column(DEV_CSV)
    train_texts = read_text_column(TRAIN_CSV)
    if not dev_texts or not train_texts:
        raise SystemExit("dev.csv or train_clean.csv has no text rows")

    from transformers import WhisperTokenizer

    v1 = WhisperTokenizer.from_pretrained(str(V1_DIR))
    original = WhisperTokenizer.from_pretrained(ORIGINAL_ID)

    bn_v1_ids = encode_all(bn_texts, v1)
    bn_orig_ids = encode_all(bn_texts, original)
    en_orig_ids = encode_all(en_texts, original)
    dev_v1_ids = encode_all(dev_texts, v1)
    dev_orig_ids = encode_all(dev_texts, original)
    train_v1_ids = encode_all(train_texts, v1)

    fleurs = {
        "bn_v1": summarize(bn_texts, bn_v1_ids),
        "bn_original": summarize(bn_texts, bn_orig_ids),
        "en_original": summarize(en_texts, en_orig_ids),
    }
    dev = {
        "bn_v1": summarize(dev_texts, dev_v1_ids),
        "bn_original": summarize(dev_texts, dev_orig_ids),
    }
    ratios = {
        "fleurs_bn_original_over_en_original": ratio_summary(counts(bn_orig_ids), counts(en_orig_ids)),
        "fleurs_bn_original_over_bn_v1": ratio_summary(counts(bn_orig_ids), counts(bn_v1_ids)),
        "dev_bn_original_over_bn_v1": ratio_summary(counts(dev_orig_ids), counts(dev_v1_ids)),
    }

    trim_meta, reachable = reachable_ids(V1_DIR / "tokenizer.json")
    produced = set()
    for id_list in train_v1_ids + dev_v1_ids:
        produced.update(id_list)
    outside = produced - reachable
    trim = {
        "distinct_ids_train_and_dev": len(produced),
        "reachable_ids": trim_meta["reachable_ids"],
        "distinct_ids_not_reachable": len(outside),
        "train_rows": len(train_texts),
        "dev_rows": len(dev_texts),
        "single_byte_ids": trim_meta["single_byte_ids"],
        "merge_results_in_vocab": trim_meta["merge_results_in_vocab"],
        "merges": trim_meta["merges"],
        "vocab_entries": trim_meta["vocab_entries"],
        "added_token_entries": trim_meta["added_token_entries"],
    }

    payload = {
        "v1_tokenizer": "data/release/model",
        "original_tokenizer": ORIGINAL_ID,
        "fleurs": {
            "source": "google/fleurs data/{bn_in,en_us}/test.tsv raw transcription, matched on sentence id",
            **fleurs,
        },
        "dl_sprint_dev": {
            "source": "data/splits_fa/dev.csv column text",
            **dev,
        },
        "paired_ratios_tokens_per_sentence": ratios,
        "v1_vocab_trim": trim,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUT_JSON, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    print(f"{'set':<28} {'sentences':>10} {'words':>8} {'tokens':>8} {'tokens/word':>12} {'chars/token':>12}")
    print_row("FLEURS bn v1.0", fleurs["bn_v1"])
    print_row("FLEURS bn original", fleurs["bn_original"])
    print_row("FLEURS en original", fleurs["en_original"])
    print_row("DL Sprint dev bn v1.0", dev["bn_v1"])
    print_row("DL Sprint dev bn original", dev["bn_original"])
    print_ratio("bn-original/en-original (FLEURS)", ratios["fleurs_bn_original_over_en_original"])
    print_ratio("bn-original/bn-v1.0 (FLEURS)", ratios["fleurs_bn_original_over_bn_v1"])
    print_ratio("bn-original/bn-v1.0 (DL Sprint dev)", ratios["dev_bn_original_over_bn_v1"])
    print(f"v1.0 distinct token ids on train_clean+dev: {trim['distinct_ids_train_and_dev']}")
    print(f"v1.0 reachable ids (single bytes + merge results + specials): {trim['reachable_ids']}")


if __name__ == "__main__":
    main()
