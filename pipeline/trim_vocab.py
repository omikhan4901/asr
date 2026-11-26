#!/usr/bin/env python3
"""
Cut v1.0's Whisper vocabulary down to the ids its Bangla tokenizer can produce.

Keep set = sorted reachable ids (single bytes, BPE merge results, added specials)
plus the timestamp block after <|notimestamps|>. Old ids stay in ascending order,
so gaps close but offsets inside the special-token block do not. That matters
because WhisperTokenizer does not read language or timestamp ids out of the
files: language id is <|startoftranscript|> + 1 + index in LANGUAGES, and a
timestamp id is <|notimestamps|> + 1 + step. transformers also rebuilds the
tokenizer from tokenizer.json vocab/merges and then appends added tokens that
are not already in the vocab, in id order. The rewritten vocab is therefore a
dense 0..V-1 whose last entry is <|endoftext|>, and every added-token id is
the new id. The same map is written through config.json and generation_config.json.

Example:
  PYTHONPATH=src .venv/Scripts/python.exe pipeline/trim_vocab.py --model data/release/model --out data/release/model-trim
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from analysis.tokens_per_word import trim_keep_ids  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text  # noqa: E402

TOKEN_ID_FIELDS = (
    "decoder_start_token_id",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "no_timestamps_token_id",
)
SUPPRESS_FIELDS = ("suppress_tokens", "begin_suppress_tokens")
COPY_IF_PRESENT = (
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)


def must_map(old_id, old_to_new, where):
    if old_id not in old_to_new:
        raise SystemExit(f"{where}: token id {old_id} is not in the kept set")
    return old_to_new[old_id]


def remap_token_fields(obj, old_to_new, dropped, label):
    for name in TOKEN_ID_FIELDS:
        value = getattr(obj, name, None)
        if value is None:
            continue
        setattr(obj, name, must_map(int(value), old_to_new, f"{label}.{name}"))
    lang = getattr(obj, "lang_to_id", None)
    if lang:
        setattr(obj, "lang_to_id", {k: must_map(int(v), old_to_new, f"{label}.lang_to_id[{k}]") for k, v in lang.items()})
    task = getattr(obj, "task_to_id", None)
    if task:
        setattr(obj, "task_to_id", {k: must_map(int(v), old_to_new, f"{label}.task_to_id[{k}]") for k, v in task.items()})
    forced = getattr(obj, "forced_decoder_ids", None)
    if forced:
        remapped = []
        for pair in forced:
            pos, tid = pair
            remapped.append([pos, must_map(int(tid), old_to_new, f"{label}.forced_decoder_ids")])
        setattr(obj, "forced_decoder_ids", remapped)
    for name in SUPPRESS_FIELDS:
        values = getattr(obj, name, None)
        if not values:
            continue
        kept, n_drop = [], 0
        for tid in list(values):
            tid = int(tid)
            if tid in old_to_new:
                kept.append(old_to_new[tid])
            else:
                n_drop += 1
        setattr(obj, name, kept)
        dropped[f"{label}.{name}"] = n_drop


def remap_post_processor(post, old_to_new):
    if not isinstance(post, dict):
        return
    specials = post.get("special_tokens") or {}
    for name, spec in specials.items():
        if isinstance(spec, dict) and "ids" in spec:
            spec["ids"] = [must_map(int(i), old_to_new, f"tokenizer post_processor {name}") for i in spec["ids"]]


def rewrite_tokenizer(src: Path, dst: Path, old_to_new):
    data = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    new_vocab = {}
    for token, old_id in vocab.items():
        old_id = int(old_id)
        if old_id in old_to_new:
            new_vocab[token] = old_to_new[old_id]
    ids = sorted(new_vocab.values())
    if ids != list(range(len(ids))):
        raise SystemExit("rewritten BPE vocab ids are not the dense range 0..V-1")
    eot = new_vocab.get("<|endoftext|>")
    if eot != len(new_vocab) - 1:
        raise SystemExit("<|endoftext|> is not the last id in the rewritten BPE vocab")
    data["model"]["vocab"] = new_vocab
    for added in data.get("added_tokens", []):
        added["id"] = must_map(int(added["id"]), old_to_new, f"added token {added.get('content')}")
    remap_post_processor(data.get("post_processor"), old_to_new)
    atomic_write_text(dst / "tokenizer.json", json.dumps(data, ensure_ascii=False) + "\n")


def copy_sidecar_files(src: Path, dst: Path):
    """Copy tokenizer/processor sidecars. None of these hold numeric token ids."""
    for name in COPY_IF_PRESENT:
        path = src / name
        if path.is_file():
            shutil.copyfile(path, dst / name)


def folder_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def parameter_count(model) -> int:
    seen = set()
    total = 0
    for param in model.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total


def self_check(src: Path, dst: Path, old_to_new):
    from transformers import WhisperTokenizer
    from transformers.models.whisper.tokenization_whisper import LANGUAGES

    old = WhisperTokenizer.from_pretrained(str(src))
    new = WhisperTokenizer.from_pretrained(str(dst))
    strings = (
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|bn|>",
        "<|transcribe|>",
        "<|notimestamps|>",
    )
    for token in strings:
        got = new.convert_tokens_to_ids(token)
        expect = old_to_new[old.convert_tokens_to_ids(token)]
        if got != expect:
            raise SystemExit(f"tokenizer id for {token}: got {got}, expected {expect}")
    sot = new.convert_tokens_to_ids("<|startoftranscript|>")
    bn = new.convert_tokens_to_ids("<|bn|>")
    offset = sot + 1 + list(LANGUAGES).index("bn")
    if bn != offset:
        raise SystemExit(f"<|bn|> id {bn} does not match start-of-transcript offset {offset}")
    notime = new.convert_tokens_to_ids("<|notimestamps|>")
    if new.all_special_ids[-1] + 1 != notime + 1:
        raise SystemExit(
            "timestamp ids are not the block after <|notimestamps|> "
            f"(last special {new.all_special_ids[-1]}, notimestamps {notime})"
        )
    sample = "আমি বাংলায় গান গাই"
    old_ids = old.encode(sample, add_special_tokens=False)
    new_ids = new.encode(sample, add_special_tokens=False)
    expect = [old_to_new[i] for i in old_ids]
    if new_ids != expect:
        raise SystemExit("sample encode does not follow id_map")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="data/release/model")
    p.add_argument("--out", default="data/release/model-trim")
    args = p.parse_args()

    src = Path(args.model)
    dst = Path(args.out)
    if not (src / "model.safetensors").is_file():
        raise SystemExit(f"model folder not found: {src}")
    if dst.exists():
        raise SystemExit(f"refusing to overwrite existing output folder: {dst}")

    from transformers import WhisperForConditionalGeneration

    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    keep = trim_keep_ids(src / "tokenizer.json", int(config["vocab_size"]))
    old_to_new = {old: new for new, old in enumerate(keep)}
    new_to_old = {new: old for old, new in old_to_new.items()}

    model = WhisperForConditionalGeneration.from_pretrained(str(src), dtype=torch.float32)
    old_vocab = int(model.config.vocab_size)
    old_params = parameter_count(model)
    old_embed = model.model.decoder.embed_tokens.weight.detach()
    keep_index = torch.tensor(keep, dtype=torch.long)
    sliced = old_embed.index_select(0, keep_index).contiguous().clone()
    del old_embed

    dropped = {}
    remap_token_fields(model.config, old_to_new, dropped, "config")
    remap_token_fields(model.generation_config, old_to_new, dropped, "generation_config")
    model.config.vocab_size = len(keep)
    model.vocab_size = len(keep)

    new_pad = int(model.config.pad_token_id)
    d_model = int(model.config.d_model)
    new_embed = nn.Embedding(len(keep), d_model, padding_idx=new_pad)
    with torch.no_grad():
        new_embed.weight.copy_(sliced)
    del sliced
    model.model.decoder.embed_tokens = new_embed
    model.model.decoder.padding_idx = new_pad
    model.tie_weights()
    if model.proj_out.weight.data_ptr() != model.model.decoder.embed_tokens.weight.data_ptr():
        raise SystemExit("proj_out is not tied to the trimmed embedding")
    if tuple(model.proj_out.weight.shape) != (len(keep), d_model):
        raise SystemExit(f"proj_out shape {tuple(model.proj_out.weight.shape)} is not {(len(keep), d_model)}")

    try:
        model.save_pretrained(dst, safe_serialization=True)
        rewrite_tokenizer(src, dst, old_to_new)
        copy_sidecar_files(src, dst)
        id_map = {
            "old_to_new": {str(old): new for old, new in old_to_new.items()},
            "new_to_old": {str(new): old for new, old in new_to_old.items()},
        }
        atomic_write_text(dst / "id_map.json", json.dumps(id_map) + "\n")
        self_check(src, dst, old_to_new)
    except BaseException:
        if dst.exists():
            shutil.rmtree(dst)
        raise

    new_params = parameter_count(model)
    n_drop = sum(dropped.values())
    print(f"old_vocab={old_vocab} new_vocab={len(keep)}")
    print(f"old_parameters={old_params} new_parameters={new_params}")
    print(f"bytes_on_disk={folder_bytes(dst)}")
    if dropped:
        detail = ", ".join(f"{name}={count}" for name, count in sorted(dropped.items()))
        print(f"dropped_suppress_ids={n_drop} ({detail})")
    else:
        print("dropped_suppress_ids=0")


if __name__ == "__main__":
    main()
