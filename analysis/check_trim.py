#!/usr/bin/env python3
"""
Equivalence checks for the trimmed v1.0 vocabulary. No GPU.

1. Every train_clean and dev text: new ids == id_map[old ids], and the two decodes match.
2. Special-token strings and the timestamp block agree across config, generation_config,
   the tokenizer, and id_map.
3. Embedding row j equals the old row keep[j], exactly. Every other parameter is bit-identical.
4. --clip N (default off): greedy CPU decode of the first N local dev clips through
   pipeline/eval_zero_shot.py build(), plus the max abs final-step logit gap on the kept ids.

Example:
  PYTHONPATH=src .venv/Scripts/python.exe -X utf8 analysis/check_trim.py
  PYTHONPATH=src .venv/Scripts/python.exe -X utf8 analysis/check_trim.py --clip 1
"""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from analysis.tokens_per_word import DEV_CSV, TRAIN_CSV, read_text_column  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text  # noqa: E402

OLD_DIR = REPO / "data" / "release" / "model"
NEW_DIR = REPO / "data" / "release" / "model-trim"
CLIP_CSV = REPO / "data" / "local_clips" / "splits_fa-dev.csv"
OUT_JSON = REPO / "results" / "speed" / "check_trim.json"
TOKEN_ID_FIELDS = (
    "decoder_start_token_id",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "no_timestamps_token_id",
)
SUPPRESS_FIELDS = ("suppress_tokens", "begin_suppress_tokens")
SPECIALS = (
    "<|startoftranscript|>",
    "<|bn|>",
    "<|transcribe|>",
    "<|notimestamps|>",
    "<|endoftext|>",
)
EMBED_KEYS = ("model.decoder.embed_tokens.weight", "proj_out.weight")


def load_id_map(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    old_to_new = {int(k): int(v) for k, v in data["old_to_new"].items()}
    new_to_old = {int(k): int(v) for k, v in data["new_to_old"].items()}
    return old_to_new, new_to_old


def check_roundtrip(old_tok, new_tok, old_to_new, texts, label, errors):
    mismatches = 0
    first = None
    for text in texts:
        old_ids = old_tok.encode(text, add_special_tokens=False)
        new_ids = new_tok.encode(text, add_special_tokens=False)
        try:
            expect = [old_to_new[i] for i in old_ids]
        except KeyError as exc:
            mismatches += 1
            if first is None:
                first = f"{label}: old id {exc.args[0]} is not in id_map"
            continue
        if new_ids != expect:
            mismatches += 1
            if first is None:
                first = f"{label}: ids differ (old {old_ids[:12]} new {new_ids[:12]})"
            continue
        if old_tok.decode(old_ids) != new_tok.decode(new_ids):
            mismatches += 1
            if first is None:
                first = f"{label}: decode differs for {text[:40]!r}"
    if mismatches:
        errors.append(f"{label}: {mismatches} mismatches. {first}")
    return {"rows": len(texts), "mismatches": mismatches}


def mapped_suppress(values, old_to_new):
    if values is None:
        return None
    return [old_to_new[int(i)] for i in values if int(i) in old_to_new]


def check_saved_configs(old_dir, new_dir, old_to_new, errors):
    report = {}
    for name in ("config.json", "generation_config.json"):
        old = json.loads((old_dir / name).read_text(encoding="utf-8"))
        new = json.loads((new_dir / name).read_text(encoding="utf-8"))
        for field in TOKEN_ID_FIELDS:
            if field not in old and field not in new:
                continue
            if field not in old or field not in new:
                errors.append(f"{name} {field} is missing on one side")
                continue
            if old[field] is None and new[field] is None:
                continue
            expect = old_to_new[int(old[field])]
            if int(new[field]) != expect:
                errors.append(f"{name} {field}: {new[field]} != id_map[{old[field]}] ({expect})")
        for field in ("lang_to_id", "task_to_id"):
            if field not in old and field not in new:
                continue
            old_map = old.get(field) or {}
            new_map = new.get(field) or {}
            if set(old_map) != set(new_map):
                errors.append(f"{name} {field} keys differ")
                continue
            for key, old_id in old_map.items():
                expect = old_to_new[int(old_id)]
                if int(new_map[key]) != expect:
                    errors.append(f"{name} {field}[{key}]: {new_map[key]} != {expect}")
        if old.get("forced_decoder_ids") or new.get("forced_decoder_ids"):
            old_forced = old.get("forced_decoder_ids") or []
            new_forced = new.get("forced_decoder_ids") or []
            expect = [[pos, old_to_new[int(tid)]] for pos, tid in old_forced]
            if new_forced != expect:
                errors.append(f"{name} forced_decoder_ids was not remapped")
        for field in SUPPRESS_FIELDS:
            if field not in old and field not in new:
                continue
            expect = mapped_suppress(old.get(field), old_to_new)
            got = new.get(field)
            if expect is None and got is None:
                continue
            if list(got or []) != list(expect or []):
                errors.append(f"{name} {field}: {got} != {expect}")
        if "alignment_heads" in old or "alignment_heads" in new:
            if old.get("alignment_heads") != new.get("alignment_heads"):
                errors.append(f"{name} alignment_heads changed")
        report[name] = "checked"
    if "vocab_size" in json.loads((new_dir / "config.json").read_text(encoding="utf-8")):
        new_vocab = json.loads((new_dir / "config.json").read_text(encoding="utf-8"))["vocab_size"]
        if int(new_vocab) != len(old_to_new):
            errors.append(f"config.vocab_size {new_vocab} != {len(old_to_new)}")
    return report


def check_special_strings(old_tok, new_tok, old_cfg, new_cfg, old_to_new, errors):
    checked = []
    for token in SPECIALS:
        old_id = int(old_tok.convert_tokens_to_ids(token))
        new_id = int(new_tok.convert_tokens_to_ids(token))
        expect = old_to_new[old_id]
        if new_id != expect:
            errors.append(f"tokenizer {token}: {new_id} != id_map[{old_id}] ({expect})")
        checked.append({"token": token, "old": old_id, "new": new_id})

    def cfg_id(cfg, field):
        if field not in cfg or cfg[field] is None:
            return None
        return int(cfg[field])

    expectations = {
        "<|endoftext|>": ("eos_token_id", "bos_token_id", "pad_token_id"),
        "<|startoftranscript|>": ("decoder_start_token_id",),
        "<|notimestamps|>": ("no_timestamps_token_id",),
    }
    for token, fields in expectations.items():
        new_id = int(new_tok.convert_tokens_to_ids(token))
        for cfg_name, cfg in (("config", old_cfg),):
            pass
        for field in fields:
            for label, cfg in (("config", new_cfg["config"]), ("generation_config", new_cfg["generation"])):
                if field not in cfg or cfg[field] is None:
                    if field == "no_timestamps_token_id" and label == "config":
                        continue
                    if field in ("bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id"):
                        errors.append(f"{label} is missing {field}")
                    continue
                if int(cfg[field]) != new_id:
                    errors.append(f"{label}.{field} {cfg[field]} != tokenizer {token} id {new_id}")

    gen = new_cfg["generation"]
    old_gen = old_cfg["generation"]
    bn = int(new_tok.convert_tokens_to_ids("<|bn|>"))
    if int(gen["lang_to_id"]["<|bn|>"]) != bn:
        errors.append(f"generation_config lang <|bn|> {gen['lang_to_id']['<|bn|>']} != tokenizer {bn}")
    transcribe = int(new_tok.convert_tokens_to_ids("<|transcribe|>"))
    if int(gen["task_to_id"]["transcribe"]) != transcribe:
        errors.append(
            f"generation_config task transcribe {gen['task_to_id']['transcribe']} != tokenizer {transcribe}"
        )

    old_notime = int(old_tok.convert_tokens_to_ids("<|notimestamps|>"))
    new_notime = int(new_tok.convert_tokens_to_ids("<|notimestamps|>"))
    n_timestamps = int(old_cfg["config"]["vocab_size"]) - old_notime - 1
    if new_tok.all_special_ids[-1] != new_notime:
        errors.append(
            f"tokenizer last special id is {new_tok.all_special_ids[-1]}, expected <|notimestamps|> {new_notime}"
        )
    for step in range(n_timestamps):
        old_id = old_notime + 1 + step
        new_id = new_notime + 1 + step
        if old_to_new.get(old_id) != new_id:
            errors.append(f"timestamp {step}: id_map[{old_id}] = {old_to_new.get(old_id)} != {new_id}")
            break
    if int(old_gen["no_timestamps_token_id"]) + 1 != old_notime + 1:
        errors.append("old generation_config timestamp block does not start at <|notimestamps|> + 1")
    if int(gen["no_timestamps_token_id"]) + 1 != new_notime + 1:
        errors.append("new generation_config timestamp block does not start at <|notimestamps|> + 1")
    checked.append({"token": "timestamps", "count": n_timestamps, "new_begin": new_notime + 1})
    return checked


def proj_out_tied_on_load(new_dir, saved_embed, errors):
    """v1.0 stores proj_out by tying it. save_pretrained then omits that alias."""
    if saved_embed is None:
        errors.append("cannot check proj_out tie without the saved embedding")
        return False
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(str(new_dir), dtype=torch.float32)
    embed = model.model.decoder.embed_tokens.weight
    proj = model.proj_out.weight
    ok = True
    if proj.data_ptr() != embed.data_ptr():
        errors.append("loaded proj_out is not tied to the embedding")
        ok = False
    if tuple(proj.shape) != tuple(saved_embed.shape) or not torch.equal(proj.detach().cpu(), saved_embed):
        errors.append("loaded proj_out is not the kept embedding rows")
        ok = False
    del model
    return ok


def check_weights(old_dir, new_dir, new_to_old, errors):
    from safetensors.torch import load_file

    old = load_file(str(old_dir / "model.safetensors"))
    new = load_file(str(new_dir / "model.safetensors"))
    keep = [new_to_old[j] for j in range(len(new_to_old))]
    keep_index = torch.tensor(keep, dtype=torch.long)
    embed_key = EMBED_KEYS[0]
    proj_key = EMBED_KEYS[1]
    embed_ok = True
    saved_embed = None
    if embed_key not in old or embed_key not in new:
        errors.append(f"missing weight {embed_key}")
        embed_ok = False
    else:
        expected = old[embed_key].index_select(0, keep_index)
        if not torch.equal(new[embed_key], expected):
            errors.append(f"{embed_key} is not the kept rows of the original")
            embed_ok = False
        saved_embed = new[embed_key].detach().clone()
    proj_in_file = proj_key in old or proj_key in new
    if proj_in_file:
        if proj_key not in old or proj_key not in new:
            errors.append(f"{proj_key} is stored on only one side")
            embed_ok = False
        else:
            expected = old[proj_key].index_select(0, keep_index)
            if not torch.equal(new[proj_key], expected):
                errors.append(f"{proj_key} is not the kept rows of the original")
                embed_ok = False
            if saved_embed is not None and not torch.equal(new[proj_key], saved_embed):
                errors.append("proj_out is not equal to the embedding in the saved file")
                embed_ok = False
    other_ok = True
    skip = {embed_key, proj_key}
    old_keys = set(old) - skip
    new_keys = set(new) - skip
    if old_keys != new_keys:
        errors.append(f"parameter names differ: {sorted(old_keys ^ new_keys)[:8]}")
        other_ok = False
    for key in sorted(old_keys & new_keys):
        if not torch.equal(old[key], new[key]):
            errors.append(f"{key} is not bit-identical")
            other_ok = False
            break
    del old, new
    tied_on_load = None
    if not proj_in_file:
        tied_on_load = proj_out_tied_on_load(new_dir, saved_embed, errors)
        if not tied_on_load:
            embed_ok = False
    return {
        "embedding_exact": embed_ok,
        "other_parameters_exact": other_ok,
        "proj_out_in_file": proj_in_file,
        "proj_out_tied_on_load": tied_on_load,
    }


def transcribe_and_logits(model_dir, audio):
    from pipeline.eval_zero_shot import build

    wrapper, _family = build(str(model_dir), "whisper", torch.device("cpu"))
    captured = {}
    generate = wrapper.m.model.generate

    def wrapped(*args, **kwargs):
        kwargs["output_scores"] = True
        kwargs["return_dict_in_generate"] = True
        out = generate(*args, **kwargs)
        captured["logits"] = out.scores[-1][0].detach().float().cpu()
        return out.sequences

    wrapper.m.model.generate = wrapped
    text = wrapper.transcribe([audio])[0]
    if "logits" not in captured:
        raise SystemExit("generate() was not called by the harness transcribe path")
    logits = captured["logits"]
    del wrapper, generate, captured
    return text, logits


def check_clips(n, new_to_old, errors):
    import pandas as pd
    from bangla_asr.common.audio import load_row_audio

    df = pd.read_csv(CLIP_CSV, encoding="utf-8-sig")
    if n > len(df):
        raise SystemExit(f"--clip {n} but {CLIP_CSV.name} has {len(df)} rows")
    rows = []
    for i in range(n):
        audio = load_row_audio(df.iloc[i].to_dict())
        old_text, old_logits = transcribe_and_logits(OLD_DIR, audio)
        new_text, new_logits = transcribe_and_logits(NEW_DIR, audio)
        identical = old_text == new_text
        keep = [new_to_old[j] for j in range(new_logits.shape[0])]
        if old_logits.shape[0] <= max(keep):
            errors.append(f"clip {i}: old logits do not cover the kept ids")
            diff = None
        else:
            diff = float((old_logits[keep] - new_logits).abs().max())
        if not identical:
            errors.append(f"clip {i}: decoded text differs")
        rows.append({
            "utt_id": str(df.iloc[i]["utt_id"]),
            "texts_identical": identical,
            "max_abs_logit_diff": diff,
            "old_text": old_text,
            "new_text": new_text,
        })
        print(f"clip {i} identical={identical} max_abs_logit_diff={diff}")
        print(f"  old: {old_text}")
        print(f"  new: {new_text}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", type=int, default=None, help="greedy CPU clips (default off)")
    args = p.parse_args()
    if not (NEW_DIR / "id_map.json").is_file():
        raise SystemExit(f"trimmed model not found: {NEW_DIR}")

    from transformers import WhisperTokenizer

    old_to_new, new_to_old = load_id_map(NEW_DIR / "id_map.json")
    errors = []
    old_tok = WhisperTokenizer.from_pretrained(str(OLD_DIR))
    new_tok = WhisperTokenizer.from_pretrained(str(NEW_DIR))
    roundtrip = {
        "train_clean": check_roundtrip(old_tok, new_tok, old_to_new, read_text_column(TRAIN_CSV), "train_clean", errors),
        "dev": check_roundtrip(old_tok, new_tok, old_to_new, read_text_column(DEV_CSV), "dev", errors),
    }
    configs = check_saved_configs(OLD_DIR, NEW_DIR, old_to_new, errors)
    saved = {
        "config": json.loads((NEW_DIR / "config.json").read_text(encoding="utf-8")),
        "generation": json.loads((NEW_DIR / "generation_config.json").read_text(encoding="utf-8")),
    }
    old_saved = {
        "config": json.loads((OLD_DIR / "config.json").read_text(encoding="utf-8")),
        "generation": json.loads((OLD_DIR / "generation_config.json").read_text(encoding="utf-8")),
    }
    specials = check_special_strings(old_tok, new_tok, old_saved, saved, old_to_new, errors)
    del old_tok, new_tok
    weights = check_weights(OLD_DIR, NEW_DIR, new_to_old, errors)
    clips = None
    if args.clip:
        clips = check_clips(args.clip, new_to_old, errors)

    payload = {
        "tokenizer_roundtrip": roundtrip,
        "configs": configs,
        "specials": specials,
        "weights": weights,
        "clips": clips,
        "ok": not errors,
        "errors": errors,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUT_JSON, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    if errors:
        for err in errors:
            print(err)
        raise SystemExit(1)
    print("pass")
    print(f"roundtrip train_clean={roundtrip['train_clean']['rows']} dev={roundtrip['dev']['rows']}")
    print(f"weights embedding_exact={weights['embedding_exact']} other_parameters_exact={weights['other_parameters_exact']}")


if __name__ == "__main__":
    main()
