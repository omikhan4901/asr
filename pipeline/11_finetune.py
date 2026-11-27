#!/usr/bin/env python3
"""
Fine-tune tugstugi Whisper-medium on a chunk manifest (M1, E22, matrix runs).

--method
  lora     LoRA on every attention and MLP projection of encoder and decoder
  decoder  full decoder trained, encoder frozen
  encoder  full encoder trained, decoder frozen (E22 error-locus run)
  full     everything
  distill  student = the teacher's encoder (frozen) + --student_layers of the
           teacher's decoder layers. Loss is CE on the text plus KL to the
           teacher's token distribution. --teacher defaults to --model.
           No SpecAugment: the encoder stays in eval, and the step runs it once
           under no_grad (Whisper masks features only inside a training-mode
           forward that calls the encoder itself).

Targets are the manifest text as is; the loss skips the forced prompt tokens
(<|bn|><|transcribe|><|notimestamps|>), so it covers the text and end-of-text.

--prompt_prev_prob p (default 0: the targets above, unchanged). With probability p,
a training row whose previous clip in the same recording is known is trained on
<|startofprev|> prev <|startoftranscript|><|bn|><|transcribe|><|notimestamps|> text <|endoftext|>,
and every label up to and including <|notimestamps|> is masked. The draw is
seed + epoch + row index, so a resume repeats it without stored RNG state.
Previous clip = same recording, largest 4-digit utt suffix below this one
(a missing suffix in between is fine). DL Sprint rows are source
"splits_fa-train", or "train_clean" (that is the source value in m5-300 for the
splits_fa-train set): utt_id train_<rec>_<NNNN>, recording = group. Local clip
manifests have no source column: a recording column and a train_/dev_
<rec>_<NNNN> utt_id use the same rule. Every other source is never prompted.
The prompt is the previous clip's reference text, cut with cap_prompt
(--prompt_tokens, default 128). A prompted sequence longer than 448 tokens
drops the prompt for that row. Dev evaluation stays unprompted.
bf16 autocast over fp32 weights, gradient checkpointing, SpecAugment as in the
checkpoint's config (tugstugi: mask_time_prob 0.05) for every method except distill.

Resumable: the latest state (trainable weights, optimizer, scheduler, data
position, RNG) is saved atomically every --save_every optimizer steps, at each
epoch end, when --max_minutes runs out, and on Ctrl+C (finishes the current
step first). Re-running the same command continues from it; a resume with a
different recipe is refused.

Outputs in --out_dir:
  config.json        recipe of the first run
  train_log.csv      step, epoch, loss, lr, grad_norm, s/step, peak GPU memory
                     distill also writes ce, kl and total (total is the optimized loss)
  dev_log.csv        step, dev loss, dev WER/CER (greedy, frozen normalizer)
  dev_predictions/step_<N>.jsonl   same format as results/zeroshot predictions
  checkpoint/        latest resumable state
  final/             LoRA adapter (lora) or full model, after the last step
  best/              with --keep_best: the same, from the dev check with the lowest dev WER (choose by dev, never by test)
  run_info.json

Example (10-minute smoke test):
  PYTHONPATH=src ./Scripts/python.exe pipeline/11_finetune.py --out_dir checkpoints/smoke_lora \
      --max_minutes 10 --dev_limit 64 --eval_every 40 --memory_probe
"""

import argparse
import csv
import functools
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time

if __name__ == "__mp_main__":
    # DataLoader worker on Windows (spawn re-imports this file): ignore Ctrl+C from the very start.
    # worker_init_fn runs only after the heavy imports below, and a worker killed while importing
    # left the trainer waiting forever (2026-10-10, epoch boundary of M1 LoRA).
    signal.signal(signal.SIGINT, signal.SIG_IGN)

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bangla_asr.common.audio import load_row_audio, pad_silence
from bangla_asr.common.provenance import RunRecord
from bangla_asr.common.safe_io import atomic_write_text
from bangla_asr.common.stats import corpus_rates, edit_counts
from bangla_asr.config import WhisperConfig
from bangla_asr.models.autoregressive.whisper_model import bangla_generation_config, strip_markers

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
DEFAULT_LR = {"lora": 2e-4, "decoder": 1e-5, "encoder": 1e-5, "full": 1e-5, "distill": 1e-5}
# Arguments that define the run; a resume must use the same values.
STOPPED = 3  # exit code when stopped before the last step, so runners do not mark the step done
RECIPE = ["model", "method", "train_manifest", "lr", "batch_size", "grad_accum", "epochs", "max_steps",
          "warmup_steps", "weight_decay", "max_grad_norm", "lora_r", "lora_alpha", "lora_dropout", "seed",
          "train_limit", "prompt_prev_prob", "prompt_tokens"]
# Distill-only. A higher --max_steps is a longer cap, not a new run; every field here is locked,
# including student_layers. Kept out of RECIPE so an existing lora/decoder/encoder/full resume
# still compares exactly the keys it always did.
DISTILL_RECIPE = ["teacher", "student_layers", "kl_weight", "ce_weight", "kd_temperature", "distill_kept_layers"]
# An older config.json has no prompt args. Missing keys mean these defaults, so a p=0 resume
# of a run started before prompting still matches. A different value is a different recipe.
PROMPT_DEFAULTS = {"prompt_prev_prob": 0.0, "prompt_tokens": 128}
# Whisper's decoder position table. A prompted sequence longer than this drops the prompt.
MAX_SEQ = 448
# m5-300 stores the splits_fa-train set as source "train_clean". Accept the set name too.
DL_SOURCES = frozenset({"splits_fa-train", "train_clean"})
_TRAIN_UTT = re.compile(r"^train_.+_(\d{4})$")
_LOCAL_UTT = re.compile(r"^(?:train|dev)_.+_(\d{4})$")


def _blank(value):
    if value is None:
        return True
    if isinstance(value, float) and value != value:
        return True
    return str(value).strip() == ""


def _suffix(utt_id, pattern):
    m = pattern.match(str(utt_id))
    return None if m is None else int(m.group(1))


def continuous_key(row):
    """(recording, suffix) when this row can take a previous-clip prompt, else None.

    DL Sprint: source splits_fa-train or train_clean, utt_id train_<rec>_<NNNN>, recording = group.
    No source column (local clip manifests): recording column and utt_id (train|dev)_<rec>_<NNNN>.
    Any other source is never prompted.
    """
    source = row.get("source")
    if not _blank(source):
        if str(source) not in DL_SOURCES:
            return None
        suf = _suffix(row.get("utt_id"), _TRAIN_UTT)
        if suf is None or _blank(row.get("group")):
            return None
        return str(row["group"]), suf
    suf = _suffix(row.get("utt_id"), _LOCAL_UTT)
    if suf is None or _blank(row.get("recording")):
        return None
    return str(row["recording"]), suf


def previous_text(rows):
    """Row index -> reference text of the previous clip in the same recording."""
    groups = {}
    for i, row in enumerate(rows):
        key = continuous_key(row)
        if key is None:
            continue
        rec, suf = key
        groups.setdefault(rec, []).append((suf, i))
    prev = {}
    for items in groups.values():
        items.sort()
        best_suf, best_i = None, None
        for suf, i in items:
            if best_i is not None and suf > best_suf:
                prev[i] = str(rows[best_i]["text"])
            if best_suf is None or suf > best_suf:
                best_suf, best_i = suf, i
    return prev


def prompt_draw(seed, epoch, index, prob):
    """True when this row is prompted this epoch. Derived from seed, epoch and row index."""
    if prob <= 0:
        return False
    if prob >= 1:
        return True
    return float(np.random.default_rng([int(seed), int(epoch), int(index)]).random()) < prob


def startofprev_id(tok):
    sop = tok.convert_tokens_to_ids("<|startofprev|>")
    if sop is None or sop == tok.unk_token_id:
        sys.exit("tokenizer has no <|startofprev|> token")
    return int(sop)


def _prev_ids(tok, text, n_tokens):
    """Token ids of the last whole words of `text` that fit in n_tokens. Empty if none do."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_context import cap_prompt

    backend = getattr(tok, "backend_tokenizer", tok)
    capped, n = cap_prompt(backend, str(text), n_tokens)
    if n <= 0 or not str(capped).strip():
        return []
    return list(backend.encode(capped, add_special_tokens=False).ids)


def apply_prompts(rows, tok, epoch, prob, n_tokens, seed, n_prompt):
    """Per-epoch decoder ids. prob 0 returns the stored plain targets and no per-row masks.

    Returns (ids, masks or None, n_prompted, n_dropped_for_length).
    """
    plain = [r["_ids"] for r in rows]
    if prob <= 0:
        return plain, None, 0, 0
    sop = startofprev_id(tok)
    prev = previous_text(rows)
    ids_out, masks = [], []
    n_prompted, n_drop = 0, 0
    for i, base in enumerate(plain):
        text = prev.get(i)
        if text is None or not prompt_draw(seed, epoch, i, prob):
            ids_out.append(base)
            masks.append(n_prompt)
            continue
        prev_ids = _prev_ids(tok, text, n_tokens)
        seq = [sop, *prev_ids, *base]
        if not prev_ids or len(seq) > MAX_SEQ:
            if prev_ids:
                n_drop += 1
            ids_out.append(base)
            masks.append(n_prompt)
            continue
        ids_out.append(seq)
        # Labels start at seq[1]. Mask prev tokens, <|startoftranscript|>, and the forced prefix.
        masks.append(len(prev_ids) + 1 + n_prompt)
        n_prompted += 1
    return ids_out, masks, n_prompted, n_drop


def recipe_diff(old, recipe, skip):
    """Saved values that differ. Prompt args absent from an older config match PROMPT_DEFAULTS."""
    diff = {}
    for k, new in recipe.items():
        if k in skip:
            continue
        if k not in old:
            if PROMPT_DEFAULTS.get(k) == new:
                continue
            diff[k] = (None, new)
            continue
        if old[k] != new:
            diff[k] = (old[k], new)
    return diff


class ChunkDataset(torch.utils.data.Dataset):
    """(log-mel features, token ids) per manifest row; audio sliced on the fly.

    n_masks, when set, is the per-row label mask length (prompted epochs). None keeps the
    fixed n_prompt passed to collate, which is the p = 0 path.
    """

    def __init__(self, rows, token_ids, feature_extractor, n_masks=None):
        self.rows, self.ids, self.fe, self.n_masks = rows, token_ids, feature_extractor, n_masks

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        audio = load_row_audio(self.rows[i])
        feats = self.fe(audio, sampling_rate=16000, return_tensors="np").input_features[0]
        if self.n_masks is None:
            return feats, self.ids[i]
        return feats, self.ids[i], int(self.n_masks[i])


def collate(batch, pad_id, n_prompt):
    """Decoder input = ids[:-1], labels = ids[1:] with the forced prompt tokens masked.

    A prompted row may carry its own mask length as a third item. A pair uses n_prompt.
    """
    feats = torch.from_numpy(np.stack([b[0] for b in batch]))
    L = max(len(b[1]) for b in batch) - 1
    dec = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for k, item in enumerate(batch):
        ids = item[1]
        n_mask = item[2] if len(item) > 2 else n_prompt
        t = torch.tensor(ids, dtype=torch.long)
        dec[k, : len(ids) - 1] = t[:-1]
        lab[k, : len(ids) - 1] = t[1:]
        lab[k, : n_mask] = -100
    return feats, dec, lab


def _ignore_sigint(_):
    """Workers ignore Ctrl+C (Windows sends it to every process); the main process stops cleanly."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def append_csv(path, row):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def trainable_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def save_checkpoint(out, model, opt, sched, state):
    """Write to checkpoint.tmp, then swap, so a power cut never leaves a half-written checkpoint."""
    tmp, cur, old = out / "checkpoint.tmp", out / "checkpoint", out / "checkpoint.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    with open(tmp / "state.pt", "wb") as f:  # fsync: Windows may hold the bytes in cache after the rename below
        torch.save({"model": trainable_state(model), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                            "numpy": np.random.get_state(), "python": random.getstate()}}, f)
        f.flush()
        os.fsync(f.fileno())
    atomic_write_text(tmp / "progress.json", json.dumps(state, indent=2))
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        cur.rename(old)
    tmp.rename(cur)
    shutil.rmtree(old, ignore_errors=True)


def find_checkpoint(out):
    for name in ("checkpoint", "checkpoint.old"):  # .old survives a cut between the two renames
        if (out / name / "progress.json").exists() and (out / name / "state.pt").exists():
            return out / name
    return None


def kept_decoder_layers(n_layers, k):
    """Teacher decoder indices the student keeps: linspace from the first layer to the last, rounded.

    Unique and sorted. For 24 layers: k=2 -> [0, 23], k=4 -> [0, 8, 15, 23],
    k=8 -> [0, 3, 7, 10, 13, 16, 20, 23].
    """
    if k < 1 or k > n_layers:
        sys.exit(f"--student_layers must be from 1 to {n_layers} (got {k})")
    idx = np.unique(np.linspace(0, n_layers - 1, k).round().astype(int))
    if len(idx) != k:
        sys.exit(f"--student_layers {k} does not select {k} distinct decoder layers out of {n_layers} "
                 f"(got {idx.tolist()})")
    return [int(i) for i in idx]


def _encoders_equal(student, teacher):
    a, b = student.model.encoder.state_dict(), teacher.model.encoder.state_dict()
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def distill_training_mode(student, teacher):
    """Encoder and teacher stay in eval. Distill runs the encoder itself, once, under no_grad,
    so Whisper's SpecAugment (applied only when a training-mode forward calls the encoder) does not run."""
    teacher.eval()
    student.model.decoder.train()
    student.model.encoder.eval()


def _build_distill(args, device):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    teacher_id = args.teacher or args.model
    processor = WhisperProcessor.from_pretrained(teacher_id)
    loaded = dict(torch_dtype=torch.float32, attn_implementation="sdpa")
    teacher = WhisperForConditionalGeneration.from_pretrained(teacher_id, **loaded)
    student = WhisperForConditionalGeneration.from_pretrained(teacher_id, **loaded)
    kept = kept_decoder_layers(teacher.config.decoder_layers, args.student_layers)
    wanted = getattr(args, "distill_kept_layers", None)
    if wanted is not None and list(wanted) != kept:
        sys.exit(f"distill_kept_layers {list(wanted)} does not match this teacher ({kept})")
    student.model.decoder.layers = torch.nn.ModuleList([student.model.decoder.layers[i] for i in kept])
    # Generation's KV cache has decoder_layers slots. The kept blocks are renumbered 0..k-1;
    # the teacher indices are recorded on the config, not in layer_idx.
    for new_idx, layer in enumerate(student.model.decoder.layers):
        layer.self_attn.layer_idx = new_idx
        layer.encoder_attn.layer_idx = new_idx
    student.config.decoder_layers = len(kept)
    student.config.distill_kept_layers = list(kept)
    if student.proj_out.weight.data_ptr() != student.model.decoder.embed_tokens.weight.data_ptr():
        student.proj_out.weight = student.model.decoder.embed_tokens.weight
    if not _encoders_equal(student, teacher):
        sys.exit("student encoder weights are not equal to the teacher encoder")
    teacher.model.encoder = student.model.encoder  # one frozen encoder, run once per step
    gen_config, prompt_kwargs = bangla_generation_config(WhisperConfig(model_id=teacher_id), processor, student)
    gen_config.num_beams, gen_config.do_sample = 1, False
    student.generation_config = gen_config
    student.config.use_cache = False
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in student.parameters():
        p.requires_grad = False
    for p in teacher.parameters():
        p.requires_grad = False
    for p in student.model.decoder.parameters():
        p.requires_grad = True
    student.model.decoder.embed_positions.requires_grad_(False)
    student.model.encoder.embed_positions.requires_grad_(False)
    distill_training_mode(student, teacher)
    student.to(device)
    teacher.to(device)
    args._teacher = teacher
    args.distill_kept_layers = kept
    return student, student, processor, prompt_kwargs


def distill_loss(student, teacher, feats, dec, labels, args):
    """ce_weight * CE(student, labels) + kl_weight * T^2 * KL(softmax(teacher/T) || softmax(student/T)).

    Both averages use the positions CE uses: labels of -100 (the forced prompt and padding) are out.
    """
    distill_training_mode(student, teacher)
    with torch.no_grad():
        hidden = student.model.encoder(feats).last_hidden_state
        t_logits = teacher(encoder_outputs=(hidden,), decoder_input_ids=dec).logits
    s_out = student(encoder_outputs=(hidden,), decoder_input_ids=dec, labels=labels)
    ce = s_out.loss
    temperature = args.kd_temperature
    mask = labels.ne(-100)
    # Forwards above stay in the caller's autocast. The divergence itself is fp32.
    with torch.autocast(device_type=feats.device.type, enabled=False):
        log_s = torch.log_softmax(s_out.logits.float() / temperature, dim=-1)
        t_prob = torch.softmax(t_logits.float() / temperature, dim=-1)
        kl_tok = torch.nn.functional.kl_div(log_s, t_prob, reduction="none").sum(dim=-1)
        kl = (kl_tok * mask).sum() / mask.sum().clamp(min=1)
    total = args.ce_weight * ce + args.kl_weight * (temperature ** 2) * kl
    return total, ce, kl


def build_model(args, device):
    if args.method == "distill":
        return _build_distill(args, device)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(args.model)
    base = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float32,
                                                           attn_implementation="sdpa")
    gen_config, prompt_kwargs = bangla_generation_config(WhisperConfig(model_id=args.model), processor, base)
    gen_config.num_beams, gen_config.do_sample = 1, False
    base.generation_config = gen_config
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                                                lora_dropout=args.lora_dropout, target_modules=LORA_TARGETS))
    else:
        model = base
        part = {"decoder": base.model.decoder, "encoder": base.model.encoder, "full": base}[args.method]
        for p in base.parameters():
            p.requires_grad = False
        for p in part.parameters():
            p.requires_grad = True
        # Whisper's encoder positions are a fixed sinusoid table, frozen by the library; keep them fixed.
        base.model.encoder.embed_positions.requires_grad_(False)
    return model.to(device), base, processor, prompt_kwargs


@torch.no_grad()
def evaluate(model, base, processor, prompt_kwargs, rows, args, device, step, out):
    """Greedy dev decoding as in WhisperASRModel.transcribe_batch, plus teacher-forced dev loss."""
    model.eval()
    tok = processor.tokenizer
    preds, loss_sum, n_tok = [], 0.0, 0
    for i in range(0, len(rows), args.eval_batch_size):
        batch = rows[i : i + args.eval_batch_size]
        audios = [load_row_audio(r) for r in batch]
        inp = processor([pad_silence(a, 0.2, 16000) for a in audios], sampling_rate=16000, return_tensors="pt",
                        padding=True, return_attention_mask=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            ids = model.generate(input_features=inp.input_features.to(device), attention_mask=inp.attention_mask.to(device),
                                 max_new_tokens=440, num_beams=1, do_sample=False, **prompt_kwargs)
            feats = torch.from_numpy(np.stack([processor.feature_extractor(a, sampling_rate=16000, return_tensors="np")
                                               .input_features[0] for a in audios]))
            tids = [r["_ids"] for r in batch]
            _, dec, lab = collate(list(zip(feats.numpy(), tids)), tok.eos_token_id, args._n_prompt)
            logits = model(input_features=feats.to(device), decoder_input_ids=dec.to(device)).logits.float()
        mask = lab.to(device) != -100
        lp = torch.log_softmax(logits, -1).gather(-1, lab.to(device).clamp(min=0)[..., None])[..., 0]
        loss_sum += float(-(lp * mask).sum())
        n_tok += int(mask.sum())
        for r, h in zip(batch, processor.batch_decode(ids, skip_special_tokens=True)):
            preds.append({"utt_id": r["utt_id"], "group": str(r["recording"]), "ref": str(r["text"]),
                          "hyp": strip_markers(h)})
    pdir = out / "dev_predictions"
    pdir.mkdir(exist_ok=True)
    atomic_write_text(pdir / f"step_{step}.jsonl", "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds))
    m = corpus_rates([dict(edit_counts(p["hyp"], p["ref"]), group=p["group"]) for p in preds], group_key="group")
    row = {"step": step, "dev_loss": round(loss_sum / max(1, n_tok), 4), "dev_wer": round(100 * m["wer"], 2),
           "dev_cer": round(100 * m["cer"], 2), "n_utt": len(preds), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    append_csv(out / "dev_log.csv", row)
    print(f"[dev] step {step}: loss {row['dev_loss']}  WER {row['dev_wer']}%  CER {row['dev_cer']}%  ({len(preds)} utt)")
    model.train()
    if args.method == "distill":
        distill_training_mode(model, args._teacher)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=WhisperConfig().model_id)
    p.add_argument("--method", choices=["lora", "decoder", "encoder", "full", "distill"], default="lora")
    p.add_argument("--teacher", default=None, help="distill: teacher checkpoint (default: --model)")
    p.add_argument("--student_layers", type=int, default=None,
                   help="distill: decoder layers kept from the teacher (required)")
    p.add_argument("--kl_weight", type=float, default=0.8)
    p.add_argument("--ce_weight", type=float, default=1.0)
    p.add_argument("--kd_temperature", type=float, default=2.0)
    p.add_argument("--kd_check", action="store_true",
                   help="distill: write ce/kl/total at step 0, before the first optimizer update")
    p.add_argument("--train_manifest", default="data/splits_fa/train.csv")
    p.add_argument("--dev_manifest", default="data/splits_fa/dev.csv")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_steps", type=int, default=None, help="Cap on optimizer steps (also sets the LR schedule length)")
    p.add_argument("--max_minutes", type=float, default=None, help="Stop (and save) after this many minutes of this invocation; re-run to continue")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=None, help="Default: 2e-4 for lora, 1e-5 otherwise")
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt_prev_prob", type=float, default=0.0,
                   help="Probability of training on the previous clip's text as a Whisper prompt (0 = off)")
    p.add_argument("--prompt_tokens", type=int, default=128,
                   help="Keep the last this many tokens of the previous clip (whole words)")
    p.add_argument("--train_limit", type=int, default=None, help="Use only the first N training rows (tests)")
    p.add_argument("--dev_limit", type=int, default=None, help="Random dev subset (seed 0) for evaluation; default all")
    p.add_argument("--eval_every", type=int, default=0, help="Also evaluate every N steps (always at start and each epoch end)")
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--keep_best", action="store_true",
                   help="Also keep best/: the model at the dev check (epoch ends, --eval_every) with the lowest dev WER")
    p.add_argument("--memory_probe", action="store_true",
                   help="Before training, run forward+backward on the longest-target batch and report peak memory")
    args = p.parse_args()
    args.lr = args.lr if args.lr is not None else DEFAULT_LR[args.method]
    if args.kd_check and args.method != "distill":
        sys.exit("--kd_check is only for --method distill")
    if args.method == "distill":
        if args.student_layers is None:
            sys.exit("--student_layers is required for --method distill")
        if args.teacher is None:
            args.teacher = args.model
        if args.kd_temperature <= 0:
            sys.exit("--kd_temperature must be positive")
        from transformers import WhisperConfig as HFWhisperConfig
        n_dec = HFWhisperConfig.from_pretrained(args.teacher).decoder_layers
        args.distill_kept_layers = kept_decoder_layers(n_dec, args.student_layers)
    if not 0.0 <= args.prompt_prev_prob <= 1.0:
        sys.exit("--prompt_prev_prob must be between 0 and 1")
    if args.prompt_tokens < 1:
        sys.exit("--prompt_tokens must be >= 1")
    sys.stdout.reconfigure(line_buffering=True)  # live log when redirected to a file

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recipe = {k: getattr(args, k) for k in RECIPE}
    if args.method == "distill":
        recipe.update({k: getattr(args, k) for k in DISTILL_RECIPE})
    if (out / "config.json").exists():
        old = json.loads((out / "config.json").read_text(encoding="utf-8"))
        # Distill may raise --max_steps to continue; it still sets the schedule length of a fresh run.
        # Every other field stays locked, including student_layers and the prompt args.
        skip = {"max_steps"} if args.method == "distill" else set()
        diff = recipe_diff(old, recipe, skip)
        if diff:
            sys.exit(f"{out} was started with a different recipe {diff}. Use a new --out_dir.")
    else:
        atomic_write_text(out / "config.json", json.dumps(recipe, indent=2))

    with RunRecord(out / "run_info.json", inputs=[args.train_manifest, args.dev_manifest]) as rec:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, base, processor, prompt_kwargs = build_model(args, device)
        tok = processor.tokenizer
        tok.set_prefix_tokens(language="bn", task="transcribe", predict_timestamps=False)
        args._n_prompt = len(tok.prefix_tokens) - 1  # <|bn|><|transcribe|><|notimestamps|> as labels
        max_len = base.config.max_target_positions + 1

        def load(manifest, limit=None, sample=False):
            df = pd.read_csv(manifest, encoding="utf-8-sig")
            df = df[df["text"].astype(str).str.strip() != ""]
            if limit and sample:
                df = df.sample(n=min(limit, len(df)), random_state=0)
            elif limit:
                df = df.head(limit)
            rows = df.to_dict("records")
            for r in rows:
                r["_ids"] = tok(str(r["text"])).input_ids
            kept = [r for r in rows if len(r["_ids"]) <= max_len]
            return kept, len(rows) - len(kept)

        train_rows, n_long = load(args.train_manifest, args.train_limit)
        dev_rows, _ = load(args.dev_manifest, args.dev_limit, sample=True)
        n = len(train_rows)
        bs, accum = args.batch_size, args.grad_accum
        steps_per_epoch = (n // bs) // accum
        total = steps_per_epoch * args.epochs if args.max_steps is None else min(args.max_steps, steps_per_epoch * args.epochs)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{args.method}: {n_params / 1e6:.1f}M trainable params | train {n} chunks "
              f"({n_long} dropped: target > {max_len} tokens) | dev {len(dev_rows)} | "
              f"{steps_per_epoch} steps/epoch x {args.epochs} = {total} steps, batch {bs}x{accum}, lr {args.lr}")

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        from transformers import get_linear_schedule_with_warmup
        sched = get_linear_schedule_with_warmup(opt, args.warmup_steps, total)
        state = {"step": 0, "epoch": 0, "micro": 0, "train_seconds": 0.0, "skipped_oom": 0}

        ck = find_checkpoint(out)
        if ck:
            saved = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
            res = model.load_state_dict(saved["model"], strict=False)
            if res.unexpected_keys or set(saved["model"]) != set(trainable_state(model)):
                sys.exit(f"Checkpoint {ck} does not match the model ({len(res.unexpected_keys)} unexpected keys).")
            opt.load_state_dict(saved["optimizer"])
            sched.load_state_dict(saved["scheduler"])
            torch.set_rng_state(saved["rng"]["torch"])
            if device.type == "cuda":
                torch.cuda.set_rng_state_all(saved["rng"]["cuda"])
            np.random.set_state(saved["rng"]["numpy"])
            random.setstate(saved["rng"]["python"])
            state = json.loads((ck / "progress.json").read_text(encoding="utf-8"))
            print(f"Resumed from {ck}: step {state['step']}, epoch {state['epoch']}, micro-batch {state['micro']}")

        stop = {"flag": False}

        def on_sigint(sig, frame):
            if stop["flag"]:
                raise KeyboardInterrupt
            stop["flag"] = True
            print("\nCtrl+C: finishing this step and saving (press again to quit without saving)")

        signal.signal(signal.SIGINT, on_sigint)
        model.train()
        if args.method == "distill":
            distill_training_mode(model, args._teacher)

        if args.memory_probe:
            longest = sorted(train_rows, key=lambda r: -len(r["_ids"]))[:bs]
            ds = ChunkDataset(longest, [r["_ids"] for r in longest], processor.feature_extractor)
            f, d, l = collate([ds[i] for i in range(len(ds))], tok.eos_token_id, args._n_prompt)
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(input_features=f.to(device), decoder_input_ids=d.to(device), labels=l.to(device)).loss.backward()
            opt.zero_grad(set_to_none=True)
            print(f"[memory probe] batch {bs}, longest targets ({d.shape[1]} tokens): "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
                  f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved of "
                  f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")

        if state["step"] == 0 and state["micro"] == 0 and not (out / "dev_log.csv").exists():
            evaluate(model, base, processor, prompt_kwargs, dev_rows, args, device, 0, out)

        ds = ChunkDataset(train_rows, [r["_ids"] for r in train_rows], processor.feature_extractor)
        coll = functools.partial(collate, pad_id=tok.eos_token_id, n_prompt=args._n_prompt)
        done = state["step"] >= total  # already finished: only re-check dev and re-save final/
        win = {"loss": 0.0, "n": 0, "t": time.time()}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def export(folder, info):
            """Save a scorable model like final/ (atomic: written next to it, then swapped in)."""
            tmp, old = folder.with_name(folder.name + ".tmp"), folder.with_name(folder.name + ".old")
            shutil.rmtree(tmp, ignore_errors=True)
            base.config.use_cache = True  # turned off for training only; inference needs the KV cache
            (model if args.method == "lora" else base).save_pretrained(tmp)
            base.config.use_cache = False
            processor.save_pretrained(tmp)
            atomic_write_text(tmp / "training_state.json", json.dumps(info, indent=2))
            if folder.exists():
                folder.rename(old)
            tmp.rename(folder)
            shutil.rmtree(old, ignore_errors=True)

        def keep_best(row):
            if not args.keep_best or row["step"] == 0 or row["dev_wer"] >= state.get("best_dev_wer", float("inf")):
                return
            state["best_dev_wer"], state["best_step"] = row["dev_wer"], row["step"]
            export(out / "best", {**state, "dev": row})
            print(f"[best] step {row['step']}: dev WER {row['dev_wer']}% -> {out / 'best'}")

        def save(reason):
            state["train_seconds"] = round(state["train_seconds"] + time.time() - t_mark[0], 1)
            t_mark[0] = time.time()
            save_checkpoint(out, model, opt, sched, state)
            print(f"[checkpoint] step {state['step']} saved ({reason})")

        t_mark = [time.time()]
        t_run = time.time()  # --max_minutes counts from here, per invocation
        while state["epoch"] < args.epochs and not done:
            if args.prompt_prev_prob > 0:
                epoch_ids, epoch_masks, n_pr, n_drop = apply_prompts(
                    train_rows, tok, state["epoch"], args.prompt_prev_prob, args.prompt_tokens,
                    args.seed, args._n_prompt)
                ds.ids, ds.n_masks = epoch_ids, epoch_masks
                print(f"prompt: epoch {state['epoch']} prompted {n_pr}/{n} rows, "
                      f"{n_drop} dropped (prompt+text > {MAX_SEQ})")
            perm = np.random.default_rng(args.seed + state["epoch"]).permutation(n)
            usable = steps_per_epoch * accum * bs
            order = perm[state["micro"] * bs : usable].tolist()
            loader = torch.utils.data.DataLoader(ds, batch_size=bs, sampler=order, collate_fn=coll, drop_last=True,
                                                 num_workers=args.num_workers, pin_memory=True,
                                                 worker_init_fn=_ignore_sigint if args.num_workers else None)
            for f, d, l in loader:
                try:
                    feats = f.to(device, non_blocking=True)
                    dec_ids = d.to(device, non_blocking=True)
                    lab = l.to(device, non_blocking=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        if args.method == "distill":
                            loss, ce_v, kl_v = distill_loss(model, args._teacher, feats, dec_ids, lab, args)
                        else:
                            loss = model(input_features=feats, decoder_input_ids=dec_ids, labels=lab).loss
                    if args.kd_check and args.method == "distill" and state["step"] == 0 and state["micro"] == 0:
                        pre = {"step": 0, "epoch": state["epoch"],
                               "loss": round(float(loss.detach()), 4),
                               "lr": f"{sched.get_last_lr()[0]:.3e}", "grad_norm": 0, "s_per_step": 0,
                               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0,
                               "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "ce": round(float(ce_v.detach()), 4), "kl": round(float(kl_v.detach()), 8),
                               "total": round(float(loss.detach()), 4)}
                        append_csv(out / "train_log.csv", pre)
                        print(f"step 0/{total} pre-update loss {pre['loss']} ce {pre['ce']} kl {pre['kl']}")
                    (loss / accum).backward()
                    win["loss"] += float(loss.detach())
                    win["n"] += 1
                    if args.method == "distill":
                        win["ce"] = win.get("ce", 0.0) + float(ce_v.detach())
                        win["kl"] = win.get("kl", 0.0) + float(kl_v.detach())
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    state["skipped_oom"] += 1
                    print(f"[warn] out of memory on a batch (max target {d.shape[1]} tokens); skipped")
                state["micro"] += 1
                if state["micro"] % accum:
                    continue
                gn = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["step"] += 1
                step = state["step"]
                if step % args.log_every == 0 or step == 1:
                    dt = (time.time() - win["t"]) / (args.log_every if step > 1 else 1)
                    row = {"step": step, "epoch": round(state["epoch"] + state["micro"] / (usable // bs), 3),
                           "loss": round(win["loss"] / max(1, win["n"]), 4), "lr": f"{sched.get_last_lr()[0]:.3e}",
                           "grad_norm": round(gn, 3), "s_per_step": round(dt, 2),
                           "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0,
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                    if args.method == "distill":
                        nwin = max(1, win["n"])
                        row["ce"] = round(win.get("ce", 0.0) / nwin, 4)
                        row["kl"] = round(win.get("kl", 0.0) / nwin, 8)
                        row["total"] = row["loss"]
                    append_csv(out / "train_log.csv", row)
                    eta_h = dt * (total - step) / 3600
                    line = (f"step {step}/{total} ep {row['epoch']} loss {row['loss']} lr {row['lr']} "
                            f"gn {row['grad_norm']} {row['s_per_step']} s/step peak {row['peak_gib']} GiB eta {eta_h:.1f} h")
                    if args.method == "distill":
                        line += f" ce {row['ce']} kl {row['kl']}"
                    print(line)
                    win = {"loss": 0.0, "n": 0, "t": time.time()}
                if args.eval_every and step % args.eval_every == 0 and step < total:
                    keep_best(evaluate(model, base, processor, prompt_kwargs, dev_rows, args, device, step, out))
                    win["t"] = time.time()
                over_time = args.max_minutes and (time.time() - t_run) / 60 >= args.max_minutes
                if step >= total:
                    done = True
                    break
                if stop["flag"] or over_time:
                    save("Ctrl+C" if stop["flag"] else f"--max_minutes {args.max_minutes}")
                    print("Stopped. Re-run the same command to continue.")
                    rec.extra = {"progress": state, "recipe": recipe, "stopped_early": True}
                    return STOPPED
                if step % args.save_every == 0:
                    save("periodic")
            else:
                state["epoch"] += 1
                state["micro"] = 0
                keep_best(evaluate(model, base, processor, prompt_kwargs, dev_rows, args, device, state["step"], out))
                save("epoch end")
                continue
            break

        if done:
            if (out / "dev_log.csv").exists():
                last = list(csv.DictReader((out / "dev_log.csv").open(encoding="utf-8")))[-1]
                if int(last["step"]) != state["step"]:
                    keep_best(evaluate(model, base, processor, prompt_kwargs, dev_rows, args, device, state["step"], out))
            save("finished")
            final = out / "final"
            export(final, state)
            print(f"Finished {state['step']} steps; weights in {final}"
                  + (f"; best dev WER {state['best_dev_wer']}% at step {state['best_step']} in {out / 'best'}"
                     if "best_step" in state else ""))
            rec.outputs = [out / "train_log.csv", out / "dev_log.csv"]
        rec.extra = {"progress": state, "recipe": recipe}


if __name__ == "__main__":
    sys.exit(main())
