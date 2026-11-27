"""Prompt-aware training targets. CPU, tokenizer only.

Run: PYTHONPATH=src python tests/test_prompt_targets.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("finetune11", ROOT / "pipeline" / "11_finetune.py")
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)

sys.path.insert(0, str(ROOT / "pipeline"))
from eval_context import cap_prompt  # noqa: E402


def _tokenizer():
    from transformers import WhisperTokenizerFast

    tok = WhisperTokenizerFast.from_pretrained(ROOT / "data" / "release" / "model")
    tok.set_prefix_tokens(language="bn", task="transcribe", predict_timestamps=False)
    return tok


def _stamp(rows, tok):
    for row in rows:
        row["_ids"] = tok(str(row["text"])).input_ids
    return rows


def _toy():
    """Two clips of one recording. 0007 follows 0001; the clips in between are absent."""
    return [
        {"utt_id": "train_011_0001", "text": "আমি ভাত খাই", "group": "train_011", "source": "splits_fa-train"},
        {"utt_id": "train_011_0007", "text": "তুমি জল খাও", "group": "train_011", "source": "splits_fa-train"},
    ]


def test_layout_and_label_mask():
    tok = _tokenizer()
    rows = _stamp(_toy(), tok)
    n_prompt = len(tok.prefix_tokens) - 1
    prefix = tok.convert_ids_to_tokens(tok.prefix_tokens)
    assert prefix[0] == "<|startoftranscript|>"
    assert prefix[-1] == "<|notimestamps|>"
    assert "<|bn|>" in prefix and "<|transcribe|>" in prefix

    sop = ft.startofprev_id(tok)
    assert sop != tok.unk_token_id
    ids, masks, n_pr, n_drop = ft.apply_prompts(rows, tok, 0, 1.0, 128, 42, n_prompt)
    assert n_pr == 1 and n_drop == 0
    assert ids[0] == rows[0]["_ids"] and masks[0] == n_prompt

    backend = tok.backend_tokenizer
    capped, n_tok = cap_prompt(backend, rows[0]["text"], 128)
    assert capped == rows[0]["text"] and n_tok > 0
    prev_ids = list(backend.encode(capped, add_special_tokens=False).ids)
    seq = ids[1]
    assert seq[0] == sop
    assert seq[1: 1 + len(prev_ids)] == prev_ids
    assert seq[1 + len(prev_ids):] == rows[1]["_ids"]
    assert masks[1] == len(prev_ids) + 1 + n_prompt
    assert seq[masks[1]] == tok.convert_tokens_to_ids("<|notimestamps|>")

    feats = np.zeros((2, 2), np.float32)
    batch = [(feats, seq, masks[1]), (feats, ids[0], masks[0])]
    _dec, lab = ft.collate(batch, tok.eos_token_id, n_prompt)[1:]
    prompted = lab[0]
    assert (prompted[: masks[1]] == -100).all()
    text_and_eos = seq[masks[1] + 1:]
    assert prompted[masks[1]: masks[1] + len(text_and_eos)].tolist() == text_and_eos
    assert text_and_eos[-1] == tok.eos_token_id
    assert all(t != -100 for t in text_and_eos)
    assert sop not in text_and_eos


def test_p0_matches_plain_targets():
    tok = _tokenizer()
    rows = _stamp(_toy(), tok)
    n_prompt = len(tok.prefix_tokens) - 1
    ids, masks, n_pr, n_drop = ft.apply_prompts(rows, tok, 0, 0.0, 128, 42, n_prompt)
    assert masks is None and n_pr == 0 and n_drop == 0
    assert ids == [row["_ids"] for row in rows]
    feats = np.zeros((2, 2), np.float32)
    plain = ft.collate([(feats, row["_ids"]) for row in rows], tok.eos_token_id, n_prompt)
    same = ft.collate([(feats, row["_ids"], n_prompt) for row in rows], tok.eos_token_id, n_prompt)
    assert torch_equal(plain, same)
    # Forced prefix masked, text and eos kept. This is the pre-prompt collate.
    lab = plain[2][0]
    base = rows[0]["_ids"]
    assert (lab[:n_prompt] == -100).all()
    assert lab[n_prompt: len(base) - 1].tolist() == base[n_prompt + 1:]


def test_too_long_drops_the_prompt():
    tok = _tokenizer()
    word = "আমি"
    prev = " ".join([word] * 400)
    cur = " ".join([word] * 200)
    rows = _stamp([
        {"utt_id": "train_020_0001", "text": prev, "group": "train_020", "source": "train_clean"},
        {"utt_id": "train_020_0002", "text": cur, "group": "train_020", "source": "train_clean"},
    ], tok)
    n_prompt = len(tok.prefix_tokens) - 1
    backend = tok.backend_tokenizer
    capped, _ = cap_prompt(backend, prev, 400)
    prev_ids = list(backend.encode(capped, add_special_tokens=False).ids)
    would = 1 + len(prev_ids) + len(rows[1]["_ids"])
    assert would > ft.MAX_SEQ
    ids, _masks, n_pr, n_drop = ft.apply_prompts(rows, tok, 0, 1.0, 400, 1, n_prompt)
    assert n_drop == 1 and n_pr == 0
    assert ids[0] == rows[0]["_ids"] and ids[1] == rows[1]["_ids"]


def test_other_sources_never_prompted():
    tok = _tokenizer()
    rows = _stamp([
        {"utt_id": "train_011_0001", "text": "আমি ভাত খাই", "group": "g", "source": "cv-train",
         "recording": "train_011"},
        {"utt_id": "train_011_0002", "text": "তুমি জল খাও", "group": "g", "source": "cv-train",
         "recording": "train_011"},
        {"utt_id": "kathbath_train_0001", "text": "এক", "group": "1", "source": "kathbath-train"},
        {"utt_id": "kathbath_train_0002", "text": "দুই", "group": "1", "source": "kathbath-train"},
    ], tok)
    n_prompt = len(tok.prefix_tokens) - 1
    ids, masks, n_pr, n_drop = ft.apply_prompts(rows, tok, 3, 1.0, 128, 42, n_prompt)
    assert n_pr == 0 and n_drop == 0
    assert ids == [row["_ids"] for row in rows]
    assert masks == [n_prompt] * len(rows)
    assert ft.previous_text(rows) == {}


def test_local_recording_column_and_gap():
    tok = _tokenizer()
    rows = _stamp([
        {"utt_id": "train_011_0001", "text": "প্রথম কথা", "recording": "train_011"},
        {"utt_id": "dev_011_0004", "text": "মাঝের কথা", "recording": "dev_011"},
        {"utt_id": "dev_011_0009", "text": "পরের কথা", "recording": "dev_011"},
        {"utt_id": "train_011_0008", "text": "শেষ কথা", "recording": "train_011"},
    ], tok)
    # 0002..0007 are absent. 0008 still prompts with 0001. dev_ clips are their own recording.
    assert ft.previous_text(rows) == {2: "মাঝের কথা", 3: "প্রথম কথা"}
    n_prompt = len(tok.prefix_tokens) - 1
    ids, _masks, n_pr, n_drop = ft.apply_prompts(rows, tok, 0, 1.0, 128, 5, n_prompt)
    assert n_pr == 2 and n_drop == 0
    assert ids[0] == rows[0]["_ids"] and ids[1] == rows[1]["_ids"]
    assert ids[3][0] == ft.startofprev_id(tok)
    assert ids[3][1 + len(ft._prev_ids(tok, "প্রথম কথা", 128)):] == rows[3]["_ids"]
    assert ids[2][1 + len(ft._prev_ids(tok, "মাঝের কথা", 128)):] == rows[2]["_ids"]


def test_draw_is_reproducible_and_recipe_keeps_the_arg():
    assert ft.prompt_draw(7, 2, 9, 0.0) is False
    assert ft.prompt_draw(7, 2, 9, 1.0) is True
    assert ft.prompt_draw(7, 2, 9, 0.5) == ft.prompt_draw(7, 2, 9, 0.5)
    assert "prompt_prev_prob" in ft.RECIPE and "prompt_tokens" in ft.RECIPE
    assert ft.recipe_diff({}, {"prompt_prev_prob": 0.0, "prompt_tokens": 128}, set()) == {}
    assert ft.recipe_diff({}, {"prompt_prev_prob": 0.5, "prompt_tokens": 128}, set()) == {
        "prompt_prev_prob": (None, 0.5)}
    assert ft.recipe_diff(
        {"prompt_prev_prob": 0.5, "prompt_tokens": 128},
        {"prompt_prev_prob": 0.5, "prompt_tokens": 64}, set()) == {"prompt_tokens": (128, 64)}


def torch_equal(a, b):
    import torch
    return all(torch.equal(x, y) for x, y in zip(a, b))


if __name__ == "__main__":
    test_layout_and_label_mask()
    test_p0_matches_plain_targets()
    test_too_long_drops_the_prompt()
    test_other_sources_never_prompted()
    test_local_recording_column_and_gap()
    test_draw_is_reproducible_and_recipe_keeps_the_arg()
    print("[PASS] prompt targets")
