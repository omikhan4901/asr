"""Review fixes (2026-11-27): ct2 prompt length cap, and the live WebSocket's Origin check. Runs directly, CPU, no model."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT))


class _Enc:
    def __init__(self, n):
        self.ids = list(range(n))


class _Tok:
    """Stand-in tokenizer: one token per word."""

    def encode(self, text, add_special_tokens=False):
        return _Enc(len(text.split()))


class _FW:
    hf_tokenizer = _Tok()


def test_prompt_cap():
    from eval_zero_shot import CT2_TEXT_CAP, MAX_PROMPT_TOKENS, CT2WhisperModel

    m = CT2WhisperModel.__new__(CT2WhisperModel)
    m.m = _FW()
    for n in (1, 64, 128, MAX_PROMPT_TOKENS):
        max_length = m._max_length_for_prompt(" ".join(["w"] * n))
        new_tokens = min(max_length // 2, max_length - (n + 4))
        last_position = (n + 4) + new_tokens  # positions 0..n+4 hold the prompt and forced prefix
        assert last_position <= CT2_TEXT_CAP < 448, (n, max_length, last_position)
        assert max_length // 2 - 1 >= n, "faster-whisper would cut the prompt"
    try:
        m._max_length_for_prompt(" ".join(["w"] * 300))
    except ValueError:
        pass
    else:
        raise AssertionError("a 300-token prompt must be refused (it could run past position 447)")


def test_origin():
    from web.backend.live import origin_allowed

    for ok in (None, "", "http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000"):
        assert origin_allowed(ok), ok
    for bad in ("https://example.com", "http://127.0.0.1.evil.com", "null"):
        assert not origin_allowed(bad), bad


if __name__ == "__main__":
    test_prompt_cap()
    test_origin()
    print("[PASS] review fixes")
