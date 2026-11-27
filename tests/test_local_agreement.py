"""LocalAgreement-2 buffer. Run: PYTHONPATH=src python tests/test_local_agreement.py"""

from __future__ import annotations

import numpy as np

from bangla_asr.streaming.local_agreement import HypothesisBuffer, OnlineProcessor


def _texts(words):
    return [word.text for word in words]


def test_agreeing_prefix_commits_and_a_changed_word_does_not() -> None:
    buf = HypothesisBuffer()
    buf.insert([(0.0, 0.5, "আমি"), (0.5, 1.0, "বাংলা"), (1.0, 1.5, "গাই")])
    assert buf.flush() == []
    assert _texts(buf.complete()) == ["আমি", "বাংলা", "গাই"]

    buf.insert([(0.0, 0.5, "আমি"), (0.5, 1.0, "বাংলা"), (1.0, 1.4, "গান")])
    assert _texts(buf.flush()) == ["আমি", "বাংলা"]
    assert _texts(buf.complete()) == ["গান"]


def test_words_before_the_last_commit_are_ignored() -> None:
    buf = HypothesisBuffer()
    buf.insert([(0.0, 0.5, "আমি"), (0.5, 1.0, "বাংলা")])
    buf.flush()
    buf.insert([(0.0, 0.5, "আমি"), (0.5, 1.0, "বাংলা"), (1.0, 1.5, "গাই")])
    assert _texts(buf.flush()) == ["আমি", "বাংলা"]
    assert buf.last_committed_time == 1.0

    # "পুরনো" starts before last_end - 0.1 and must not block the agreeing word.
    buf.insert([(0.2, 0.8, "পুরনো"), (1.0, 1.5, "গাই"), (1.5, 2.0, "শেষ")])
    assert _texts(buf.flush()) == ["গাই"]
    assert _texts(buf.complete()) == ["শেষ"]

    # A repeated committed word just inside the 0.1 s window is not committed again.
    again = HypothesisBuffer()
    again.insert([(0.0, 1.0, "আমি")])
    again.flush()
    again.insert([(0.0, 1.0, "আমি")])
    assert _texts(again.flush()) == ["আমি"]
    again.insert([(0.95, 1.2, "আমি"), (1.2, 1.8, "বাংলা")])
    assert again.flush() == []
    assert _texts(again.complete()) == ["বাংলা"]


def test_flush_at_the_end_commits_the_tail() -> None:
    buf = HypothesisBuffer()
    buf.insert([(0.0, 0.5, "আমি"), (0.5, 1.0, "বাংলা")])
    assert buf.flush() == []
    assert _texts(buf.finish()) == ["আমি", "বাংলা"]
    assert buf.complete() == []
    assert buf.finish() == []


def test_buffer_cut_time_is_recorded_in_recording_time() -> None:
    def asr(audio, prompt):
        assert prompt is None
        n = int(round(len(audio) / 16000))
        return [(float(i), float(i + 1), f"w{i}") for i in range(n)]

    proc = OnlineProcessor(asr, chunk_s=1.0, buffer_trim_s=3.0, prompt="none", origin=10.0)
    second = np.zeros(16000, dtype=np.float32)
    for _ in range(4):
        proc.insert_audio(second)
        proc.process_iter()
    assert _texts(proc.committed) == ["w0", "w1", "w2"]
    assert proc.cuts == [13.0]
    assert _texts(proc.draft()) == ["w3"]
    assert _texts(proc.finish()) == ["w3"]


def test_committed_prompt_is_the_trimmed_tail() -> None:
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return type("Enc", (), {"ids": text.split()})()

    seen = {}

    def asr(audio, prompt):
        seen["prompt"] = prompt
        n = int(round(len(audio) / 16000))
        return [(float(i), float(i + 1), f"w{i}") for i in range(n)]

    proc = OnlineProcessor(
        asr, chunk_s=1.0, buffer_trim_s=3.0, prompt="committed", prompt_tokens=1, tokenizer=Tok(),
    )
    second = np.zeros(16000, dtype=np.float32)
    for _ in range(4):
        proc.insert_audio(second)
        proc.process_iter()
    assert proc.cuts == [3.0]
    assert seen["prompt"] is None
    proc.insert_audio(second)
    proc.process_iter()
    assert seen["prompt"] == "w2"


if __name__ == "__main__":
    test_agreeing_prefix_commits_and_a_changed_word_does_not()
    test_words_before_the_last_commit_are_ignored()
    test_flush_at_the_end_commits_the_tail()
    test_buffer_cut_time_is_recorded_in_recording_time()
    test_committed_prompt_is_the_trimmed_tail()
    print("all local-agreement tests passed")
