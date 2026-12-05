"""LocalAgreement-2 buffer. Run: PYTHONPATH=src python tests/test_local_agreement.py"""

from __future__ import annotations

import numpy as np

from bangla_asr.streaming.local_agreement import (
    HypothesisBuffer, OnlineProcessor, Word, collapse_repeats,
)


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
    assert proc.pauses == []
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


def test_collapse_repeats_loops_partial_copy_and_short_run() -> None:
    one = [(0.0, 0.25, " আ "), (0.25, 0.5, "আ"), (0.5, 0.75, "আ"), (0.75, 1.0, "আ")]
    assert collapse_repeats(one, 3) == [(0.0, 1.0, " আ ")]

    two = [
        (0.0, 0.25, "আমি"), (0.25, 0.5, " বাংলা "),
        (0.5, 0.75, "আমি"), (0.75, 1.0, "বাংলা"),
        (1.0, 1.25, "আমি"), (1.25, 1.5, "বাংলা"),
    ]
    assert collapse_repeats(two, 3) == [(0.0, 0.25, "আমি"), (0.25, 1.5, " বাংলা ")]

    partial = two + [(1.5, 1.75, "আমি")]
    assert collapse_repeats(partial, 3) == [
        (0.0, 0.25, "আমি"), (0.25, 1.5, " বাংলা "), (1.5, 1.75, "আমি"),
    ]

    four = [(0.0, 0.25, "আ"), (0.25, 0.5, "আ"), (0.5, 0.75, "আ"), (0.75, 1.0, "আ")]
    assert collapse_repeats(four, 5) == four
    assert collapse_repeats(four, 0) is four
    assert collapse_repeats(four, -1) is four


def test_silence_skips_asr_and_keeps_at_most_one_second() -> None:
    calls = {"n": 0}

    def asr(audio, prompt):
        calls["n"] += 1
        return [(0.0, 0.2, "না")]

    def vad(audio):
        return []

    proc = OnlineProcessor(asr, chunk_s=1.0, vad_fn=vad)
    proc.hyp.buffer = ["draft"]
    proc.hyp.new = ["new"]
    chunk = np.zeros(16000, dtype=np.float32)
    for _ in range(6):
        proc.insert_audio(chunk)
        assert proc.process_iter() == []
        assert len(proc.audio) <= 16000
    assert calls["n"] == 0
    assert proc.hyp.buffer == [] and proc.hyp.new == []
    assert proc.committed == []
    assert proc.cuts == [] and proc.pauses == []
    assert len(proc.audio) == 16000
    assert proc.offset == 5.0


def test_pause_commits_after_one_decode_and_keeps_the_same_next_word() -> None:
    calls = {"n": 0}
    stage = {"endpoint": True}

    def vad(audio):
        if stage["endpoint"]:
            return [(0.0, 0.5)]
        return [(0.0, len(audio) / 16000)]

    def asr(audio, prompt):
        calls["n"] += 1
        if stage["endpoint"]:
            # End past the speech slice, so a missing cap would hide the next word.
            return [(0.0, 1.0, "হ্যালো")]
        return [(0.0, 0.25, "হ্যালো")]

    proc = OnlineProcessor(asr, chunk_s=1.0, vad_fn=vad, endpoint_s=0.5)
    proc.insert_audio(np.zeros(16000, dtype=np.float32))
    fresh = proc.process_iter()
    assert calls["n"] == 1
    assert _texts(fresh) == ["হ্যালো"]
    assert _texts(proc.committed) == ["হ্যালো"]
    assert fresh[0].end == 1.0
    assert proc.pauses == [0.5]
    assert proc.cuts == []
    assert proc.hyp.committed_in_buffer == []

    stage["endpoint"] = False
    proc.insert_audio(np.zeros(16000, dtype=np.float32))
    assert proc.process_iter() == []
    assert _texts(proc.draft()) == ["হ্যালো"]
    proc.insert_audio(np.zeros(16000, dtype=np.float32))
    fresh = proc.process_iter()
    assert _texts(fresh) == ["হ্যালো"]
    assert _texts(proc.committed) == ["হ্যালো", "হ্যালো"]


def test_leading_silence_keeps_word_times_in_recording_time() -> None:
    seen = {}

    def vad(audio):
        return [(2.0, 2.5)]

    def asr(audio, prompt):
        seen["samples"] = len(audio)
        return [(0.0, 0.25, "কথা")]

    proc = OnlineProcessor(asr, chunk_s=1.0, vad_fn=vad, endpoint_s=0.5, origin=0.0)
    proc.insert_audio(np.zeros(3 * 16000, dtype=np.float32))
    fresh = proc.process_iter()
    assert seen["samples"] == 8000
    assert _texts(fresh) == ["কথা"]
    assert (fresh[0].start, fresh[0].end) == (2.0, 2.25)
    assert proc.pauses == [2.5]
    assert proc.cuts == []
    assert proc.offset == 2.5


def test_a_loop_in_two_decodes_commits_the_word_once() -> None:
    def asr(audio, prompt):
        return [(0.0, 0.25, "আ"), (0.25, 0.5, "আ"), (0.5, 0.75, "আ"), (0.75, 1.0, "আ")]

    def run(guard):
        proc = OnlineProcessor(asr, chunk_s=1.0, repeat_guard=guard)
        chunk = np.zeros(16000, dtype=np.float32)
        proc.insert_audio(chunk)
        first = proc.process_iter()
        proc.insert_audio(chunk)
        second = proc.process_iter()
        return first, second, proc

    first, second, guarded = run(3)
    assert first == []
    assert _texts(second) == ["আ"]
    assert _texts(guarded.committed) == ["আ"]
    assert second[0].end == 1.0

    _first, plain, unguarded = run(0)
    assert _texts(plain) == ["আ", "আ", "আ", "আ"]
    assert _texts(unguarded.committed) == ["আ", "আ", "আ", "আ"]


def test_trim_silence_decodes_only_up_to_the_last_speech() -> None:
    lengths = []

    def asr(audio, prompt):
        lengths.append(round(len(audio) / 16000, 2))
        return [(0.0, 0.5, "ka"), (0.5, 1.0, "kha")]

    def vad(audio):
        return [(0.0, 1.2)] if np.any(audio) else []

    proc = OnlineProcessor(asr, chunk_s=1.0, vad_fn=vad, endpoint_s=1.5, trim_silence=True)
    for value in (1, 0, 0, 0, 0):
        proc.insert_audio(np.full(16000, value, dtype=np.float32))
        proc.process_iter()
    assert max(lengths) == 1.2
    assert _texts(proc.committed) == ["ka", "kha"]
    assert proc.draft() == []


def test_trim_silence_does_not_decode_the_rest_of_a_word() -> None:
    def asr(audio, prompt):
        raise AssertionError("a sliver of speech was decoded")

    proc = OnlineProcessor(asr, chunk_s=1.0, vad_fn=lambda a: [(0.0, 0.26)], endpoint_s=1.5, trim_silence=True)
    proc.hyp.buffer = [Word(0.0, 0.2, "ar")]  # seen once in the longer buffer before the cut
    for expected in ([], ["ar"]):
        proc.insert_audio(np.zeros(16000, dtype=np.float32))
        proc.process_iter()
        assert _texts(proc.committed) == expected
    assert proc.pauses == [0.26]


def test_early_commits_a_word_with_enough_audio_after_it() -> None:
    def asr(audio, prompt):
        return [(0.0, 0.4, "ka"), (0.5, 0.9, "kha")] if len(audio) <= 16000 else [(0.0, 0.4, "ga"), (0.5, 0.9, "gha")]

    proc = OnlineProcessor(asr, chunk_s=1.0, early_s=0.5)
    proc.insert_audio(np.zeros(16000, dtype=np.float32))
    assert _texts(proc.process_iter()) == ["ka"]  # 0.6 s of audio after it
    assert _texts(proc.draft()) == ["kha"]  # only 0.1 s
    proc.insert_audio(np.zeros(16000, dtype=np.float32))
    assert _texts(proc.process_iter()) == ["gha"]  # "ka" stays as it is, the draft may still change
    assert _texts(proc.committed) == ["ka", "gha"]


def test_defaults_keep_the_same_commits_and_cuts() -> None:
    def asr(audio, prompt):
        assert prompt is None
        n = int(round(len(audio) / 16000))
        return [(float(i), float(i + 1), f"w{i}") for i in range(n)]

    proc = OnlineProcessor(
        asr, chunk_s=1.0, buffer_trim_s=3.0, prompt="none", origin=10.0,
        vad_fn=None, endpoint_s=0.5, repeat_guard=0,
    )
    second = np.zeros(16000, dtype=np.float32)
    for _ in range(4):
        proc.insert_audio(second)
        proc.process_iter()
    assert _texts(proc.committed) == ["w0", "w1", "w2"]
    assert proc.cuts == [13.0]
    assert proc.pauses == []
    assert _texts(proc.draft()) == ["w3"]


if __name__ == "__main__":
    test_agreeing_prefix_commits_and_a_changed_word_does_not()
    test_words_before_the_last_commit_are_ignored()
    test_flush_at_the_end_commits_the_tail()
    test_buffer_cut_time_is_recorded_in_recording_time()
    test_committed_prompt_is_the_trimmed_tail()
    test_collapse_repeats_loops_partial_copy_and_short_run()
    test_silence_skips_asr_and_keeps_at_most_one_second()
    test_pause_commits_after_one_decode_and_keeps_the_same_next_word()
    test_leading_silence_keeps_word_times_in_recording_time()
    test_a_loop_in_two_decodes_commits_the_word_once()
    test_trim_silence_decodes_only_up_to_the_last_speech()
    test_trim_silence_does_not_decode_the_rest_of_a_word()
    test_early_commits_a_word_with_enough_audio_after_it()
    test_defaults_keep_the_same_commits_and_cuts()
    print("all local-agreement tests passed")
