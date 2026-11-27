"""
LocalAgreement-2 for a live transcript (Macháček, Dabre and Bojar 2023).

Re-implements the whisper_streaming HypothesisBuffer / OnlineASRProcessor
rules used here. No model import: the caller passes an ``asr_fn(audio, prompt)``
that returns ``(start, end, text)`` word times relative to ``audio``.
"""

from __future__ import annotations

from typing import Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

SR = 16000
WordTuple = Tuple[float, float, str]


class Word(NamedTuple):
    start: float
    end: float
    text: str


def _cap_prompt(tokenizer, text: str, n_tokens: int):
    """cap_prompt from pipeline/eval_context.py. Imported lazily so tests that
    never prompt do not load the evaluation script."""
    import sys
    from pathlib import Path

    pipe = str(Path(__file__).resolve().parents[3] / "pipeline")
    if pipe not in sys.path:
        sys.path.insert(0, pipe)
    from eval_context import cap_prompt

    return cap_prompt(tokenizer, text, n_tokens)


class HypothesisBuffer:
    """Two hypotheses. The agreeing prefix is committed; the tail is the draft.

    ``insert`` keeps only words that start after the last committed end minus
    0.1 s, then drops a 1-to-5-gram prefix that repeats words already committed
    in this audio buffer. ``flush`` commits the longest common prefix of the
    previous hypothesis and the new one. ``complete`` is the uncommitted tail.
    ``finish`` commits that tail when the audio ends.
    """

    def __init__(self) -> None:
        self.committed_in_buffer: List[Word] = []
        self.buffer: List[Word] = []
        self.new: List[Word] = []
        self.last_committed_time = 0.0
        self.last_committed_word: Optional[str] = None

    def insert(self, words: Sequence[WordTuple], offset: float = 0.0) -> None:
        shifted: List[Word] = []
        for start, end, text in words:
            token = str(text).strip()
            if not token:
                continue
            shifted.append(Word(float(start) + offset, float(end) + offset, token))
        threshold = self.last_committed_time - 0.1
        self.new = [word for word in shifted if word.start > threshold]
        self._drop_repeated_prefix()

    def _drop_repeated_prefix(self) -> None:
        if not self.new or not self.committed_in_buffer:
            return
        if abs(self.new[0].start - self.last_committed_time) >= 1:
            return
        committed = self.committed_in_buffer
        limit = min(len(committed), len(self.new), 5)
        for n in range(1, limit + 1):
            tail = " ".join(word.text for word in committed[-n:])
            head = " ".join(word.text for word in self.new[:n])
            if tail == head:
                del self.new[:n]
                break

    def flush(self) -> List[Word]:
        commit: List[Word] = []
        while self.new:
            if not self.buffer:
                break
            if self.new[0].text != self.buffer[0].text:
                break
            word = self.new.pop(0)
            self.buffer.pop(0)
            commit.append(word)
            self.last_committed_word = word.text
            self.last_committed_time = word.end
        self.buffer = self.new
        self.new = []
        self.committed_in_buffer.extend(commit)
        return commit

    def pop_committed(self, time: float) -> None:
        while self.committed_in_buffer and self.committed_in_buffer[0].end <= time:
            self.committed_in_buffer.pop(0)

    def complete(self) -> List[Word]:
        return list(self.buffer)

    def finish(self) -> List[Word]:
        tail = list(self.buffer)
        self.buffer = []
        self.new = []
        for word in tail:
            self.last_committed_word = word.text
            self.last_committed_time = word.end
        self.committed_in_buffer.extend(tail)
        return tail


class OnlineProcessor:
    """Feed audio with ``insert_audio``, then ``process_iter`` for new commits.

    When the buffer is longer than ``buffer_trim_s``, it is cut at the end of
    the last committed word. Each cut is kept in ``cuts`` in recording time
    (stream time plus ``origin``). ``prompt="committed"`` passes the committed
    words already trimmed out of the buffer, cut on whole words to
    ``prompt_tokens`` by ``cap_prompt``.
    """

    def __init__(
        self,
        asr_fn: Callable[[np.ndarray, Optional[str]], Sequence[WordTuple]],
        chunk_s: float,
        buffer_trim_s: float = 15.0,
        prompt: str = "none",
        prompt_tokens: int = 128,
        tokenizer=None,
        origin: float = 0.0,
    ) -> None:
        if prompt not in ("none", "committed"):
            raise ValueError("prompt must be 'none' or 'committed'")
        if prompt == "committed" and tokenizer is None:
            raise ValueError("prompt='committed' needs the v1.0 tokenizer")
        if chunk_s <= 0:
            raise ValueError("chunk_s must be > 0")
        if buffer_trim_s <= 0:
            raise ValueError("buffer_trim_s must be > 0")
        self.asr_fn = asr_fn
        self.chunk_s = float(chunk_s)
        self.buffer_trim_s = float(buffer_trim_s)
        self.prompt_mode = prompt
        self.prompt_tokens = int(prompt_tokens)
        self.tokenizer = tokenizer
        self.origin = float(origin)
        self.audio = np.zeros(0, dtype=np.float32)
        self.offset = 0.0
        self.hyp = HypothesisBuffer()
        self.committed: List[Word] = []
        self.cuts: List[float] = []

    def insert_audio(self, chunk: np.ndarray) -> None:
        chunk = np.ascontiguousarray(np.asarray(chunk, dtype=np.float32).reshape(-1))
        if chunk.size == 0:
            return
        self.audio = chunk if self.audio.size == 0 else np.concatenate([self.audio, chunk])

    def _prompt(self) -> Optional[str]:
        # Words still inside the audio buffer are decoded again. The prompt is only
        # the committed words whose audio has been trimmed off (end <= offset),
        # then the last prompt_tokens of that text (cap_prompt).
        if self.prompt_mode != "committed" or not self.committed:
            return None
        scrolled = [word.text for word in self.committed if word.end <= self.offset + 1e-4]
        text = " ".join(scrolled).strip()
        if not text:
            return None
        kept, _n = _cap_prompt(self.tokenizer, text, self.prompt_tokens)
        return kept or None

    def _trim(self) -> None:
        duration = len(self.audio) / SR
        if duration <= self.buffer_trim_s or not self.committed:
            return
        audio_end = self.offset + duration
        cut = min(self.committed[-1].end, audio_end)
        if cut <= self.offset:
            return
        drop = int(round((cut - self.offset) * SR))
        drop = max(0, min(drop, len(self.audio)))
        if drop <= 0:
            return
        self.audio = np.ascontiguousarray(self.audio[drop:])
        self.offset = cut
        self.hyp.pop_committed(cut)
        self.cuts.append(self.origin + cut)

    def process_iter(self) -> List[Word]:
        words = self.asr_fn(self.audio, self._prompt())
        self.hyp.insert(words, self.offset)
        fresh = self.hyp.flush()
        self.committed.extend(fresh)
        self._trim()
        return fresh

    def draft(self) -> List[Word]:
        return self.hyp.complete()

    def finish(self) -> List[Word]:
        tail = self.hyp.finish()
        self.committed.extend(tail)
        return tail
