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
KEEP_SILENCE_S = 1.0
MIN_SPEECH_S = 0.5  # with trim_silence; the detector already adds 0.2 s on each side of speech
WordTuple = Tuple[float, float, str]


def collapse_repeats(
    words: Sequence[WordTuple], min_repeats: int, max_n: int = 4,
) -> Sequence[WordTuple]:
    """Drop back-to-back copies of a phrase of 1 to max_n words.

    Comparison is the word text after strip. The shortest phrase that repeats
    at least min_repeats times is collapsed: the first copy is kept, and the
    end of its last word moves to the end of the last copy. A partial copy
    after that run is kept. min_repeats <= 0 returns words unchanged.
    """
    if min_repeats <= 0:
        return words
    items = list(words)
    out: List[WordTuple] = []
    i = 0
    n_items = len(items)
    while i < n_items:
        chosen: Optional[Tuple[int, int]] = None
        for n in range(1, max_n + 1):
            if i + n > n_items:
                break
            phrase = [str(items[i + k][2]).strip() for k in range(n)]
            count = 1
            j = i + n
            while j + n <= n_items and all(
                str(items[j + k][2]).strip() == phrase[k] for k in range(n)
            ):
                count += 1
                j += n
            if count >= min_repeats:
                chosen = (n, j)
                break
        if chosen is None:
            start, end, text = items[i]
            out.append((float(start), float(end), text))
            i += 1
            continue
        n, j = chosen
        last_end = float(items[j - 1][1])
        for k in range(n):
            start, end, text = items[i + k]
            if k == n - 1:
                end = last_end
            out.append((float(start), float(end), text))
        i = j
    return out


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

    def commit_until(self, time: float) -> List[Word]:
        """Commit the first draft words that end at or before ``time``, without a second hypothesis."""
        fresh: List[Word] = []
        while self.buffer and self.buffer[0].end <= time:
            word = self.buffer.pop(0)
            fresh.append(word)
            self.last_committed_word = word.text
            self.last_committed_time = word.end
        self.committed_in_buffer.extend(fresh)
        return fresh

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

    ``vad_fn`` returns speech spans in seconds relative to the buffer. With it,
    silence does not call the model and keeps at most ``KEEP_SILENCE_S`` of
    audio. A pause (the buffer continuing at least ``endpoint_s`` past the last
    speech) commits the draft immediately and is stored in ``pauses``, not
    ``cuts``. ``repeat_guard`` above 0 collapses repeated phrases before
    agreement. ``trim_silence`` (with ``vad_fn``) never sends the audio after the
    last speech to the model, also in pauses shorter than ``endpoint_s``, and does
    not decode a buffer with less than ``MIN_SPEECH_S`` of speech (the rest of a
    word after a cut). ``early_s`` above 0 commits a word after one decode when at
    least this much audio has arrived after its end. All are off by default, and then commits and cuts match the
    ungated loop.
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
        vad_fn: Optional[Callable[[np.ndarray], Sequence[Tuple[float, float]]]] = None,
        endpoint_s: float = 0.5,
        repeat_guard: int = 0,
        trim_silence: bool = False,
        early_s: float = 0.0,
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
        self.vad_fn = vad_fn
        self.endpoint_s = float(endpoint_s)
        self.repeat_guard = int(repeat_guard)
        self.trim_silence = bool(trim_silence)
        self.early_s = float(early_s)
        self.audio = np.zeros(0, dtype=np.float32)
        self.offset = 0.0
        self.hyp = HypothesisBuffer()
        self.committed: List[Word] = []
        self.cuts: List[float] = []
        self.pauses: List[float] = []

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

    def _drop_audio(self, t: float) -> None:
        """Drop audio before time t and advance offset to t. No cut is recorded."""
        if t <= self.offset:
            return
        drop = int(round((t - self.offset) * SR))
        drop = max(0, min(drop, len(self.audio)))
        if drop <= 0:
            return
        self.audio = np.ascontiguousarray(self.audio[drop:])
        self.offset = t

    def _trim(self) -> None:
        duration = len(self.audio) / SR
        if duration <= self.buffer_trim_s or not self.committed:
            return
        audio_end = self.offset + duration
        cut = min(self.committed[-1].end, audio_end)
        previous = self.offset
        self._drop_audio(cut)
        if self.offset == previous:
            return
        self.hyp.pop_committed(cut)
        self.cuts.append(self.origin + cut)

    def _emit(self, audio: np.ndarray, endpoint: bool, speech_end: float) -> List[Word]:
        words = self.asr_fn(audio, self._prompt())
        if self.repeat_guard > 0:
            words = collapse_repeats(words, self.repeat_guard)
        self.hyp.insert(words, self.offset)
        fresh = list(self.hyp.flush())
        if endpoint:
            return self._end_speech(fresh, speech_end)
        if self.early_s > 0:
            fresh.extend(self.hyp.commit_until(self.offset + len(self.audio) / SR - self.early_s))
        self.committed.extend(fresh)
        self._trim()
        return fresh

    def _end_speech(self, fresh: List[Word], speech_end: float) -> List[Word]:
        """Commit the draft after ``fresh`` and drop the audio up to ``speech_end``."""
        fresh.extend(self.hyp.finish())
        self.committed.extend(fresh)
        self._drop_audio(self.offset + speech_end)
        self.hyp.committed_in_buffer = []
        self.hyp.last_committed_time = min(self.hyp.last_committed_time, self.offset)
        self.pauses.append(self.origin + self.offset)
        return fresh

    def process_iter(self) -> List[Word]:
        if self.vad_fn is None:
            return self._emit(self.audio, False, 0.0)
        spans = [(float(start), float(end)) for start, end in self.vad_fn(self.audio)]
        if not spans:
            self.hyp.buffer = []
            self.hyp.new = []
            duration = len(self.audio) / SR
            if duration > KEEP_SILENCE_S:
                self._drop_audio(self.offset + duration - KEEP_SILENCE_S)
            return []
        # Leading silence longer than 0.5 s is not speech and is not a length cut.
        if spans[0][0] > 0.5:
            lead = spans[0][0]
            self._drop_audio(self.offset + lead)
            self.hyp.pop_committed(self.offset)
            spans = [(start - lead, end - lead) for start, end in spans]
        buf_len = len(self.audio) / SR
        speech_end = min(spans[-1][1], buf_len)
        endpoint = buf_len - speech_end >= self.endpoint_s
        if self.trim_silence and sum(end - start for start, end in spans) < MIN_SPEECH_S:
            return self._end_speech([], speech_end) if endpoint else []
        if endpoint or self.trim_silence:
            n = int(round(speech_end * SR))
            n = max(0, min(n, len(self.audio)))
            audio = self.audio[:n]
        else:
            audio = self.audio
        return self._emit(audio, endpoint, speech_end)

    def draft(self) -> List[Word]:
        return self.hyp.complete()

    def finish(self) -> List[Word]:
        tail = self.hyp.finish()
        self.committed.extend(tail)
        return tail
