"""Word times from a faster-whisper model, and speech spans from its Silero detector.

Used by the streaming evaluation (pipeline/stream_sim.py) and the live caption server.
Does not import torch, so the live server starts quickly.
"""

from __future__ import annotations

import numpy as np

SR = 16000
CT2_TEXT_CAP = 440  # new-token cap for the ct2 path; the HF path uses max_new_tokens 440
# repeat_guard > 0 caps new tokens at this many per second of audio (see make_asr).
REPEAT_TOKEN_RATE = 15.0


def make_asr(model, token_rate=0.0, min_leftover_s=0.0):
    """Word times from the faster-whisper model. max_length follows CT2WhisperModel.

    token_rate 0 leaves that cap unchanged. Above 0, new tokens are capped at
    min(the current cap, 24 + token_rate * seconds) with seconds limited to 30.
    ctranslate2 stops at max_length / 2 new tokens, so max_length is twice the cap.

    faster-whisper decodes again from the end of the last word, even when only a
    sliver of audio is left, and the model invents words there. Above 0,
    min_leftover_s skips that second decode when less audio than this is left.
    """

    def asr(audio, prompt):
        fw = model.m
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        if prompt:
            base = model._max_length_for_prompt(prompt)
        else:
            base = 2 * CT2_TEXT_CAP
        if token_rate > 0:
            seconds = len(samples) / SR
            current_cap = base // 2
            cap = min(current_cap, 24 + int(token_rate * min(seconds, 30.0)))
            fw.max_length = 2 * cap
        else:
            fw.max_length = base
        kwargs = dict(
            language="bn",
            task="transcribe",
            beam_size=1,
            temperature=0.0,
            without_timestamps=True,
            word_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        if prompt:
            kwargs["initial_prompt"] = prompt
        segments, _info = fw.transcribe(samples, **kwargs)
        words = []
        for seg in segments:
            for word in seg.words or []:
                text = (word.word or "").strip()
                if text:
                    words.append((float(word.start), float(word.end), text))
            # segments is lazy: stopping here also saves the extra decode
            if min_leftover_s > 0 and seg.words and len(samples) / SR - seg.words[-1].end < min_leftover_s:
                break
        return words

    return asr


def make_vad():
    """Speech spans in seconds, relative to the buffer. Silero runs on CPU.

    One call on 1 s of zeros loads the onnx session before the first timed decode.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(threshold=0.5, min_silence_duration_ms=300, speech_pad_ms=200)
    get_speech_timestamps(np.zeros(SR, dtype=np.float32), vad_options=options)

    def vad_fn(audio):
        samples = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
        stamps = get_speech_timestamps(samples, vad_options=options)
        return [(stamp["start"] / SR, stamp["end"] / SR) for stamp in stamps]

    return vad_fn
