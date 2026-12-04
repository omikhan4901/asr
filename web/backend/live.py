"""
Live captions for one microphone WebSocket.

The browser sends little-endian float32 PCM, mono, 16 kHz, in binary frames.
A text frame ``{"type":"stop"}`` ends the session. Decoding runs on one worker
thread so the socket keeps reading. The model is loaded once per process.

If more than 3 seconds of audio is waiting, and that is more than one chunk,
the backlog is dropped and only the latest chunk is transcribed. The client
is told with ``{"type":"lagging"}`` before that decode starts.

The public server (live_app.py) sets limits with environment variables:
``ASR_LIVE_MAX_S`` ends a session after that many seconds, ``ASR_LIVE_MAX_SESSIONS``
refuses more people at once, ``ASR_LIVE_ORIGINS`` lists the page hosts allowed
besides this machine. A refused session gets ``{"type":"error","code":...}``.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
from fastapi import WebSocket

from bangla_asr.streaming.local_agreement import OnlineProcessor
from bangla_asr.streaming.whisper_words import REPEAT_TOKEN_RATE, make_asr, make_vad

SR = 16000
LAG_S = 3.0
DEFAULT_CHUNK_S = 1.0
# A phrase said this many times in a row is cut to one, and new tokens are capped (PROGRESS 140).
REPEAT_GUARD = 5
# Whisper invents words over silence, so only audio up to the last speech is decoded.
# A pause this long ends the sentence and empties the buffer (PROGRESS 142).
PAUSE_S = 1.5
# Audio shorter than this after the last word is not decoded a second time (see make_asr).
MIN_LEFTOVER_S = 1.0
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL = PROJECT_ROOT / "checkpoints" / "modal" / "distill_k4-ct2"
_FALLBACK_MODEL = PROJECT_ROOT / "data" / "release" / "model-ct2"

_active = 0  # sessions being served (changed on the event loop only)
_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_executor: Optional[ThreadPoolExecutor] = None
_asr_fn: Optional[Callable] = None
_vad_fn: Optional[Callable] = None
_loaded = False
_model_path: Optional[str] = None
_device: Optional[str] = None
_compute: Optional[str] = None


def resolve_model_path() -> Path:
    """``ASR_LIVE_MODEL`` if set, else the distilled student, else v1.0."""
    override = os.environ.get("ASR_LIVE_MODEL")
    if override:
        return Path(override)
    if _DEFAULT_MODEL.is_dir():
        return _DEFAULT_MODEL
    return _FALLBACK_MODEL


def chunk_seconds() -> float:
    raw = os.environ.get("ASR_LIVE_CHUNK_S", str(DEFAULT_CHUNK_S))
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_CHUNK_S
    if value <= 0:
        return DEFAULT_CHUNK_S
    return value


def choose_device() -> tuple[str, str]:
    """float16 on CUDA, int8 on CPU. ``CUDA_VISIBLE_DEVICES=-1`` stays on CPU."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"-1", ""}:
        try:
            import torch  # on Windows this also makes the CUDA libraries visible to ctranslate2

            cuda = torch.cuda.is_available()
        except ImportError:  # the public server has no torch, to start faster
            import ctranslate2

            cuda = ctranslate2.get_cuda_device_count() > 0
        if cuda:
            return "cuda", "float16"
    return "cpu", "int8"


def live_health() -> dict:
    device, compute = choose_device()
    return {
        "live_model": _model_path or str(resolve_model_path()),
        "live_device": _device or device,
        "live_compute_type": _compute or compute,
        "live_loaded": _loaded,
    }


def _executor_pool() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-asr")
    return _executor


def get_asr_fn() -> Callable:
    """The shared faster-whisper word-time function. Loaded once, off the event loop."""
    global _asr_fn, _vad_fn, _loaded, _model_path, _device, _compute
    if _asr_fn is not None:
        return _asr_fn
    with _load_lock:
        if _asr_fn is not None:
            return _asr_fn
        path = resolve_model_path()
        if not path.is_dir():
            raise FileNotFoundError(f"live model folder is missing: {path}")
        device, compute = choose_device()
        from faster_whisper import WhisperModel

        model = SimpleNamespace(m=WhisperModel(str(path), device=device, compute_type=compute))
        raw = make_asr(model, REPEAT_TOKEN_RATE, MIN_LEFTOVER_S)

        def safe(audio, prompt):
            with _infer_lock:
                return raw(audio, prompt)

        _vad_fn = make_vad()
        _asr_fn = safe
        _loaded = True
        _model_path = str(path)
        _device = device
        _compute = compute
        print(f"[live] {path} on {device} ({compute})", flush=True)
        return _asr_fn


def origin_allowed(origin: Optional[str]) -> bool:
    """Browsers send Origin on WebSocket upgrades: allow only pages served from this machine or from a host in
    ASR_LIVE_ORIGINS. No Origin (a script, the tests) is allowed."""
    if not origin:
        return True
    from urllib.parse import urlsplit

    public = {host for host in os.environ.get("ASR_LIVE_ORIGINS", "").split(",") if host}
    return urlsplit(origin).hostname in {"127.0.0.1", "localhost", "::1"} | public


def _join(words) -> str:
    return " ".join(word for word in words if word).strip()


class LiveSession:
    """One ``OnlineProcessor`` and the audio not yet given to it."""

    def __init__(
        self, chunk_s: float, asr_fn: Optional[Callable] = None, vad_fn: Optional[Callable] = None,
    ) -> None:
        self.chunk_s = float(chunk_s)
        self._asr_fn = asr_fn
        self._vad_fn = vad_fn
        self._lock = threading.Lock()
        self._pending = np.zeros(0, dtype=np.float32)
        self._received = 0.0
        self._proc: Optional[OnlineProcessor] = None
        self._committed: list[str] = []

    def add_audio(self, pcm: bytes) -> None:
        usable = len(pcm) - (len(pcm) % 4)
        if usable <= 0:
            return
        samples = np.ascontiguousarray(np.frombuffer(pcm[:usable], dtype="<f4"))
        if samples.size == 0:
            return
        with self._lock:
            self._pending = samples if self._pending.size == 0 else np.concatenate([self._pending, samples])
            self._received += samples.size / SR

    def has_chunk(self) -> bool:
        with self._lock:
            return self._pending.size >= self._chunk_n()

    def _chunk_n(self) -> int:
        return max(int(round(self.chunk_s * SR)), 1)

    def _asr(self) -> Callable:
        if self._asr_fn is None:
            self._asr_fn = get_asr_fn()
            self._vad_fn = _vad_fn
        return self._asr_fn

    def _take(self, final: bool):
        """Copy out the next chunk. Drop to the latest chunk when more than 3 s is waiting."""
        chunk_n = self._chunk_n()
        with self._lock:
            lagged = False
            reset = False
            if self._pending.size > chunk_n and (self._pending.size / SR) > LAG_S:
                self._pending = np.ascontiguousarray(self._pending[-chunk_n:])
                lagged = True
                reset = True
            if self._pending.size == 0 or (not final and self._pending.size < chunk_n):
                return None, self._received, lagged, False
            n = self._pending.size if final else chunk_n
            chunk = np.ascontiguousarray(self._pending[:n])
            if n < self._pending.size:
                self._pending = np.ascontiguousarray(self._pending[n:])
            else:
                self._pending = np.zeros(0, dtype=np.float32)
            t_end = self._received - (self._pending.size / SR)
            return chunk, t_end, lagged, reset

    def _decode(self, chunk: np.ndarray, t_end: float, lagged: bool, reset: bool) -> list[dict]:
        if reset or self._proc is None:
            asr_fn = self._asr()  # also sets the speech detector
            self._proc = OnlineProcessor(
                asr_fn, self.chunk_s, buffer_trim_s=15.0, prompt="none", repeat_guard=REPEAT_GUARD,
                vad_fn=self._vad_fn, endpoint_s=PAUSE_S, trim_silence=True,
            )
        self._proc.insert_audio(chunk)
        fresh = self._proc.process_iter()
        self._committed.extend(word.text for word in fresh)
        messages = []
        if lagged:
            messages.append({"type": "lagging"})
        messages.append({
            "type": "update",
            "committed": _join(self._committed),
            "draft": _join(word.text for word in self._proc.draft()),
            "t": round(float(t_end), 3),
        })
        return messages

    def take_work(self, final: bool):
        """Pull the next chunk. Safe on the event loop; it does not decode."""
        return self._take(final)

    def apply(self, work, final: bool) -> list[dict]:
        """Decode ``work`` from ``take_work``. On ``final``, commit the draft too."""
        chunk, t_end, _lagged, reset = work
        messages: list[dict] = []
        if chunk is not None and chunk.size:
            messages.extend(self._decode(chunk, t_end, False, reset))
        if final:
            if self._proc is not None:
                tail = self._proc.finish()
                self._committed.extend(word.text for word in tail)
            messages.append({"type": "final", "committed": _join(self._committed)})
        return messages


async def serve_live(websocket: WebSocket, refuse: Optional[str] = None) -> bool:
    """Serve one session within the limits. ``refuse`` is a reason to turn it away. True if it was served."""
    global _active
    if not origin_allowed(websocket.headers.get("origin")):
        # A page on another site open in the same browser must not drive the local GPU.
        await websocket.close(code=1008)
        return False
    await websocket.accept()
    max_sessions = int(os.environ.get("ASR_LIVE_MAX_SESSIONS", "0"))
    if refuse is None and max_sessions and _active >= max_sessions:
        refuse = "busy"
    if refuse:
        await websocket.send_text(json.dumps({"type": "error", "code": refuse, "message": refuse}))
        await websocket.close()
        return False
    _active += 1
    try:
        await _run_session(websocket)
    finally:
        _active -= 1
    return True


async def _run_session(websocket: WebSocket) -> None:
    """Read PCM until stop, and decode on the worker thread."""
    max_s = float(os.environ.get("ASR_LIVE_MAX_S", "0"))
    deadline = asyncio.get_running_loop().time() + max_s if max_s else None
    session = LiveSession(chunk_seconds())
    loop = asyncio.get_running_loop()
    incoming: asyncio.Queue[str] = asyncio.Queue()
    stopping = False

    async def send_all(messages: list[dict]) -> None:
        for message in messages:
            await websocket.send_text(json.dumps(message, ensure_ascii=False))

    def run_call(fn):
        return loop.run_in_executor(_executor_pool(), fn)

    async def pump() -> None:
        nonlocal stopping
        while True:
            if not stopping and not session.has_chunk():
                kind = await incoming.get()
                if kind == "stop":
                    stopping = True
            while True:
                try:
                    kind = incoming.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if kind == "stop":
                    stopping = True
            try:
                if stopping or session.has_chunk():
                    final = stopping
                    work = session.take_work(final)
                    if work[2]:
                        await send_all([{"type": "lagging"}])
                    await send_all(await run_call(lambda work=work, final=final: session.apply(work, final)))
                if stopping:
                    return
            except Exception as exc:
                try:
                    await send_all([{"type": "error", "message": str(exc)}])
                except Exception:
                    return
                return

    pump_task = asyncio.create_task(pump())
    try:
        while True:
            try:
                left = None if deadline is None else max(deadline - loop.time(), 0)
                message = await asyncio.wait_for(websocket.receive(), left)
            except asyncio.TimeoutError:  # the session is as long as it may be: end it like Stop
                incoming.put_nowait("stop")
                break
            if message["type"] == "websocket.disconnect":
                incoming.put_nowait("stop")
                break
            data = message.get("bytes")
            if data:
                session.add_audio(data)
                incoming.put_nowait("audio")
                continue
            text = message.get("text")
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and payload.get("type") == "stop":
                incoming.put_nowait("stop")
                break
        await pump_task
    finally:
        if not pump_task.done():
            incoming.put_nowait("stop")
            pump_task.cancel()
            try:
                await pump_task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            await websocket.close()
        except Exception:
            pass
