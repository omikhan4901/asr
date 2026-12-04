"""Live captions over /live.

Run (CPU, no GPU):
  CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src .venv/Scripts/python.exe -X utf8 tests/test_live_ws.py

Streams 8 s of the first dev clip in 0.25 s frames. Prints SKIP and exits 0
when the live model folder is missing.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

from fastapi import WebSocket

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ASR_LIVE_CHUNK_S"] = "8"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

SR = 16000
BANGLA = re.compile(r"[\u0980-\u09FF]")


def _routes(app) -> set[str]:
    found = set()
    for route in app.routes:
        path = getattr(route, "path", None)
        if path:
            found.add(path)
    return found


def _first_row() -> dict:
    path = ROOT / "data" / "local_clips" / "splits_fa-dev.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    for key in ("start", "end"):
        if row.get(key) in ("", None):
            row[key] = None
    return row


def check_repeat_guard() -> None:
    """A decode that loops on one word must reach the page as one word."""
    import numpy as np

    from web.backend.live import LiveSession

    def looping(audio, prompt):
        return [(0.02 * i, 0.02 * i + 0.02, "বাই") for i in range(30)]

    session = LiveSession(1.0, asr_fn=looping)
    session.add_audio(np.zeros(SR, dtype="<f4").tobytes())
    messages = session.apply(session.take_work(final=True), final=True)
    if messages[-1] != {"type": "final", "committed": "বাই"}:
        raise SystemExit(f"repeat guard is off in live mode: {messages[-1]}")


def check_public_limits() -> None:
    """The public server turns away a third person and a spent month, and ends a session at its time limit."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from web.backend import live

    app = FastAPI()

    @app.websocket("/live")
    async def route(websocket: WebSocket, refuse: str | None = None):
        await live.serve_live(websocket, refuse=refuse)

    os.environ.update(ASR_LIVE_MAX_SESSIONS="1", ASR_LIVE_MAX_S="1", ASR_LIVE_ORIGINS="page.example")
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/live?refuse=full") as ws:
                assert ws.receive_json()["code"] == "full"
            with client.websocket_connect("/live", headers={"origin": "https://page.example"}) as first:
                with client.websocket_connect("/live") as second:
                    assert second.receive_json()["code"] == "busy"
                assert first.receive_json() == {"type": "final", "committed": ""}  # after 1 s, without Stop
            with client.websocket_connect("/live") as ws:  # the place is free again
                assert ws.receive_json()["type"] == "final"
        assert not live.origin_allowed("https://other.example")
    finally:
        for name in ("ASR_LIVE_MAX_SESSIONS", "ASR_LIVE_MAX_S", "ASR_LIVE_ORIGINS"):
            del os.environ[name]


def main() -> int:
    check_repeat_guard()
    check_public_limits()
    from fastapi.testclient import TestClient

    from web.backend.live import resolve_model_path
    from web.backend.local_server import app

    routes = _routes(app)
    for path in ("/health", "/jobs", "/jobs/{job_id}", "/jobs/{job_id}/download", "/live"):
        if path not in routes:
            raise SystemExit(f"missing route {path}")

    model = resolve_model_path()
    if not model.is_dir():
        print("SKIP")
        return 0

    with TestClient(app) as client:
        health = client.get("/health")
        health.raise_for_status()
        body = health.json()
        if body.get("status") not in ("asleep", "ready"):
            raise SystemExit(f"health status changed: {body}")
        if body.get("live_device") != "cpu" or body.get("live_compute_type") != "int8":
            raise SystemExit(f"live device is not CPU int8: {body}")
        missing = client.get("/jobs/missing-job")
        if missing.status_code != 404:
            raise SystemExit(f"/jobs/{{id}} for an unknown job returned {missing.status_code}")
        print(f"health live_model={body.get('live_model')} device={body.get('live_device')} compute={body.get('live_compute_type')}", flush=True)

        from bangla_asr.common.audio import load_row_audio
        import numpy as np

        audio = np.ascontiguousarray(load_row_audio(_first_row())[: 8 * SR], dtype="<f4")
        if audio.size < SR:
            raise SystemExit(f"dev clip is too short: {audio.size} samples")
        frame = SR // 4
        print(f"streaming {audio.size / SR:.2f}s in {frame}-sample frames", flush=True)

        updates = []
        final = None
        with client.websocket_connect("/live") as ws:
            for start in range(0, audio.size, frame):
                ws.send_bytes(np.ascontiguousarray(audio[start:start + frame]).tobytes())
            ws.send_text(json.dumps({"type": "stop"}))
            for _ in range(32):
                msg = ws.receive_json()
                kind = msg.get("type")
                if kind == "update":
                    updates.append(msg)
                elif kind == "final":
                    final = msg
                    break
                elif kind == "lagging":
                    print("lagging", flush=True)
                elif kind == "error":
                    raise SystemExit(f"live error: {msg.get('message')}")
                else:
                    raise SystemExit(f"unexpected message: {msg}")

    if final is None:
        raise SystemExit("no final message")
    text = str(final.get("committed") or "").strip()
    print(f"updates={len(updates)}", flush=True)
    print(text, flush=True)
    if not updates:
        raise SystemExit("no update message")
    if not BANGLA.search(text):
        raise SystemExit(f"final text has no Bangla: {text!r}")
    print("[PASS] live websocket", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
