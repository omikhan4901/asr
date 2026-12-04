"""
Public live captions on Modal: one page (CPU) and one GPU server for the microphone WebSocket.

Deploy from the repository root with the Modal account that should pay for it:
  MODAL_PROFILE=newacct PYTHONUTF8=1 .venv/Scripts/modal.exe deploy web/backend/live_app.py

The GPU starts when somebody opens the page (GET /ready) and stops IDLE_S after the last use. Spending is limited by one
container, MAX_SESSIONS people at once, SESSION_S per session and MONTH_S of use per month. Audio is never stored.
"""

import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2] if len(Path(__file__).resolve().parents) > 2 else Path("/root/proj")
PROJ = "/root/proj"
MODEL = "/root/model"
SESSION_S = 10 * 60
MAX_SESSIONS = 2
MONTH_S = 2 * 3600
IDLE_S = 180

app = modal.App("bangla-live-captions")
usage = modal.Dict.from_name("bangla-live-usage", create_if_missing=True)  # "YYYY-MM" -> seconds of sessions

# Same decoder versions as the scoring image in pipeline/modal_finetune.py (ctranslate2 needs the CUDA 12 cuBLAS).
# fastapi 0.162 fails inside Modal (its telemetry needs a newer opentelemetry than Modal ships). No torch: it is the slowest part of a cold start and live mode does not use it.
gpu_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("numpy==2.5.2", "faster-whisper==1.2.1", "ctranslate2==4.9.1", "nvidia-cublas-cu12==12.8.4.1",
                 "nvidia-nvjitlink-cu12==12.8.93", "fastapi==0.115.14")
    .env({
        "PYTHONPATH": f"{PROJ}/src:{PROJ}", "PYTHONIOENCODING": "utf-8", "ASR_LIVE_MODEL": MODEL,
        "ASR_LIVE_MAX_S": str(SESSION_S), "ASR_LIVE_MAX_SESSIONS": str(MAX_SESSIONS),
        "LD_LIBRARY_PATH": "/usr/local/lib/python3.13/site-packages/nvidia/cublas/lib:"
                           "/usr/local/lib/python3.13/site-packages/nvidia/nvjitlink/lib",
    })
    .add_local_dir(REPO / "checkpoints/modal/distill_k4-ct2", MODEL, copy=True)
    .add_local_file(REPO / "src/bangla_asr/__init__.py", f"{PROJ}/src/bangla_asr/__init__.py")
    .add_local_dir(REPO / "src/bangla_asr/streaming", f"{PROJ}/src/bangla_asr/streaming", ignore=["**/__pycache__"])
    .add_local_file(REPO / "web/__init__.py", f"{PROJ}/web/__init__.py")
    .add_local_file(REPO / "web/backend/__init__.py", f"{PROJ}/web/backend/__init__.py")
    .add_local_file(REPO / "web/backend/live.py", f"{PROJ}/web/backend/live.py")
)
page_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("fastapi==0.115.14")
    .add_local_dir(REPO / "web/frontend", "/root/frontend")
)


def _month() -> str:
    return time.strftime("%Y-%m", time.gmtime())


@app.function(image=page_image, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="bangla-live-captions")
def page():
    """The same page as the subtitle site, opened in Live mode and pointed at the GPU server below."""
    import json

    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles

    live_base = LiveServer().live.get_web_url()
    html = Path("/root/frontend/index.html").read_text(encoding="utf-8")
    html = html.replace("<head>", f"<head>\n<script>window.ASR_LIVE_BASE = {json.dumps(live_base)};</script>", 1)
    api = FastAPI()

    @api.get("/", response_class=HTMLResponse)
    def index():
        return html

    api.mount("/", StaticFiles(directory="/root/frontend"))
    return api


@app.cls(image=gpu_image, gpu="L4", cpu=2, memory=6144, max_containers=1, scaledown_window=IDLE_S,
         timeout=SESSION_S + 120, enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})
@modal.concurrent(max_inputs=20)
class LiveServer:
    @modal.enter(snap=True)
    def load(self):
        """Load the model and decode once. Modal keeps a copy of the memory after this and starts from it later."""
        import numpy as np

        from web.backend.live import get_asr_fn

        get_asr_fn()(np.zeros(16000, dtype=np.float32), None)

    @modal.asgi_app(label="bangla-live-captions-gpu")
    def live(self):
        from urllib.parse import urlsplit

        from fastapi import FastAPI, WebSocket
        from fastapi.middleware.cors import CORSMiddleware

        from web.backend.live import serve_live

        page_url = page.get_web_url()
        os.environ["ASR_LIVE_ORIGINS"] = urlsplit(page_url).hostname
        api = FastAPI()
        api.add_middleware(CORSMiddleware, allow_origins=[page_url.rstrip("/")])

        @api.get("/ready")
        def ready():
            return {"status": "ready"}

        @api.websocket("/live")
        async def live_captions(websocket: WebSocket):
            used = await usage.get.aio(_month(), 0)
            started = time.time()
            served = await serve_live(websocket, refuse="full" if used >= MONTH_S else None)
            if served:
                month = _month()
                await usage.put.aio(month, await usage.get.aio(month, 0) + time.time() - started)

        return api
