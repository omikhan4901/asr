#!/usr/bin/env python3
"""
Speed of the frozen harness decode path (Whisper or CTranslate2).

Reuses pipeline/eval_zero_shot.py build() and load_row_audio. The first --warmup
clips are decoded and discarded. The next --limit clips are timed.

Example:
  PYTHONPATH=src .venv/Scripts/python.exe analysis/speed_bench.py \
      --manifest data/splits_fa/dev.csv --model data/release/model --family whisper \
      --limit 30 --out results/s0check/bench_hf.json
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from bangla_asr.common.audio import load_row_audio  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text  # noqa: E402
from pipeline.eval_zero_shot import build  # noqa: E402

V1_TOKENIZER = REPO / "data" / "release" / "model"


def folder_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def gpu_memory_used_mb() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    return float(out.stdout.strip().splitlines()[0].split()[0])


class VramSampler:
    """nvidia-smi memory.used, sampled every 0.2 s."""

    def __init__(self):
        self.samples = []
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(gpu_memory_used_mb())
            except Exception as exc:
                self.error = exc
                return
            self._stop.wait(0.2)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()


def decode(model, audios, batch_size):
    """Model time only: audio is loaded from disk before the clock starts."""
    hyps = []
    for i in range(0, len(audios), batch_size):
        hyps.extend(model.transcribe(audios[i:i + batch_size]))
    return hyps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--family", choices=["whisper", "ct2"], required=True)
    p.add_argument("--compute_type", default=None, help="ct2 only")
    p.add_argument("--limit", type=int, default=200, help="timed clips (after warmup)")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=5, help="clips decoded before timing; not included in the numbers")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.compute_type is not None and args.family != "ct2":
        raise SystemExit("--compute_type is only for family ct2")
    if args.batch_size < 1:
        raise SystemExit("--batch_size must be >= 1")
    if args.family != "whisper" and args.batch_size != 1:
        raise SystemExit("--batch_size greater than 1 is only for family whisper")
    if args.limit < 1 or args.warmup < 0:
        raise SystemExit("--limit must be >= 1 and --warmup must be >= 0")

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    need = args.warmup + args.limit
    if len(df) < need:
        raise SystemExit(f"manifest has {len(df)} rows; need {need} (warmup {args.warmup} + limit {args.limit})")
    rows = df.head(need).to_dict("records")
    warm, timed = rows[:args.warmup], rows[args.warmup:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    # Same VRAM method for both families: nvidia-smi peak during the timed run minus the reading before the model
    # was loaded, so weights + activations + allocator overhead are counted alike (other GPU users shift both readings).
    baseline_mb = gpu_memory_used_mb() if cuda else None
    model, family = build(args.model, args.family, device, compute_type=args.compute_type)
    warm_audio = [load_row_audio(r) for r in warm]
    timed_audio = [load_row_audio(r) for r in timed]
    audio_s = sum(len(a) for a in timed_audio) / 16000
    if warm_audio:
        decode(model, warm_audio, args.batch_size)

    from transformers import WhisperTokenizer
    tokenizer = WhisperTokenizer.from_pretrained(str(V1_TOKENIZER))

    sampler = None
    if cuda:
        if family == "whisper":
            torch.cuda.reset_peak_memory_stats()
        sampler = VramSampler()
        sampler.start()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    hyps = decode(model, timed_audio, args.batch_size)
    if cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    peak_mb_raw = peak_vram_mb = peak_vram_bytes = None
    if sampler is not None:
        sampler.stop()
        if sampler.error is not None:
            raise sampler.error
        if not sampler.samples:
            raise SystemExit("nvidia-smi returned no samples during the timed run")
        peak_mb_raw = max(sampler.samples)
        peak_vram_mb = peak_mb_raw - baseline_mb
        if family == "whisper":  # torch's own peak, as a cross-check (not comparable with ct2)
            peak_vram_bytes = int(torch.cuda.max_memory_allocated())

    tokens = sum(len(tokenizer.encode(h, add_special_tokens=False)) for h in hyps)
    payload = {
        "wall_s": round(wall, 4),
        "audio_s": round(audio_s, 4),
        "rtf": round(wall / max(1e-9, audio_s), 4),
        "decoded_tokens": tokens,
        "tokens_per_s": round(tokens / max(1e-9, wall), 4),
        "torch_peak_allocated_bytes": peak_vram_bytes,
        "peak_vram_mb": None if peak_vram_mb is None else round(peak_vram_mb, 4),
        "vram_baseline_mb": None if baseline_mb is None else round(baseline_mb, 4),
        "vram_peak_mb": None if peak_mb_raw is None else round(peak_mb_raw, 4),
        "model_size_bytes": folder_size(Path(args.model)),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "n_warmup": args.warmup,
        "n_timed": len(timed),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(
        f"{family} wall_s={payload['wall_s']} audio_s={payload['audio_s']} rtf={payload['rtf']} "
        f"tokens={payload['decoded_tokens']} tokens_per_s={payload['tokens_per_s']} "
        f"peak_vram_mb={payload['peak_vram_mb']} model_size_bytes={payload['model_size_bytes']} "
        f"gpu={payload['gpu']}"
    )


if __name__ == "__main__":
    main()
