#!/usr/bin/env python3
"""
Live captions with a model built for streaming, scored like stream_sim.py.
--engine sherpa: sherpa-onnx transducer (Vosk); spring: SPRING Lab's TorchScript Zipformer;
sravaani: SraVaani-0.5-live with the code shipped in its model folder (read it before running it).

Same audio window, reference words, normalizer, WER, delay and clock as stream_sim.py: audio arrives
in pieces of --feed_s, a decode starts when its audio has arrived and the previous decode is done,
and takes the measured wall time.

These models decide word by word and do not mark a word as final. A word counts as final from the
first moment after which it and all words before it are never changed again. This is known only
afterwards and is the earliest possible time, so the delay is a lower bound (in favour of the model).

Outputs under --out_dir/<name>/: streams.jsonl (resumable) and metrics.json, with the keys of stream_sim.py.
"flicker" is null: changed drafts are not comparable with this definition of final.

Usage (CPU):
  PYTHONPATH=src .venv/Scripts/python.exe pipeline/stream_native.py --recordings_dir E:/asr_data/longform/longform-dev \
      --max_seconds 600 --model_dir E:/asr_data/models/vosk-small-streaming-bn --decoding greedy --name dev600_vosk_greedy
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bangla_asr.common.audio import load_segment  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text, read_jsonl, repair_jsonl  # noqa: E402
from bangla_asr.common.stats import edit_counts  # noqa: E402
from stream_sim import (  # noqa: E402
    SR, _print_metrics, audio_file, gpu_name, joined, load_fa_words, recording_paths, score_rows, words_in_window,
)

DECODING = {"greedy": "greedy_search", "beam": "modified_beam_search"}


def words_of(tokens, times):
    """Word pieces to words; a piece that starts with a space (sherpa-onnx's form of the BPE mark) starts a word."""
    words = []
    for tok, t in zip(tokens, times):
        if tok.startswith((" ", "▁")) or not words:
            words.append({"text": "", "start": float(t), "end": float(t)})
        words[-1]["text"] += tok.strip(" ▁")
        words[-1]["end"] = float(t)
    return [w for w in words if w["text"]]


def final_times(snapshots, final):
    """For each final word: the first snapshot time from which it and all words before it stay as they are.
    snapshots: [(time, [word, ...]), ...] in time order; the last one holds the final words."""
    times = [None] * len(final)
    stable = len(final)
    for t, shown in reversed(snapshots):
        same = 0
        while same < min(stable, len(shown)) and shown[same] == final[same]:
            same += 1
        stable = same
        for i in range(stable):
            times[i] = t
    return times


def stream(recognizer, audio, feed_s, tail_s):
    """One recording in simulated real time."""
    s = recognizer.create_stream()
    step = int(round(feed_s * SR))
    tail = np.zeros(int(tail_s * SR), dtype=np.float32)
    committed, snapshots, pauses = [], [], []
    clock = decode_s = offset = 0.0
    n_decodes = behind = 0

    def close_segment():
        """Move the current segment's words to the final text."""
        nonlocal snapshots
        res = recognizer.get_result_all(s)
        words = words_of(res.tokens, res.timestamps)
        snapshots.append((clock, [w["text"] for w in words]))
        for w, t in zip(words, final_times(snapshots, [w["text"] for w in words])):
            committed.append({"text": w["text"], "start": w["start"] + offset, "end": w["end"] + offset, "emission": t})
        snapshots = []

    def decode(arrival):
        nonlocal clock, decode_s, n_decodes, behind, offset
        while recognizer.is_ready(s):
            t0 = time.perf_counter()
            recognizer.decode_stream(s)
            res = recognizer.get_result_all(s)
            endpoint = recognizer.is_endpoint(s)
            wall = time.perf_counter() - t0
            clock = max(clock, arrival) + wall
            decode_s += wall
            n_decodes += 1
            behind += clock - arrival > 2.0
            snapshots.append((clock, [w["text"] for w in words_of(res.tokens, res.timestamps)]))
            if endpoint:
                close_segment()
                recognizer.reset(s)
                pauses.append(arrival)
                offset = arrival

    for pos in range(0, len(audio), step):
        piece = audio[pos:pos + step]
        s.accept_waveform(SR, piece)
        decode((pos + len(piece)) / SR)
    s.accept_waveform(SR, tail)
    s.input_finished()
    decode(len(audio) / SR)
    close_segment()
    return {"committed": committed, "drafts": [], "cuts": [], "pauses": pauses, "n_decodes": n_decodes,
            "decode_seconds": decode_s, "behind": behind, "audio_seconds": len(audio) / SR, "origin": 0.0}


class Spring:
    """Streaming Zipformer transducer exported by icefall (TorchScript), greedy, as in icefall's jit_pretrained_streaming.py."""

    def __init__(self, model_dir, device):
        import kaldi_native_fbank
        import torch
        self.torch, self.knf, self.device = torch, kaldi_native_fbank, torch.device(device)
        self.model = torch.jit.load(str(next(model_dir.glob("jit_script*.pt"))), map_location=self.device).eval()
        lines = (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines()
        self.tokens = {int(i): t for t, i in (ln.rsplit(" ", 1) for ln in lines if ln.strip())}
        self.step = self.model.encoder.chunk_size * 2
        self.window = self.step + self.model.encoder.pad_length

    def new(self):
        opts = self.knf.FbankOptions()
        opts.frame_opts.dither, opts.frame_opts.snip_edges, opts.frame_opts.samp_freq = 0, False, SR
        opts.mel_opts.num_bins, opts.mel_opts.high_freq = 80, -400
        self.fbank, self.pos = self.knf.OnlineFbank(opts), 0
        self.states = self.model.encoder.get_init_states(device=self.device)
        self.hyp = [0, 0]
        self.dec = self._decoder()

    def _decoder(self):
        torch = self.torch
        ctx = torch.tensor([self.hyp[-2:]], dtype=torch.int64, device=self.device)
        return self.model.decoder(ctx, torch.tensor([False], device=self.device)).squeeze(1)

    def push(self, piece):
        torch = self.torch
        self.fbank.accept_waveform(SR, piece.tolist())
        with torch.no_grad():
            while self.fbank.num_frames_ready - self.pos >= self.window:
                feats = np.stack([self.fbank.get_frame(self.pos + i) for i in range(self.window)])
                self.pos += self.step
                out, _, self.states = self.model.encoder(
                    torch.from_numpy(feats)[None].to(self.device),
                    torch.tensor([self.window], dtype=torch.int32, device=self.device), self.states)
                for frame in out.squeeze(0):
                    y = int(self.model.joiner(frame[None], self.dec).argmax())
                    if y != 0:
                        self.hyp.append(y)
                        self.dec = self._decoder()
        return "".join(self.tokens[i] for i in self.hyp[2:]).replace("▁", " ").split()

    def finish(self):
        self.fbank.input_finished()
        return self.push(np.zeros(0, dtype=np.float32))


class SraVaani:
    """The live interface of the model's own code: stream_audio() with each piece, finalize() at the end."""

    def __init__(self, model_dir, device, lookahead_ms):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True).to(device).eval()
        self.model.set_lookahead_ms(lookahead_ms)
        if round(self.model.config.lookahead_seconds * 1000) != lookahead_ms:
            raise SystemExit(f"the model has no lookahead of {lookahead_ms} ms")

    def new(self):
        self.state = self.model.new_stream()

    def push(self, piece):
        return self.model.stream_audio(self.state, piece).split()

    def finish(self):
        return self.model.finalize(self.state).split()


def stream_engine(engine, audio, feed_s, tail_s):
    """One recording in simulated real time with Spring or SraVaani. No times inside the audio are known
    for the words, so start and end are the moment a word was first final."""
    engine.new()
    step = int(round(feed_s * SR))
    snapshots, shown = [], None
    clock = decode_s = 0.0
    n_decodes = behind = 0

    def timed(call, arrival):
        nonlocal clock, decode_s, n_decodes, behind, shown
        t0 = time.perf_counter()
        words = call()
        wall = time.perf_counter() - t0
        clock = max(clock, arrival) + wall
        decode_s += wall
        n_decodes += 1
        behind += clock - arrival > 2.0
        if words != shown:
            snapshots.append((clock, words))
            shown = words

    for pos in range(0, len(audio), step):
        piece = audio[pos:pos + step]
        timed(lambda: engine.push(piece), (pos + len(piece)) / SR)
    timed(lambda: engine.push(np.zeros(int(tail_s * SR), dtype=np.float32)), len(audio) / SR)
    timed(engine.finish, len(audio) / SR)
    times = final_times(snapshots, shown)
    return {"committed": [{"text": w, "start": t, "end": t, "emission": t} for w, t in zip(shown, times)],
            "drafts": [], "cuts": [], "pauses": [], "n_decodes": n_decodes, "decode_seconds": decode_s,
            "behind": behind, "audio_seconds": len(audio) / SR, "origin": 0.0}


def warm_up(engine):
    """One short stream before the clock starts, so the first recording does not pay for GPU kernel setup."""
    noise = np.random.default_rng(0).normal(0, 0.01, 5 * SR).astype(np.float32)
    engine.new()
    for pos in range(0, len(noise), SR // 10):
        engine.push(noise[pos:pos + SR // 10])
    engine.finish()
    return lambda *a: stream_engine(engine, *a)


def load_engine(args):
    """Load the model; returns run(audio, feed_s, tail_s)."""
    if args.engine == "spring":
        return warm_up(Spring(args.model_dir, args.device))
    if args.engine == "sravaani":
        return warm_up(SraVaani(args.model_dir, args.device, args.lookahead_ms))
    import sherpa_onnx
    am, lang = args.model_dir / "am-onnx", args.model_dir / "lang"
    if not am.is_dir():
        am = lang = args.model_dir
    encoder = next(f for f in (am / "encoder.onnx", am / "encoder.int8.onnx") if f.is_file())
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=str(encoder), decoder=str(am / "decoder.onnx"), joiner=str(am / "joiner.onnx"),
        tokens=str(lang / "tokens.txt"), num_threads=args.threads, sample_rate=SR,
        decoding_method=DECODING[args.decoding], max_active_paths=args.beam,
        enable_endpoint_detection=args.endpoint, provider="cpu", model_type="zipformer2")
    return lambda *a: stream(recognizer, *a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recordings_dir", type=Path, required=True)
    p.add_argument("--words_dir", type=Path, default=Path("data/processed_fa/words"))
    p.add_argument("--max_seconds", type=float, required=True)
    p.add_argument("--engine", choices=["sherpa", "spring", "sravaani"], default="sherpa")
    p.add_argument("--model_dir", type=Path, required=True,
                   help="sherpa: folder with am-onnx/*.onnx and lang/tokens.txt, or all files in one folder")
    p.add_argument("--device", default="cuda", help="spring and sravaani; sherpa always runs on the CPU")
    p.add_argument("--lookahead_ms", type=int, default=1040, help="sravaani: 1040, 480, 80 or 0")
    p.add_argument("--decoding", choices=sorted(DECODING), default="greedy", help="sherpa only")
    p.add_argument("--beam", type=int, default=10, help="active paths for --decoding beam (the model's own decode.py uses 10)")
    p.add_argument("--endpoint", action="store_true", help="start a new segment at pauses (sherpa-onnx default rules)")
    p.add_argument("--feed_s", type=float, default=0.1, help="audio arrives in pieces of this length")
    p.add_argument("--tail_s", type=float, default=1.0, help="silence added at the end, as in the model's decode.py")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--name", required=True)
    p.add_argument("--out_dir", type=Path, default=Path("results/stream"))
    p.add_argument("--recording", default=None, help="only this recording id")
    args = p.parse_args()

    recs = [r for r in recording_paths(args.recordings_dir) if args.recording in (None, r)]
    if not recs:
        raise SystemExit(f"{args.recording} is not in {args.recordings_dir}")
    out = args.out_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "streams.jsonl"
    repair_jsonl(path)
    done = {r["stream_id"] for r in read_jsonl(path)}
    todo = [r for r in recs if r not in done]
    print(f"{len(recs)} recordings, {len(todo)} to go -> {out}", flush=True)

    if todo:
        run = load_engine(args)
        with path.open("a", encoding="utf-8") as fh:
            for rec in todo:
                audio = load_segment(audio_file(args.recordings_dir, rec), 0.0, args.max_seconds, SR)
                ref_words = words_in_window(load_fa_words(args.words_dir, rec), 0.0, args.max_seconds)
                ref = " ".join(w["text"] for w in ref_words)
                line = {"stream_id": rec, "group": rec, "ref": ref, "ref_words": ref_words,
                        **run(np.asarray(audio, dtype=np.float32), args.feed_s, args.tail_s)}
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                fh.flush()
                c = edit_counts(joined(line["committed"]), ref)
                print(f"{rec}: WER {100 * c['word_edits'] / c['ref_words']:.2f}%  words={len(line['committed'])} "
                      f"decode_s={line['decode_seconds']:.1f} audio_s={line['audio_seconds']:.1f}", flush=True)

    rows = [r for r in read_jsonl(path) if r["stream_id"] in set(recs)]
    metrics = score_rows(rows)
    metrics.update({"mode": "recording", "engine": args.engine, "model": args.model_dir.name, "feed_s": args.feed_s,
                    "name": args.name, "max_seconds": args.max_seconds})
    if args.engine == "sherpa":
        import sherpa_onnx
        metrics.update({"engine": f"sherpa-onnx {sherpa_onnx.__version__}", "device": "cpu", "threads": args.threads,
                        "decoding": args.decoding, "beam": args.beam if args.decoding == "beam" else None,
                        "endpoint": args.endpoint})
    else:
        metrics.update({"device": args.device, "gpu": gpu_name() if args.device != "cpu" else None, "decoding": "greedy",
                        "lookahead_ms": args.lookahead_ms if args.engine == "sravaani" else None})
    _print_metrics(metrics)
    metrics["flicker"] = None
    atomic_write_text(out / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
