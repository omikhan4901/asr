#!/usr/bin/env python3
"""
Live captions with a model built for streaming (sherpa-onnx transducer), scored like stream_sim.py.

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
    SR, _print_metrics, audio_file, joined, load_fa_words, recording_paths, score_rows, words_in_window,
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recordings_dir", type=Path, required=True)
    p.add_argument("--words_dir", type=Path, default=Path("data/processed_fa/words"))
    p.add_argument("--max_seconds", type=float, required=True)
    p.add_argument("--model_dir", type=Path, required=True, help="folder with am-onnx/*.onnx and lang/tokens.txt")
    p.add_argument("--decoding", choices=sorted(DECODING), required=True)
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

    import sherpa_onnx
    if todo:
        am = args.model_dir / "am-onnx"
        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(am / "encoder.onnx"), decoder=str(am / "decoder.onnx"), joiner=str(am / "joiner.onnx"),
            tokens=str(args.model_dir / "lang" / "tokens.txt"), num_threads=args.threads, sample_rate=SR,
            decoding_method=DECODING[args.decoding], max_active_paths=args.beam,
            enable_endpoint_detection=args.endpoint, provider="cpu", model_type="zipformer2")
        with path.open("a", encoding="utf-8") as fh:
            for rec in todo:
                audio = load_segment(audio_file(args.recordings_dir, rec), 0.0, args.max_seconds, SR)
                ref_words = words_in_window(load_fa_words(args.words_dir, rec), 0.0, args.max_seconds)
                ref = " ".join(w["text"] for w in ref_words)
                line = {"stream_id": rec, "group": rec, "ref": ref, "ref_words": ref_words,
                        **stream(recognizer, np.asarray(audio, dtype=np.float32), args.feed_s, args.tail_s)}
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                fh.flush()
                c = edit_counts(joined(line["committed"]), ref)
                print(f"{rec}: WER {100 * c['word_edits'] / c['ref_words']:.2f}%  words={len(line['committed'])} "
                      f"decode_s={line['decode_seconds']:.1f} audio_s={line['audio_seconds']:.1f}", flush=True)

    rows = [r for r in read_jsonl(path) if r["stream_id"] in set(recs)]
    metrics = score_rows(rows)
    metrics.update({"mode": "recording", "engine": f"sherpa-onnx {sherpa_onnx.__version__}", "device": "cpu",
                    "threads": args.threads, "model": args.model_dir.name, "decoding": args.decoding,
                    "beam": args.beam if args.decoding == "beam" else None, "endpoint": args.endpoint,
                    "feed_s": args.feed_s, "name": args.name, "max_seconds": args.max_seconds})
    _print_metrics(metrics)
    metrics["flicker"] = None
    atomic_write_text(out / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
