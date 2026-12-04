#!/usr/bin/env python3
"""
Replay audio as a live stream and commit words with LocalAgreement-2.

Chunk i (i = 1, 2, ...) arrives at t_i = i * chunk_s. Decoding starts at
max(t_i, the previous chunk's finish) and takes the measured wall time.
A word committed in that step is emitted at that finish time.

Outputs under --out_dir/<name>/:
  streams.jsonl   one line per recording or clip (resumable)
  metrics.json    WER/CER, latency, flicker, RTF, lag, errors near buffer cuts

Clip mode reads the clip manifest for audio and text, and --order_manifest for
the clip's start/end in the recording (local clip files already have empty
start/end; do not slice them again). Recording mode reads
<recordings_dir>/audio/<id>.flac and the annotation text, unless --max_seconds
is set, in which case the reference is the forced-aligned words inside that window.

--offline (recording mode only) skips LocalAgreement. It transcribes the same
window with eval_longform.transcribe_vad_chunks and scores that text against the
forced-aligned words inside the window. metrics.json then has mode "offline"
and no latency or flicker keys.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bangla_asr.common.audio import load_audio, load_row_audio, load_segment  # noqa: E402
from bangla_asr.common.metrics import align_tokens  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text, read_jsonl, repair_jsonl  # noqa: E402
from bangla_asr.common.stats import corpus_rates, edit_counts  # noqa: E402
from bangla_asr.common.text import normalize_bangla_text  # noqa: E402
from bangla_asr.streaming.local_agreement import OnlineProcessor, Word  # noqa: E402
from eval_zero_shot import CT2_TEXT_CAP, build  # noqa: E402

SR = 16000
N_BOOT = 1000
SEED = 0
# repeat_guard > 0 caps new tokens at this many per second of audio (see make_asr).
REPEAT_TOKEN_RATE = 15.0


def clip_table(manifest, order_manifest):
    """Clip rows in time order. rec_start/rec_end come from the order manifest."""
    df = pd.read_csv(manifest, encoding="utf-8-sig")
    order = pd.read_csv(order_manifest, encoding="utf-8-sig")
    if "utt_id" not in df.columns or "recording" not in df.columns:
        raise SystemExit("manifest needs utt_id and recording")
    if "utt_id" not in order.columns or "start" not in order.columns or "end" not in order.columns:
        raise SystemExit("order manifest needs utt_id, start and end")
    order = order.drop_duplicates("utt_id").set_index("utt_id")
    df = df.copy()
    df["rec_start"] = df["utt_id"].map(order["start"])
    df["rec_end"] = df["utt_id"].map(order["end"])
    missing = int(df["rec_start"].isna().sum())
    if missing:
        raise SystemExit(f"{missing} clips have no start time in {order_manifest}")
    return df.sort_values(["recording", "rec_start"], kind="mergesort").reset_index(drop=True)


def load_fa_words(words_dir: Path, recording: str):
    path = words_dir / f"{recording}.json"
    if not path.is_file():
        raise SystemExit(f"no word times at {path}")
    words = json.loads(path.read_text(encoding="utf-8"))
    return words


def words_in_window(words, start: float, end):
    """Forced-aligned words whose start falls in [start, end). end=None keeps the rest of the file."""
    out = []
    for word in words:
        t0 = float(word["start"])
        if t0 < start:
            continue
        if end is not None and t0 >= end:
            continue
        out.append({"text": str(word["text"]), "start": t0, "end": float(word["end"])})
    return out


def recording_paths(recordings_dir: Path):
    ann = recordings_dir / "annotation"
    if not ann.is_dir():
        raise SystemExit(f"no annotation directory in {recordings_dir}")
    return sorted(p.stem for p in ann.glob("*.txt"))


def audio_file(recordings_dir: Path, recording: str) -> Path:
    for ext in (".flac", ".wav"):
        path = recordings_dir / "audio" / f"{recording}{ext}"
        if path.is_file():
            return path
    raise SystemExit(f"no audio for {recording} under {recordings_dir / 'audio'}")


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


def _word_dict(word: Word, emission=None):
    row = {"text": word.text, "start": word.start, "end": word.end}
    if emission is not None:
        row["emission"] = emission
    return row


def simulate(audio: np.ndarray, proc: OnlineProcessor, chunk_s: float):
    """Computation-aware replay. Returns committed words, drafts, decode stats, lag count."""
    step = int(round(chunk_s * SR))
    if step < 1:
        raise SystemExit("--chunk_s is too small")
    committed = []
    drafts = []
    clock = 0.0
    decode_s = 0.0
    n_decodes = 0
    behind = 0
    pos = 0
    index = 0
    n = len(audio)
    while pos < n:
        index += 1
        nxt = min(n, pos + step)
        proc.insert_audio(audio[pos:nxt])
        pos = nxt
        arrival = index * chunk_s
        start = max(arrival, clock)
        t0 = time.perf_counter()
        fresh = proc.process_iter()
        wall = time.perf_counter() - t0
        clock = start + wall
        decode_s += wall
        n_decodes += 1
        if clock - arrival > 2.0:
            behind += 1
        for word in fresh:
            committed.append(_word_dict(word, clock))
        draft = proc.draft()
        drafts.append({
            "emission": clock,
            "base": len(committed),
            "words": [_word_dict(word) for word in draft],
        })
        print(f"  chunk {index} arrival={arrival:.2f}s decode={wall:.2f}s "
              f"committed={len(fresh)} lag={clock - arrival:.2f}s", flush=True)
    tail = proc.finish()
    for word in tail:
        committed.append(_word_dict(word, clock))
    return committed, drafts, n_decodes, decode_s, behind


def _tokens(text: str):
    return normalize_bangla_text(text).split()


def _num(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _ci(draws):
    finite = draws[np.isfinite(draws)]
    if len(finite) == 0:
        return None
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def _word_cut_distance(start, end, cuts):
    if not cuts:
        return math.inf
    best = math.inf
    for cut in cuts:
        if start <= cut <= end:
            return 0.0
        best = min(best, cut - end if cut > end else start - cut)
    return best


def _latency_block(latencies):
    if not latencies:
        return {"mean": None, "median": None, "p90": None,
                "within_1s": None, "within_2s": None, "within_3s": None, "n": 0}
    arr = np.asarray(latencies, float)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "within_1s": float(np.mean(arr <= 1.0)),
        "within_2s": float(np.mean(arr <= 2.0)),
        "within_3s": float(np.mean(arr <= 3.0)),
        "n": int(arr.size),
    }


def _flicker(rows):
    shown = mismatch = revisions = committed_n = 0
    for row in rows:
        final = [normalize_bangla_text(word["text"]) for word in row["committed"]]
        committed_n += len(final)
        rev = [0] * len(final)
        prev = {}
        for draft in row["drafts"]:
            base = int(draft["base"])
            for i, word in enumerate(draft["words"]):
                pos = base + i
                text = normalize_bangla_text(word["text"])
                shown += 1
                final_text = final[pos] if 0 <= pos < len(final) else None
                if text != final_text:
                    mismatch += 1
                if pos not in prev:
                    prev[pos] = text
                elif prev[pos] != text:
                    if pos < len(final):
                        rev[pos] += 1
                    prev[pos] = text
        revisions += sum(rev)
    return {
        "rate": (mismatch / shown) if shown else 0.0,
        "revisions_per_word": (revisions / committed_n) if committed_n else 0.0,
        "draft_tokens": shown,
        "committed_words": committed_n,
    }


def _cut_bootstrap(groups, near_e, near_n, rest_e, rest_n):
    near_e = np.asarray(near_e, float)
    near_n = np.asarray(near_n, float)
    rest_e = np.asarray(rest_e, float)
    rest_n = np.asarray(rest_n, float)
    if len(groups) == 0:
        empty = {"rate": None, "errors": 0, "words": 0, "ci95": None}
        return {"near": empty, "rest": dict(empty),
                "difference": {"value": None, "ci95": None, "n_groups": 0, "n_boot": N_BOOT, "seed": SEED}}
    uniq = {g: k for k, g in enumerate(dict.fromkeys(groups))}
    gidx = np.array([uniq[g] for g in groups])
    g = len(uniq)
    ge_n, gn_n = np.bincount(gidx, near_e, g), np.bincount(gidx, near_n, g)
    ge_r, gn_r = np.bincount(gidx, rest_e, g), np.bincount(gidx, rest_n, g)

    def rates(ne, nn, re, rn):
        near = ne / nn if nn > 0 else math.nan
        rest = re / rn if rn > 0 else math.nan
        diff = near - rest if math.isfinite(near) and math.isfinite(rest) else math.nan
        return near, rest, diff

    near, rest, diff = rates(ge_n.sum(), gn_n.sum(), ge_r.sum(), gn_r.sum())
    samp = np.random.default_rng(SEED).integers(0, g, size=(N_BOOT, g))
    ne, nn = ge_n[samp].sum(1), gn_n[samp].sum(1)
    re, rn = ge_r[samp].sum(1), gn_r[samp].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        near_d = np.where(nn > 0, ne / nn, np.nan)
        rest_d = np.where(rn > 0, re / rn, np.nan)
        diff_d = near_d - rest_d
    return {
        "near": {"rate": _num(near), "errors": int(near_e.sum()), "words": int(near_n.sum()), "ci95": _ci(near_d)},
        "rest": {"rate": _num(rest), "errors": int(rest_e.sum()), "words": int(rest_n.sum()), "ci95": _ci(rest_d)},
        "difference": {"value": _num(diff), "ci95": _ci(diff_d), "n_groups": g, "n_boot": N_BOOT, "seed": SEED},
    }


def _timestamp_report(rows):
    mono = True
    inside = True
    errors = []
    checked = 0
    for row in rows:
        audio_s = float(row["audio_seconds"])
        prev_end = -1.0
        for word in row["committed"]:
            checked += 1
            start, end = float(word["start"]), float(word["end"])
            if start > end + 1e-3 or start + 1e-3 < prev_end:
                mono = False
            prev_end = end
            if start < -0.05 or end > audio_s + 0.05:
                inside = False
        origin = float(row["origin"])
        ref_tokens, ref_ends = [], []
        for word in row["ref_words"]:
            for tok in _tokens(word["text"]):
                ref_tokens.append(tok)
                ref_ends.append(float(word["end"]) - origin)
        hyp_tokens, hyp_ends = [], []
        for word in row["committed"]:
            for tok in _tokens(word["text"]):
                hyp_tokens.append(tok)
                hyp_ends.append(float(word["end"]))
        for op in align_tokens(ref_tokens, hyp_tokens):
            if op.op == "equal":
                errors.append(abs(hyp_ends[op.hyp_index] - ref_ends[op.ref_index]))
    arr = np.asarray(errors, float)
    return {
        "monotonic": mono if checked else None,
        "inside_audio": inside if checked else None,
        "n_committed_words": checked,
        "n_matched": int(arr.size),
        "end_abs_error_mean": float(arr.mean()) if arr.size else None,
        "end_abs_error_median": float(np.median(arr)) if arr.size else None,
    }


def score_rows(rows):
    scored = []
    latencies = []
    groups, near_e, near_n, rest_e, rest_n = [], [], [], [], []
    decode_s = audio_s = 0.0
    behind = 0
    for row in rows:
        scored.append(dict(edit_counts(joined(row["committed"]), row["ref"]), group=row["group"]))
        origin = float(row["origin"])
        ref_tokens, ref_ends, ref_spans = [], [], []
        for word in row["ref_words"]:
            parts = _tokens(word["text"])
            if not parts:
                continue
            span = (float(word["start"]), float(word["end"]))
            for tok in parts:
                ref_tokens.append(tok)
                ref_ends.append(span[1] - origin)
                ref_spans.append(span)
        hyp_tokens, hyp_emit = [], []
        for word in row["committed"]:
            for tok in _tokens(word["text"]):
                hyp_tokens.append(tok)
                hyp_emit.append(float(word["emission"]))
        ops = align_tokens(ref_tokens, hyp_tokens)
        wrong = [False] * len(ref_tokens)
        for op in ops:
            if op.op in ("equal", "substitute") and op.ref_index is not None:
                latencies.append(hyp_emit[op.hyp_index] - ref_ends[op.ref_index])
            if op.op in ("substitute", "delete") and op.ref_index is not None:
                wrong[op.ref_index] = True
        cuts = [float(c) for c in row["cuts"]]
        ne = nn = re = rn = 0
        for is_wrong, (start, end) in zip(wrong, ref_spans):
            if _word_cut_distance(start, end, cuts) <= 1.0:
                nn += 1
                ne += int(is_wrong)
            else:
                rn += 1
                re += int(is_wrong)
        groups.append(row["group"])
        near_e.append(ne)
        near_n.append(nn)
        rest_e.append(re)
        rest_n.append(rn)
        decode_s += float(row["decode_seconds"])
        audio_s += float(row["audio_seconds"])
        behind += int(row["behind"])
    metrics = corpus_rates(scored, group_key="group", n_boot=N_BOOT, seed=SEED)
    metrics.update({
        "latency": _latency_block(latencies),
        "flicker": _flicker(rows),
        "rtf": (decode_s / audio_s) if audio_s else None,
        "decode_seconds": decode_s,
        "audio_seconds": audio_s,
        "keeps_up": behind == 0,
        "behind_moments": behind,
        "near_cut": _cut_bootstrap(groups, near_e, near_n, rest_e, rest_n),
        "timestamps": _timestamp_report(rows),
        "normalizer": "bangla_asr.common.text.normalize_bangla_text",
        "aligner": "bangla_asr.common.metrics.align_tokens",
    })
    return metrics


def joined(words):
    return " ".join(word["text"] for word in words)


def score_offline(rows):
    """WER/CER + CI for an offline window, with the same corpus_rates call as streaming."""
    scored = []
    decode_s = audio_s = 0.0
    for row in rows:
        scored.append(dict(edit_counts(row["hyp"], row["ref"]), group=row["group"]))
        decode_s += float(row["decode_seconds"])
        audio_s += float(row["audio_seconds"])
    metrics = corpus_rates(scored, group_key="group", n_boot=N_BOOT, seed=SEED)
    metrics["rtf"] = (decode_s / audio_s) if audio_s else None
    return metrics


def _print_metrics(metrics):
    lo, hi = metrics.get("wer_ci95", [float("nan")] * 2)
    wer = metrics["wer"]
    print(f"WER {100 * wer:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]  "
          f"CER {100 * metrics['cer']:.2f}%  ({metrics['n_utterances']} streams, {metrics.get('n_groups')} groups)",
          flush=True)
    lat = metrics["latency"]
    print(f"latency mean={lat['mean']} median={lat['median']} p90={lat['p90']} "
          f"within_1s={lat['within_1s']} within_2s={lat['within_2s']} within_3s={lat['within_3s']} n={lat['n']}",
          flush=True)
    flick = metrics["flicker"]
    print(f"flicker={flick['rate']} revisions_per_word={flick['revisions_per_word']} rtf={metrics['rtf']} "
          f"keeps_up={metrics['keeps_up']} behind_moments={metrics['behind_moments']}", flush=True)
    ts = metrics["timestamps"]
    print(f"timestamps monotonic={ts['monotonic']} inside_audio={ts['inside_audio']} "
          f"end_abs_error_mean={ts['end_abs_error_mean']} end_abs_error_median={ts['end_abs_error_median']} "
          f"n_matched={ts['n_matched']}", flush=True)
    near = metrics["near_cut"]
    print(f"near_cut rate={near['near']['rate']} rest={near['rest']['rate']} "
          f"difference={near['difference']['value']}", flush=True)


def run_stream(model, chunk_s, prompt, prompt_tokens, tokenizer, audio, origin,
               vad_fn=None, endpoint_s=0.5, repeat_guard=0, trim_silence=False, min_leftover_s=0.0):
    token_rate = REPEAT_TOKEN_RATE if repeat_guard > 0 else 0.0
    proc = OnlineProcessor(
        make_asr(model, token_rate=token_rate, min_leftover_s=min_leftover_s), chunk_s, buffer_trim_s=15.0, prompt=prompt,
        prompt_tokens=prompt_tokens, tokenizer=tokenizer, origin=origin,
        vad_fn=vad_fn, endpoint_s=endpoint_s, repeat_guard=repeat_guard, trim_silence=trim_silence,
    )
    committed, drafts, n_decodes, decode_s, behind = simulate(audio, proc, chunk_s)
    return {
        "committed": committed,
        "drafts": drafts,
        "cuts": list(proc.cuts),
        "pauses": list(proc.pauses),
        "n_decodes": n_decodes,
        "decode_seconds": decode_s,
        "behind": behind,
        "audio_seconds": len(audio) / SR,
        "origin": origin,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["recording", "clip"], required=True)
    p.add_argument("--recordings_dir", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--order_manifest", type=Path, default=None)
    p.add_argument("--words_dir", type=Path, default=Path("data/processed_fa/words"))
    p.add_argument("--model", default="data/release/model-ct2")
    p.add_argument("--offline", action="store_true",
                   help="recording mode: Silero-chunk the window and transcribe it offline")
    p.add_argument("--vad", action="store_true",
                   help="streaming: skip silence with Silero and commit when speech ends")
    p.add_argument("--endpoint_s", type=float, default=0.5,
                   help="streaming: silence after speech, in seconds, that commits the draft")
    p.add_argument("--repeat_guard", type=int, default=0,
                   help="streaming: collapse a phrase repeated at least N times (0 off); "
                        "above 0, cap new tokens at 15 per second")
    p.add_argument("--trim_silence", action="store_true",
                   help="streaming, with --vad: never decode audio after the last speech, "
                        "nor a buffer with under 0.5 s of speech")
    p.add_argument("--min_leftover_s", type=float, default=0.0,
                   help="streaming: do not decode the rest after the last word again when it is shorter than this (0 off)")
    p.add_argument("--chunk_s", type=float, default=None)
    p.add_argument("--prompt", choices=["none", "committed"], default=None)
    p.add_argument("--prompt_tokens", type=int, default=128)
    p.add_argument("--compute_type", default=None)
    p.add_argument("--name", required=True)
    p.add_argument("--out_dir", type=Path, default=Path("results/stream"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max_seconds", type=float, default=None,
                   help="recording mode: only the first N seconds; reference is the forced-aligned words in that window")
    p.add_argument("--utt_id", default=None, help="clip mode: only this utterance")
    p.add_argument("--recording", default=None, help="recording mode: only this recording id")
    args = p.parse_args()
    if args.offline:
        if args.mode != "recording":
            raise SystemExit("--offline is only for --mode recording")
        if args.vad or args.repeat_guard or args.trim_silence or args.min_leftover_s:
            raise SystemExit("--vad, --repeat_guard, --trim_silence and --min_leftover_s cannot be combined with --offline")
    else:
        if args.chunk_s is None or args.prompt is None:
            raise SystemExit("streaming needs --chunk_s and --prompt")
        if args.trim_silence and not args.vad:
            raise SystemExit("--trim_silence needs --vad")
        if args.chunk_s <= 0:
            raise SystemExit("--chunk_s must be > 0")
    if args.max_seconds is not None and args.max_seconds <= 0:
        raise SystemExit("--max_seconds must be > 0")
    if args.prompt_tokens < 1:
        raise SystemExit("--prompt_tokens must be >= 1")

    if args.mode == "clip":
        if args.manifest is None or args.order_manifest is None:
            raise SystemExit("clip mode needs --manifest and --order_manifest")
        df = clip_table(args.manifest, args.order_manifest)
        if args.utt_id:
            df = df[df["utt_id"] == args.utt_id].reset_index(drop=True)
            if df.empty:
                raise SystemExit(f"{args.utt_id} is not in {args.manifest}")
        if args.limit:
            df = df.head(args.limit).reset_index(drop=True)
        jobs = []
        for row in df.to_dict("records"):
            ref = str(row["text"] if "text" in row and pd.notna(row["text"]) else row.get("gt", ""))
            jobs.append({
                "stream_id": str(row["utt_id"]),
                "group": str(row["recording"]),
                "ref": ref,
                "origin": float(row["rec_start"]),
                "window": (float(row["rec_start"]), float(row["rec_end"])),
                "row": row,
            })
    else:
        if args.recordings_dir is None:
            raise SystemExit("recording mode needs --recordings_dir")
        recs = recording_paths(args.recordings_dir)
        if args.recording:
            recs = [r for r in recs if r == args.recording]
            if not recs:
                raise SystemExit(f"{args.recording} is not in {args.recordings_dir}")
        if args.limit:
            recs = recs[:args.limit]
        jobs = []
        for rec in recs:
            jobs.append({
                "stream_id": rec,
                "group": rec,
                "recording": rec,
                "window": (0.0, args.max_seconds),
            })

    out = args.out_dir / args.name
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "streams.jsonl"
    repair_jsonl(pred_path)
    done = {r["stream_id"]: r for r in read_jsonl(pred_path)}
    todo = [job for job in jobs if job["stream_id"] not in done]
    if args.offline:
        print(f"recording | offline: "
              f"{len(jobs)} streams, {len(jobs) - len(todo)} done, {len(todo)} to go -> {out}", flush=True)
    else:
        print(f"{args.mode} | chunk_s={args.chunk_s} prompt={args.prompt}: "
              f"{len(jobs)} streams, {len(jobs) - len(todo)} done, {len(todo)} to go -> {out}", flush=True)

    tokenizer = None
    if todo and args.prompt == "committed":
        from tokenizers import Tokenizer
        tok_path = Path(args.model) / "tokenizer.json"
        if not tok_path.is_file():
            raise SystemExit(f"no tokenizer at {tok_path}")
        tokenizer = Tokenizer.from_file(str(tok_path))

    if todo:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, family = build(args.model, "ct2", device, compute_type=args.compute_type)
        if family != "ct2":
            raise SystemExit(f"stream_sim needs a ct2 model, got {family}")
        print(f"device={device.type} compute_type={model.compute_type}", flush=True)
        vad = None
        vad_fn = None
        if args.vad:
            vad_fn = make_vad()
        if args.offline:
            from eval_longform import longform_chunker, transcribe_vad_chunks
            vad = longform_chunker()
        with pred_path.open("a", encoding="utf-8") as fh:
            for job in todo:
                print(f"{job['stream_id']}", flush=True)
                if args.mode == "clip":
                    audio = load_row_audio(job["row"])
                    origin = job["origin"]
                    ref = job["ref"]
                    ref_words = words_in_window(load_fa_words(args.words_dir, job["group"]), *job["window"])
                else:
                    path = audio_file(args.recordings_dir, job["stream_id"])
                    if args.max_seconds:
                        audio = load_segment(path, 0.0, args.max_seconds, SR)
                    else:
                        audio, _sr = load_audio(path, SR)
                    origin = 0.0
                    fa = load_fa_words(args.words_dir, job["stream_id"])
                    ref_words = words_in_window(fa, 0.0, args.max_seconds)
                    if args.max_seconds:
                        ref = " ".join(word["text"] for word in ref_words)
                    else:
                        ref = (args.recordings_dir / "annotation" / f"{job['stream_id']}.txt").read_text(encoding="utf-8")
                if args.offline:
                    ref = " ".join(word["text"] for word in ref_words)
                    t0 = time.time()
                    texts, n_chunks = transcribe_vad_chunks(model, audio, vad)
                    elapsed = time.time() - t0
                    line = {
                        "stream_id": job["stream_id"],
                        "group": job["group"],
                        "ref": ref,
                        "hyp": " ".join(texts),
                        "chunks": n_chunks,
                        "decode_seconds": elapsed,
                        "audio_seconds": len(audio) / SR,
                    }
                    counts = edit_counts(line["hyp"], ref)
                    wer = counts["word_edits"] / counts["ref_words"] if counts["ref_words"] else float("nan")
                else:
                    result = run_stream(
                        model, args.chunk_s, args.prompt, args.prompt_tokens, tokenizer, audio, origin,
                        vad_fn=vad_fn, endpoint_s=args.endpoint_s, repeat_guard=args.repeat_guard,
                        trim_silence=args.trim_silence, min_leftover_s=args.min_leftover_s,
                    )
                    line = {
                        "stream_id": job["stream_id"],
                        "group": job["group"],
                        "ref": ref,
                        "ref_words": ref_words,
                        **result,
                    }
                    counts = edit_counts(joined(line["committed"]), ref)
                    wer = counts["word_edits"] / counts["ref_words"] if counts["ref_words"] else float("nan")
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
                fh.flush()
                if args.offline:
                    print(f"{job['stream_id']}: WER {100 * wer:.2f}%  chunks={line['chunks']} "
                          f"decode_s={line['decode_seconds']:.1f} audio_s={line['audio_seconds']:.1f}", flush=True)
                else:
                    print(f"{job['stream_id']}: WER {100 * wer:.2f}%  decodes={line['n_decodes']} "
                          f"decode_s={line['decode_seconds']:.1f} audio_s={line['audio_seconds']:.1f} "
                          f"cuts={len(line['cuts'])}", flush=True)

    rows = [r for r in read_jsonl(pred_path) if r["stream_id"] in {j["stream_id"] for j in jobs}]
    missing = {j["stream_id"] for j in jobs} - {r["stream_id"] for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} streams missing from {pred_path}")
    if args.offline:
        metrics = score_offline(rows)
        metrics.update({
            "mode": "offline",
            "compute_type": args.compute_type,
            "model": args.model,
            "name": args.name,
            "max_seconds": args.max_seconds,
        })
    else:
        metrics = score_rows(rows)
        metrics.update({
            "mode": args.mode,
            "chunk_s": args.chunk_s,
            "prompt": args.prompt,
            "prompt_tokens": args.prompt_tokens,
            "compute_type": args.compute_type,
            "model": args.model,
            "name": args.name,
            "max_seconds": args.max_seconds,
            "vad": args.vad,
            "endpoint_s": args.endpoint_s,
            "repeat_guard": args.repeat_guard,
            "trim_silence": args.trim_silence,
            "min_leftover_s": args.min_leftover_s,
        })
    atomic_write_text(out / "metrics.json", json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.offline:
        lo, hi = metrics.get("wer_ci95", [float("nan")] * 2)
        print(f"WER {100 * metrics['wer']:.2f}% [{100 * lo:.2f}, {100 * hi:.2f}]  "
              f"CER {100 * metrics['cer']:.2f}%  rtf={metrics['rtf']} mode={metrics['mode']}", flush=True)
    else:
        _print_metrics(metrics)


if __name__ == "__main__":
    main()
