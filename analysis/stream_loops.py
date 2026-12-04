"""
Where the repetition loops of live captions happen, and the Bangla error examples of the paper.

Loops: a run of the same normalized word LOOP_MIN or more times among the committed words of a stream
(the definition of stream_error_types.py). For each run: its length, its recording, and whether any
reference word (forced alignment) is spoken while it runs. Post-hoc description of finished runs.

Examples: for each error type, the (reference, student) word pairs that the 4-layer student gets wrong and
v1.0 gets right, most frequent first, ties by text. Chosen by this rule, not by hand.

Usage: PYTHONPATH=src .venv/Scripts/python.exe analysis/stream_loops.py
"""

import json
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, "src")
from bangla_asr.common.provenance import RunRecord  # noqa: E402
from bangla_asr.common.safe_io import atomic_write_text, read_jsonl  # noqa: E402
from bangla_asr.common.text import normalize_bangla_text  # noqa: E402
from bangla_asr.common.variants import classify_alignment  # noqa: E402

LOOP_MIN = 5
RUNS = ("k4_c1_none", "k4_c2_none", "k4_c1_guard", "k4_c2_guard", "v1_c1_none", "v1_c2_none",
        "k4_c1_lo", "k4_c2_lo", "k4_c1_lo_trimguard", "k4_c2_lo_guard")
# fixed run against the run without any fix, recording by recording
FIXES = {"c1": "guard", "c2": "guard", "c1_final": "lo_trimguard", "c2_final": "lo_guard"}
PREDS = Path("results/modal/finetuned/splits_fa-eval")
OUT = Path("results/compare/stream_loops.json")


def loops_of(row):
    words = [(normalize_bangla_text(w["text"]), w["start"], w["end"]) for w in row["committed"]]
    out = []
    for text, run in groupby((w for w in words if w[0]), key=lambda w: w[0]):
        run = list(run)
        if len(run) >= LOOP_MIN:
            start, end = run[0][1], run[-1][2]
            spoken = sum(1 for r in row["ref_words"] if r["start"] < end and r["end"] > start)
            out.append({"recording": row["stream_id"], "word": text, "n": len(run), "start": round(start, 2),
                        "end": round(end, 2), "ref_words_during": spoken})
    return out


def describe(rows):
    loops = [loop for row in rows for loop in loops_of(row)]
    words = sum(loop["n"] for loop in loops)
    by_rec = Counter()
    for loop in loops:
        by_rec[loop["recording"]] += loop["n"]
    silent = [loop for loop in loops if loop["ref_words_during"] == 0]
    sparse = [loop for loop in loops if loop["ref_words_during"] <= 0.2 * loop["n"]]
    return {"n_loops": len(loops), "loop_words": words, "n_recordings": len(by_rec),
            "top_recording_share": max(by_rec.values()) / words if words else None,
            "loops_no_speech": len(silent), "words_no_speech": sum(x["n"] for x in silent),
            "loops_few_ref_words": len(sparse), "words_few_ref_words": sum(x["n"] for x in sparse),
            "loops": sorted(loops, key=lambda x: (-x["n"], x["recording"], x["start"]))}


def fix_by_recording(chunk, fix):
    """Fixed run against no fix, recording by recording, and pooled without the recording with the most loop words."""
    runs = {}
    for label, setting in (("none", "none"), ("fixed", fix)):
        for row in read_jsonl(Path(f"results/stream/rec600_k4_{chunk}_{setting}/streams.jsonl")):
            ref = normalize_bangla_text(row["ref"]).split()
            hyp = normalize_bangla_text(" ".join(w["text"] for w in row["committed"])).split()
            runs.setdefault(row["stream_id"], {"words": len(ref)})[label] = Levenshtein.distance(ref, hyp)
            if label == "none":
                runs[row["stream_id"]]["loop_words"] = sum(x["n"] for x in loops_of(row))
    top = max(runs, key=lambda k: runs[k]["loop_words"])

    def wer(label, skip=None):
        rows = [r for k, r in runs.items() if k != skip]
        return sum(r[label] for r in rows) / sum(r["words"] for r in rows)

    return {"fix": fix, "better": sum(r["fixed"] < r["none"] for r in runs.values()),
            "worse": sum(r["fixed"] > r["none"] for r in runs.values()), "top_recording": top,
            "diff_all": wer("fixed") - wer("none"), "diff_without_top": wer("fixed", top) - wer("none", top),
            "wer_none_without_top": wer("none", top), "wer_fixed_without_top": wer("fixed", top)}


def wrong_pairs(path):
    """Counter over (utt_id, type, ref words, hyp words) of every typed edit."""
    out = Counter()
    for r in read_jsonl(path):
        ref, hyp = normalize_bangla_text(r["ref"]).split(), normalize_bangla_text(r["hyp"]).split()
        for e in classify_alignment(ref, hyp):
            out[r["utt_id"], e["type"], e["ref_word"], e["hyp_word"]] += 1
    return out


def main():
    inputs = [Path(f"results/stream/rec600_{r}/streams.jsonl") for r in RUNS]
    preds = {k: PREDS / d / "predictions.jsonl" for k, d in (("student", "distill_k4"), ("v1", "final_a100"))}
    with RunRecord(OUT.with_suffix(".run_info.json"), inputs=[*inputs, *preds.values()]) as rec:
        res = {"loop_min": LOOP_MIN, "runs": {r: describe(read_jsonl(p)) for r, p in zip(RUNS, inputs)},
               "fix_by_recording": {k: fix_by_recording(k.split("_")[0], f) for k, f in FIXES.items()}}
        student, v1 = wrong_pairs(preds["student"]), wrong_pairs(preds["v1"])
        v1_wrong = {(u, ref) for u, _t, ref, _h in v1}
        counts = {}
        for (u, kind, ref, hyp), n in student.items():
            if (u, ref) not in v1_wrong and ref and hyp:
                counts.setdefault(kind, Counter())[ref, hyp] += n
        res["examples"] = {k: [{"ref": a, "student": b, "n": n} for (a, b), n in
                               sorted(c.items(), key=lambda x: (-x[1], x[0]))[:15]] for k, c in sorted(counts.items())}
        atomic_write_text(OUT, json.dumps(res, ensure_ascii=False, indent=1))
        rec.outputs = [OUT]
    for r, d in res["runs"].items():
        print(r, {k: v for k, v in d.items() if k != "loops"})
    print(json.dumps(res["fix_by_recording"], indent=1))
    for k, rows in res["examples"].items():
        print(k, [(x["ref"], x["student"], x["n"]) for x in rows[:10]])


if __name__ == "__main__":
    main()
