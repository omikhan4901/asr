#!/usr/bin/env python3
"""
BanSpeech test set (Hugging Face SUST-CSE-Speech/banspeech, CC-BY-NC) as
16 kHz mono FLAC, a manifest, and a zip in the layout Modal unpacks.

13 domain splits; group is the source recording (file stem without a trailing
_d_<n> or _<n> clip index). Clips longer than 30.0 s are dropped.

Example:
  PYTHONPATH=src .venv/Scripts/python.exe pipeline/data/prepare_banspeech.py --limit 20 --out_root /tmp/banspeech_probe
"""

import argparse
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "SUST-CSE-Speech/banspeech"
DOMAINS = [
    "audio_books",
    "biography",
    "celebrity_interview",
    "class_lecture",
    "documentary",
    "drama_series",
    "kid_cartoon",
    "kid_voice",
    "medicine",
    "parliament_speech",
    "political_talkshow",
    "sports",
    "television_news",
]
SR = 16000
COLUMNS = ["utt_id", "audio_path", "text", "group", "source_id", "duration", "domain"]


def recording_group(file_path: str) -> str:
    stem = Path(str(file_path)).stem
    if re.search(r"_d_\d+$", stem):
        return re.sub(r"_d_\d+$", "", stem)
    return re.sub(r"_\d+$", "", stem)


def to_16k_mono(blob: bytes) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(data, dtype=np.float32)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_root", default="data")
    p.add_argument("--limit", type=int, default=0, help="stop after this many clips (0 = the whole dataset)")
    args = p.parse_args()

    import soundfile as sf
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
        if f.endswith(".parquet") and any(f.startswith(f"data/{d}-") for d in DOMAINS)
    )
    if not files:
        raise SystemExit(f"{REPO}: no domain parquet files")

    out_root = Path(args.out_root)
    audio_dir = out_root / "external" / "banspeech" / "test"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows, skipped, over_30, total_s, k = [], 0, 0, 0.0, 0
    stop = False
    for fname in files:
        domain = next(d for d in DOMAINS if Path(fname).name.startswith(d + "-"))
        print(f"reading {fname}")
        local = hf_hub_download(REPO, fname, repo_type="dataset")
        pf = pq.ParquetFile(local)
        cols = pf.schema_arrow.names
        want = [c for c in ("audio", "transcription", "file_path") if c in cols]
        for batch in pf.iter_batches(batch_size=16, columns=want):
            for rec in batch.to_pylist():
                utt_id = f"banspeech_test_{k:05d}"
                k += 1
                text = rec.get("transcription")
                if text is None or str(text).strip() == "":
                    skipped += 1
                    continue
                dest = audio_dir / f"{utt_id}.flac"
                if dest.is_file():
                    n_samples = sf.info(str(dest)).frames
                else:
                    blob = (rec.get("audio") or {}).get("bytes")
                    if not blob:
                        raise SystemExit(f"{utt_id}: audio bytes missing")
                    audio = to_16k_mono(blob)
                    n_samples = len(audio)
                    if n_samples / SR > 30.0:
                        over_30 += 1
                        continue
                    tmp = dest.with_suffix(".tmp.flac")
                    sf.write(str(tmp), audio, SR, format="FLAC", subtype="PCM_16")
                    os.replace(tmp, dest)
                dur_s = n_samples / SR
                if dur_s > 30.0:
                    over_30 += 1
                    continue
                total_s += dur_s
                file_path = rec.get("file_path") or ""
                rows.append({
                    "utt_id": utt_id,
                    "audio_path": f"data/external/banspeech/test/{utt_id}.flac",
                    "text": text,
                    "group": recording_group(file_path),
                    "source_id": file_path,
                    "duration": round(dur_s, 3),
                    "domain": domain,
                })
                if args.limit and len(rows) >= args.limit:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break

    manifest = out_root / "external" / "banspeech" / "test.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(manifest, index=False, encoding="utf-8-sig")
    zip_path = out_root / "modal" / "banspeech-test.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as z:
        for r in rows:
            z.write(audio_dir / f"{r['utt_id']}.flac", f"banspeech-test/audio/{r['utt_id']}.flac")
    os.replace(tmp_zip, zip_path)

    report = {
        "clips": len(rows),
        "hours": round(total_s / 3600, 6),
        "recordings": len({r["group"] for r in rows}),
        "clips_skipped_empty_text": skipped,
        "over_30s_drops": over_30,
        "domains": sorted({r["domain"] for r in rows}),
    }
    report_path = out_root / "external" / "banspeech" / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"clips {report['clips']}, hours {report['hours']:.4f}, recordings {report['recordings']}, "
        f"empty text {report['clips_skipped_empty_text']}, >30s {report['over_30s_drops']}"
    )
    print(f"manifest {manifest}")
    print(f"zip {zip_path}")
    if rows:
        print("manifest row:", json.dumps(rows[0], ensure_ascii=False))


if __name__ == "__main__":
    main()
