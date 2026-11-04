#!/usr/bin/env python3
"""
RegSpeech12 (local zip) as 16 kHz mono FLAC training and test sets.

The zip has train.xlsx / valid.xlsx / test.xlsx (file_name, transcripts) and audio
folders train/, valid/, test/ with <split>_<region>_<NNNN>.wav.

  regspeech12-train   train+valid of every region except comilla and noakhali
  regspeech12-unseen  all three splits of comilla and noakhali
  regspeech12-seen    test split of the other 10 regions

  PYTHONPATH=src .venv/Scripts/python.exe pipeline/data/prepare_regspeech12.py --limit 20 \
      --out_root <scratch> --test_root <scratch>
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_matrix import write_manifest, zip_folder  # noqa: E402

SR = 16000
UNSEEN_REGIONS = {"comilla", "noakhali"}
EMPTY_TAG = re.compile(r"<\s*>")
TEST_COLUMNS = ["utt_id", "audio_path", "text", "group", "source_id", "duration", "region"]
SPLITS = ("train", "valid", "test")


def clean_regspeech_text(text) -> str | None:
    """Remove empty/whitespace <> tags, then leftover < >, collapse spaces; empty -> None."""
    t = EMPTY_TAG.sub(" ", str(text))
    t = t.replace("<", " ").replace(">", " ")
    t = " ".join(t.split())
    return t or None


def parse_file_name(file_name: str) -> tuple[str, str, int]:
    stem = Path(str(file_name).replace("\\", "/")).name
    if stem.lower().endswith(".wav"):
        stem = stem[:-4]
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"unrecognized file_name {file_name!r}")
    split, region, idx_s = parts[0], parts[1], parts[2]
    return split, region, int(idx_s)


def which_set(split: str, region: str) -> str | None:
    region = region.lower()
    split = split.lower()
    if region in UNSEEN_REGIONS:
        return "regspeech12-unseen"
    if split in ("train", "valid"):
        return "regspeech12-train"
    if split == "test":
        return "regspeech12-seen"
    return None


def to_16k_mono(blob: bytes) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(data, dtype=np.float32)


def _member_index(names: list[str]) -> dict[str, str]:
    index: dict[str, str] = {}
    for n in names:
        norm = n.replace("\\", "/")
        if norm.endswith("/") or norm.endswith(".xlsx"):
            continue
        index[Path(norm).name] = n
    return index


def _xlsx_member(names: list[str], split: str) -> str:
    want = f"{split}.xlsx"
    hits = [
        n for n in names
        if Path(n.replace("\\", "/")).name == want and not Path(n).name.startswith("~$")
    ]
    if not hits:
        raise SystemExit(f"{want} is not in the zip")
    return min(hits, key=lambda n: n.replace("\\", "/").count("/"))


def _read_xlsx(z: zipfile.ZipFile, member: str) -> pd.DataFrame:
    df = pd.read_excel(io.BytesIO(z.read(member)), engine="openpyxl")
    cols = {c.lower().strip(): c for c in df.columns}
    if "file_name" not in cols or "transcripts" not in cols:
        raise SystemExit(f"{member}: need columns file_name, transcripts; got {list(df.columns)}")
    return df.rename(columns={cols["file_name"]: "file_name", cols["transcripts"]: "transcripts"})


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", default="E:/asr_data/regspeech12/regspeech12.zip")
    p.add_argument("--out_root", default="E:/asr_data/regspeech12/out",
                   help="train set (prepare_matrix layout); keep large audio off D:")
    p.add_argument("--test_root", default="data",
                   help="test manifests/zips (prepare_subakko layout); scratch for probes")
    p.add_argument("--limit", type=int, default=0, help="keep at most N clips per set (0 = all)")
    args = p.parse_args()

    import soundfile as sf

    zip_path = Path(args.zip)
    try:
        z = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise SystemExit(f"{zip_path} is not a complete zip")
    names = z.namelist()
    audio_index = _member_index(names)

    assigned: dict[str, list[dict]] = defaultdict(list)
    stats = {
        s: {"rows_in": 0, "text_drops": 0, "over_30s_drops": 0, "hours": 0.0, "regions": {}}
        for s in ("regspeech12-train", "regspeech12-unseen", "regspeech12-seen")
    }

    for split in SPLITS:
        xdf = _read_xlsx(z, _xlsx_member(names, split))
        for rec in xdf.itertuples(index=False):
            file_name = rec.file_name
            try:
                sp, region, index = parse_file_name(file_name)
            except (ValueError, TypeError) as ex:
                raise SystemExit(f"bad file_name {file_name!r}: {ex}")
            set_name = which_set(sp, region)
            if set_name is None:
                continue
            st = stats[set_name]
            st["rows_in"] += 1
            if args.limit and len(assigned[set_name]) >= args.limit:
                continue
            text = clean_regspeech_text(rec.transcripts)
            if text is None:
                st["text_drops"] += 1
                continue
            member = audio_index.get(Path(str(file_name)).name)
            if member is None:
                raise SystemExit(f"{file_name}: audio not in the zip")
            audio = to_16k_mono(z.read(member))
            dur_s = len(audio) / SR
            if dur_s > 30.0:
                st["over_30s_drops"] += 1
                continue
            i = len(assigned[set_name])
            if set_name == "regspeech12-train":
                utt_id = f"regspeech12_train_{i:06d}"
            elif set_name == "regspeech12-unseen":
                utt_id = f"regspeech12_unseen_{i:05d}"
            else:
                utt_id = f"regspeech12_seen_{i:05d}"
            region_l = region.lower()
            assigned[set_name].append({
                "utt_id": utt_id,
                "text": text,
                "group": f"{region_l}_{sp.lower()}_{index // 35}",
                "duration": round(dur_s, 3),
                "region": region_l,
                "source_id": str(file_name),
                "audio": audio,
            })
            st["hours"] += dur_s
            st["regions"][region_l] = st["regions"].get(region_l, 0) + 1

    z.close()

    out_root = Path(args.out_root)
    test_root = Path(args.test_root)

    train_rows = assigned["regspeech12-train"]
    train_name = "regspeech12-train"
    audio_dir = out_root / train_name / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for r in train_rows:
        dest = audio_dir / f"{r['utt_id']}.flac"
        if not dest.exists():
            tmp = dest.with_suffix(".tmp.flac")
            sf.write(str(tmp), r["audio"], SR, format="FLAC", subtype="PCM_16")
            os.replace(tmp, dest)
        manifest_rows.append({
            "utt_id": r["utt_id"],
            "audio_path": f"data/clips/{train_name}/audio/{r['utt_id']}.flac",
            "text": r["text"],
            "group": r["group"],
            "duration": r["duration"],
            "region": r["region"],
        })
        del r["audio"]
    report = {
        "rows_in": stats[train_name]["rows_in"],
        "text_drops": stats[train_name]["text_drops"],
        "over_30s_drops": stats[train_name]["over_30s_drops"],
        "hours": round(stats[train_name]["hours"] / 3600, 6),
        "regions": stats[train_name]["regions"],
    }
    if manifest_rows or stats[train_name]["rows_in"]:
        (out_root / train_name).mkdir(parents=True, exist_ok=True)
        write_manifest(out_root, train_name, manifest_rows, report, extra_columns=["region"])
        zip_folder(out_root, train_name)

    for set_name, short in (("regspeech12-unseen", "unseen"), ("regspeech12-seen", "seen")):
        rows = assigned[set_name]
        audio_dir = test_root / "external" / "regspeech12" / short
        audio_dir.mkdir(parents=True, exist_ok=True)
        out_rows = []
        for r in rows:
            dest = audio_dir / f"{r['utt_id']}.flac"
            if not dest.exists():
                tmp = dest.with_suffix(".tmp.flac")
                sf.write(str(tmp), r["audio"], SR, format="FLAC", subtype="PCM_16")
                os.replace(tmp, dest)
            out_rows.append({
                "utt_id": r["utt_id"],
                "audio_path": f"data/external/regspeech12/{short}/{r['utt_id']}.flac",
                "text": r["text"],
                "group": r["group"],
                "source_id": r["source_id"],
                "duration": r["duration"],
                "region": r["region"],
            })
            del r["audio"]
        manifest = test_root / "external" / "regspeech12" / f"{short}.csv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(out_rows, columns=TEST_COLUMNS).to_csv(manifest, index=False, encoding="utf-8-sig")
        zip_path_out = test_root / "modal" / f"{set_name}.zip"
        zip_path_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = zip_path_out.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zout:
            for r in out_rows:
                zout.write(audio_dir / f"{r['utt_id']}.flac", f"{set_name}/audio/{r['utt_id']}.flac")
        os.replace(tmp_zip, zip_path_out)
        treport = {
            "rows_in": stats[set_name]["rows_in"],
            "text_drops": stats[set_name]["text_drops"],
            "over_30s_drops": stats[set_name]["over_30s_drops"],
            "hours": round(stats[set_name]["hours"] / 3600, 6),
            "regions": stats[set_name]["regions"],
            "clips": len(out_rows),
        }
        (test_root / "external" / "regspeech12" / f"{short}_report.json").write_text(
            json.dumps(treport, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"{set_name}: {treport}")
        print(f"manifest {manifest}")
        print(f"zip {zip_path_out}")


if __name__ == "__main__":
    main()
