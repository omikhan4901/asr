#!/usr/bin/env python3
"""
UAP dialect test set (Mendeley Bangla Regional Dialects, CC BY 4.0) as
16 kHz mono FLAC, a manifest, and a zip in the layout Modal unpacks.

Labels come from dataset_script.xlsx (category sheet order, Standard Bangla).
metadata.csv is only compared, never used as the label. Folder names are
irregular: the category is the last run of digits, the sentence is the digits
in the file name.

Example:
  PYTHONPATH=src .venv/Scripts/python.exe pipeline/data/prepare_uap_dialect.py --limit 20 --out_root C:/tmp/uap_probe
"""

import argparse
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from prepare_banspeech import SR, to_16k_mono

PROCESSED_DIR = "Fully processed (clipped, noise reduced)"
EXPECTED_REGIONS = ("barishal", "chittagong", "noakhali", "rangpur", "sylhet")
CLEAN_REGIONS = ("barishal", "chittagong", "rangpur", "sylhet")
N_CATEGORIES = 19
N_SENTENCES = 70
N_CLIPS = 5 * N_CATEGORIES * N_SENTENCES
COLUMNS = ["utt_id", "audio_path", "text", "group", "source_id", "duration", "region", "category"]
_DIGITS = re.compile(r"\d+")


def last_number(name: str) -> int:
    runs = _DIGITS.findall(str(name))
    if not runs:
        raise ValueError(f"no digits in {name!r}")
    return int(runs[-1])


def category_number(folder_name: str) -> int:
    """Category is the last run of digits in an irregular folder name."""
    return last_number(folder_name)


def sentence_number(file_name: str) -> int:
    """Sentence is the digits in the file name (sentence_NN.wav)."""
    return last_number(Path(str(file_name)).name)


def region_name(name: str) -> str:
    n = str(name).strip().lower()
    if n == "barisal":
        return "barishal"
    return n


def script_labels(xlsx_path) -> dict[tuple[int, int], str]:
    """Standard Bangla text keyed by (category, sentence), 1-based.

    The workbook's first sheet is Category. Sheet i+1 is category i, in order.
    Each data row is one sentence. Text is stripped and otherwise unchanged.
    """
    path = Path(xlsx_path)
    xl = pd.ExcelFile(path, engine="openpyxl")
    try:
        names = xl.sheet_names
        if not names or names[0] != "Category":
            raise ValueError(f"{path}: first sheet must be Category, got {names[:1]}")
        head = pd.read_excel(xl, sheet_name=names[0])
        missing = [c for c in ("No.", "category") if c not in head.columns]
        if missing:
            raise ValueError(f"{path}: Category sheet missing {missing}")
        if len(names) < 2:
            raise ValueError(f"{path}: no category sheets after Category")
        out: dict[tuple[int, int], str] = {}
        for cat, sheet in enumerate(names[1:], start=1):
            df = pd.read_excel(xl, sheet_name=sheet)
            if "Standard Bangla" not in df.columns:
                raise ValueError(f"{path} sheet {sheet!r} has no Standard Bangla column")
            for sent, val in enumerate(df["Standard Bangla"].tolist(), start=1):
                if val is None or (isinstance(val, float) and pd.isna(val)):
                    raise ValueError(f"{path} sheet {sheet!r} sentence {sent} is empty")
                out[(cat, sent)] = str(val).strip()
        return out
    finally:
        xl.close()


def _cell(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def metadata_mismatches(csv_path, labels: dict[tuple[int, int], str]) -> dict:
    """Count metadata.csv rows whose transcript is not the script label.

    Keyed by the folder's category number and the file's sentence number.
    Never returns the metadata text for use as a label.
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
    per_region: dict[str, int] = {}
    per_folder: dict[str, dict[str, int]] = {}
    examples: dict[str, list] = {}
    seen_regions: set[str] = set()
    for rec in df.to_dict("records"):
        audio_path = _cell(rec.get("audio_path")).replace("\\", "/")
        parts = [p for p in audio_path.split("/") if p]
        if len(parts) < 2:
            raise SystemExit(f"metadata audio_path has no folder: {audio_path!r}")
        folder, filename = parts[-2], parts[-1]
        region = region_name(_cell(rec.get("region")))
        cat, sent = category_number(folder), sentence_number(filename)
        if (cat, sent) not in labels:
            raise SystemExit(f"metadata {audio_path} is category {cat} sentence {sent}, which is not in the script")
        want = labels[(cat, sent)]
        got = _cell(rec.get("transcript"))
        seen_regions.add(region)
        per_region.setdefault(region, 0)
        per_folder.setdefault(region, {}).setdefault(folder, 0)
        if got != want:
            per_region[region] += 1
            per_folder[region][folder] += 1
            examples.setdefault(region, [])
            if len(examples[region]) < 3:
                examples[region].append({"folder": folder, "file": filename, "metadata": got, "script": want})
    return {"per_region": per_region, "per_folder": per_folder, "examples": examples, "regions_present": sorted(seen_regions)}


def discover(root: Path) -> list[dict]:
    """Every wav under the processed tree. Asserts 5 x 19 x 70 = 6,650."""
    proc = root / PROCESSED_DIR
    if not proc.is_dir():
        raise SystemExit(f"missing processed audio folder: {proc}")
    region_dirs = [p for p in proc.iterdir() if p.is_dir()]
    found = {region_name(p.name) for p in region_dirs}
    if found != set(EXPECTED_REGIONS) or len(region_dirs) != 5:
        raise SystemExit(f"expected regions {EXPECTED_REGIONS}, found {sorted(found)}")
    rows = []
    for region_dir in region_dirs:
        region = region_name(region_dir.name)
        folders = [p for p in region_dir.iterdir() if p.is_dir()]
        if len(folders) != N_CATEGORIES:
            raise SystemExit(f"{region}: expected {N_CATEGORIES} categories, found {len(folders)}")
        cats = []
        for folder in folders:
            cat = category_number(folder.name)
            wavs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav"]
            if len(wavs) != N_SENTENCES:
                raise SystemExit(f"{region}/{folder.name}: expected {N_SENTENCES} wavs, found {len(wavs)}")
            sents = []
            for wav in wavs:
                sent = sentence_number(wav.name)
                sents.append(sent)
                rows.append({
                    "region": region,
                    "category": cat,
                    "sentence": sent,
                    "path": wav,
                    "source_id": wav.relative_to(root).as_posix(),
                })
            if sorted(sents) != list(range(1, N_SENTENCES + 1)):
                raise SystemExit(f"{region}/{folder.name}: sentence numbers {sorted(sents)}")
            cats.append(cat)
        if sorted(cats) != list(range(1, N_CATEGORIES + 1)):
            raise SystemExit(f"{region}: category numbers {sorted(cats)}")
    if len(rows) != N_CLIPS:
        raise SystemExit(f"expected {N_CLIPS} wavs, found {len(rows)}")
    rows.sort(key=lambda r: (r["region"], r["category"], r["sentence"]))
    return rows


def _write_flac(src: Path, dest: Path) -> float:
    import soundfile as sf

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        n_samples = sf.info(str(dest)).frames
    else:
        audio = to_16k_mono(src.read_bytes())
        n_samples = len(audio)
        tmp = dest.with_suffix(".tmp.flac")
        sf.write(str(tmp), audio, SR, format="FLAC", subtype="PCM_16")
        os.replace(tmp, dest)
    return n_samples / SR


def _check_clean(mismatches: dict) -> None:
    present = set(mismatches["regions_present"])
    for region in CLEAN_REGIONS:
        if region not in present:
            raise SystemExit(f"metadata has no rows for {region}")
        n = mismatches["per_region"].get(region, 0)
        if n:
            bad = {f: c for f, c in mismatches["per_folder"].get(region, {}).items() if c}
            sample = mismatches["examples"].get(region, [])
            raise SystemExit(
                f"{region}: {n} metadata rows disagree with dataset_script.xlsx "
                f"(folders {bad}). Example: {sample[:1]}"
            )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="E:/asr_data/uap_dialect/Bangla Regional Voice Dataset")
    p.add_argument("--out_root", default="data")
    p.add_argument("--limit", type=int, default=0, help="stop after this many clips (0 = all 6,650)")
    args = p.parse_args()

    root = Path(args.root)
    xlsx = root / "dataset_script.xlsx"
    meta = root / "metadata.csv"
    if not xlsx.is_file():
        raise SystemExit(f"missing {xlsx}")
    if not meta.is_file():
        raise SystemExit(f"missing {meta}")

    labels = script_labels(xlsx)
    mismatches = metadata_mismatches(meta, labels)
    _check_clean(mismatches)
    clips = discover(root)
    for clip in clips:
        if (clip["category"], clip["sentence"]) not in labels:
            raise SystemExit(f"no script label for {clip['source_id']}")
    if args.limit:
        clips = clips[:args.limit]

    out_root = Path(args.out_root)
    audio_dir = out_root / "external" / "uap_dialect" / "test"
    written = []
    total_s = 0.0
    for i, clip in enumerate(clips, start=1):
        region, cat, sent = clip["region"], clip["category"], clip["sentence"]
        utt_id = f"uap_{region}_{cat:02d}_{sent:02d}"
        dur_s = _write_flac(clip["path"], audio_dir / f"{utt_id}.flac")
        total_s += dur_s
        written.append({
            "utt_id": utt_id,
            "audio_path": f"data/external/uap_dialect/test/{utt_id}.flac",
            "text": labels[(cat, sent)],
            "group": f"{region}_{cat:02d}",
            "source_id": clip["source_id"],
            "duration": round(dur_s, 3),
            "region": region,
            "category": cat,
        })
        if i % 500 == 0:
            print(f"encoded {i}/{len(clips)}", flush=True)
    if len({r["utt_id"] for r in written}) != len(written):
        raise SystemExit("duplicate utt_id")

    manifest = out_root / "external" / "uap_dialect" / "test.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(written, columns=COLUMNS).to_csv(manifest, index=False, encoding="utf-8-sig")

    zip_path = out_root / "modal" / "uap-dialect.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as z:
        for r in written:
            z.write(audio_dir / f"{r['utt_id']}.flac", f"uap-dialect/audio/{r['utt_id']}.flac")
    os.replace(tmp_zip, zip_path)

    per_region = {region: sum(r["region"] == region for r in written) for region in EXPECTED_REGIONS}
    report = {
        "rows": len(written),
        "hours": round(total_s / 3600, 6),
        "per_region": per_region,
        "metadata_mismatches": {
            "per_region": mismatches["per_region"],
            "per_folder": mismatches["per_folder"],
        },
    }
    report_path = manifest.parent / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"rows {report['rows']}, hours {report['hours']:.4f}")
    print("per region", json.dumps(per_region))
    print("metadata mismatch rows", json.dumps(mismatches["per_region"]))
    for region, folders in mismatches["per_folder"].items():
        bad = {f: n for f, n in folders.items() if n}
        if bad:
            print(f"mismatch folders {region}: {len(bad)}")
    print(f"manifest {manifest}")
    print(f"zip {zip_path}")
    if written:
        print("manifest row:", json.dumps(written[0], ensure_ascii=False))


if __name__ == "__main__":
    main()
