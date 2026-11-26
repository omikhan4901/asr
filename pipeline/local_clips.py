#!/usr/bin/env python3
"""
Local copies of the scoring sets from the job zips (the same zips Modal and Kaggle use), for the home GPU.

The raw DL Sprint recordings are not on this PC; the clips exist as zips on the Modal volume
(`modal volume get bangla-asr-ft /zips/<set>.zip`). This script unpacks each zip once into --root and writes a
manifest next to the original one's columns with audio_path pointing at the unpacked clip and start/end emptied
(load_row_audio then reads the whole clip), exactly like modal_finetune.build_manifest. Every row must have its clip.

Score with the original set name so results keep their folder names:
  PYTHONPATH=src .venv/Scripts/python.exe pipeline/eval_zero_shot.py --manifest data/local_clips/splits_fa-dev.csv \
      --set_name splits_fa-dev --model data/release/model ...
"""

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

# set -> original manifest (text, ids, groups come from here, never from the zip)
SETS = {
    "splits_fa-dev": "data/splits_fa/dev.csv",
    "splits_fa-eval": "data/splits_fa/eval.csv",
    "fleurs-test": "data/external/fleurs/test.csv",
    "kathbath-valid": "data/external/kathbath/valid.csv",
    "cv-test": "data/external/cv/test.csv",
}
# Common Voice ships as mp3 in its own zip (built by modal_finetune._cv_zip), named after the original file
ZIP_OVERRIDE = {"cv-test": "data/modal/cv-test-mp3.zip"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zips", default="E:/asr_data/zips")
    p.add_argument("--root", default="E:/asr_data/clips")
    p.add_argument("--out", default="data/local_clips")
    p.add_argument("--sets", default=",".join(SETS))
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets.split(","):
        zpath, root = Path(ZIP_OVERRIDE.get(name, Path(args.zips) / f"{name}.zip")), Path(args.root)
        clip_dir = root / "cv-test-mp3" / "clips" if name == "cv-test" else root / name / "audio"
        if not clip_dir.is_dir():
            with zipfile.ZipFile(zpath) as z:
                z.extractall(root)  # the zip's top folder is <name>/
        df = pd.read_csv(SETS[name], encoding="utf-8-sig")
        if name == "cv-test":
            df["audio_path"] = [str(clip_dir / Path(a).name).replace("\\", "/") for a in df["audio_path"]]
        else:
            df["audio_path"] = [str(clip_dir / f"{u}.flac").replace("\\", "/") for u in df["utt_id"]]
        missing = [a for a in df["audio_path"] if not Path(a).is_file()]
        if missing:
            sys.exit(f"{name}: {len(missing)} of {len(df)} clips missing, e.g. {missing[0]}")
        for col in ("start", "end"):
            if col in df.columns:
                df[col] = None
        dst = out_dir / f"{name}.csv"
        df.to_csv(dst, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(df)} rows -> {dst}")


if __name__ == "__main__":
    main()
