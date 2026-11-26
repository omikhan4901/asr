#!/usr/bin/env python3
"""
Convert a Hugging Face Whisper folder to CTranslate2 float16 weights.

Copies tokenizer.json and whichever of preprocessor_config.json and
processor_config.json exist, so faster-whisper can load the folder.
The output folder name must end in -ct2. An existing output folder is left untouched.

Example:
  .venv/Scripts/python.exe pipeline/convert_ct2.py --model data/release/model --out data/release/model-ct2
"""

import argparse
import sys
from pathlib import Path

COPY_CANDIDATES = ("tokenizer.json", "preprocessor_config.json", "processor_config.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="data/release/model")
    p.add_argument("--out", default="data/release/model-ct2")
    args = p.parse_args()

    model = Path(args.model)
    out = Path(args.out)
    if not model.is_dir():
        raise SystemExit(f"model folder not found: {model}")
    if not out.name.endswith("-ct2"):
        raise SystemExit(f"output folder name must end with -ct2: {out}")
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output folder: {out}")

    copy_files = [name for name in COPY_CANDIDATES if (model / name).is_file()]
    if "tokenizer.json" not in copy_files:
        raise SystemExit(f"{model} has no tokenizer.json")

    import ctranslate2

    converter = ctranslate2.converters.TransformersConverter(str(model), copy_files=copy_files)
    try:
        converter.convert(str(out), quantization="float16", force=False)
    except Exception:
        if out.exists():
            import shutil
            shutil.rmtree(out)
        raise
    copied = ", ".join(copy_files)
    print(f"wrote {out} (float16; copied {copied})")


if __name__ == "__main__":
    sys.exit(main())
