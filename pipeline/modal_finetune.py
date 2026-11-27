#!/usr/bin/env python3
"""
Fine-tuning on Modal: fine-tune with pipeline/11_finetune.py and score with pipeline/eval_zero_shot.py.

Both scripts are the same files as on the RTX 3060, called with the same arguments and the
same manifest paths (so config.json and the results' set names match the local runs). Only
the audio source differs:
  DL Sprint train/dev/eval, FLEURS, Kathbath  clips exported by pipeline/export_kaggle.py
      (16 kHz FLAC; checked bit-identical to the audio load_row_audio reads locally)
  Common Voice  the original mp3 files (resampled in the container exactly as locally;
      a 16-bit export of resampled audio would not be bit-identical)
The Modal manifests are copies of the local ones with audio_path pointing at those files and
start/end emptied; every other column is unchanged.

Volume "bangla-asr-ft":
  /zips/<set>.zip            audio (uploaded once)
  /manifests/...             manifests, laid out so data/splits_fa/* and data/external/* resolve
  /checkpoints/<run>/        fine-tuning runs (resumable), uploaded local runs (LoRA adapter)
  /results/<out>/<set>/<run>/  predictions.jsonl, metrics.json, run_info.json (resumable)
  /hf/                       Hugging Face cache

Jobs (train, score, run) are started with pipeline/modal_launch.py on the deployed app, never with
`modal run --detach`: that keeps a client on this PC waiting, and closing it cancelled every job
(2026-10-10). This file keeps the data transfers (Git Bash, repo root; prefix every command with
PYTHONIOENCODING=utf-8 ./Scripts/modal.exe run):
  pipeline/modal_finetune.py::upload                       audio + manifests (skips zips already there)
  pipeline/modal_finetune.py::upload_run --local checkpoints/m1_lora --run m1_lora [--resume]
  pipeline/modal_finetune.py::pull --run m1_full            (--logs-only: no weights)
  pipeline/modal_finetune.py::pull_results --run m1_full    -> results/modal/finetuned/<set>/m1_full/

Money safety: --budget caps a whole run in dollars (all calls and restarts; spend is tracked on the
volume at the price below). Before the cap the job gets one Ctrl+C: training finishes its step,
saves and exports partial/ (a scorable model); scoring keeps every finished batch. At the cap the
job is killed; training keeps its last periodic checkpoint (every 100 steps), scoring its finished
batches. Run the same command again with a higher --budget to continue.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

import modal

APP = "bangla-asr-finetune"
VOLUME = "bangla-asr-ft"
GPU = "A100-40GB"  # full AdamW state of Whisper-medium (~12 GB) + activations fit; one GPU type for all fine-tuning rows
TUGSTUGI = "bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium"
# Cost per hour of one container (modal.com/pricing, 2026-10-10): A100 40 GB $2.10 + 4 physical cores x $0.047
# + 24 GiB x $0.008. Used only for the budget cap; the Modal dashboard shows the billed amount.
RATE_PER_H = 2.10 + 4 * 0.047 + 24 * 0.008
RESERVE_MIN = 15  # minutes kept back for the last dev check, the checkpoint save and the partial/ export
# Billed but invisible to the in-container clock: container start/stop, image pull, unpacking before the
# clock starts. 2026-10-10: the dashboard showed ~$2 more than the spend files after ~20 starts (~$0.10 each);
# every call books this much extra up front, so the cap errs on the safe side.
STARTUP_DOLLARS = 0.15

# Private Hugging Face dataset repo: the hand-over point between Modal accounts, Kaggle and this PC
# (models under models/<run>/, audio zips under zips/, manifests under manifests/, scores under results/).
HUB = "OmiKhan/bangla-asr-hub"
HF_SECRET = "huggingface"  # Modal secret holding HF_TOKEN (write access to HUB, read access to Kathbath/Shrutilipi)
CPU_RATE_PER_H = 2 * 0.047 + 8 * 0.008  # data jobs: 2 cores + 8 GiB, no GPU (~$0.16/h)

# Training sources: manifest (as seen in the container) and the audio zips it needs (DL Sprint dev always added).
TRAIN_SOURCES = {
    "dlsprint": ("data/splits_fa/train_clean.csv", ["splits_fa-train"]),
    "cv": ("data/splits_fa/matrix/cv-train.csv", ["cv-train"]),
    "kathbath": ("data/splits_fa/matrix/kathbath-train.csv", ["kathbath-train"]),
    "shrutilipi": ("data/splits_fa/matrix/shrutilipi-train.csv", ["shrutilipi-train"]),
    "merged": ("data/splits_fa/matrix/m5-merged.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train"]),
    # M6 = M5's clips with harmonized spelling (pipeline/data/harmonize_m6.py; manifest via the hub + from_hf)
    "harmonized": ("data/splits_fa/matrix/m6-harmonized.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train"]),
    # final model: M5's recipe on every hour of the four corpora (156 h), then + OpenSLR 53 (~144 h, joined clips)
    "m5full": ("data/splits_fa/matrix/m5-full.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train"]),
    "m5_300": ("data/splits_fa/matrix/m5-300.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train", "openslr53-train"]),
    # number fix (v1.1): m5-300 clips with digits rewritten as spoken words + number-word clips + other clips
    # (numbers_align_remote, numbers_mix_remote); trained from the released model, --model OmiKhan/bangla-asr-whisper-medium
    "numbers": ("data/splits_fa/matrix/numbers-v1.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train", "openslr53-train"]),
    # v1.2: the same number clips, filler rebalanced to m5-300's source shares (v1.1's mix was 73% OpenSLR)
    "numbers2": ("data/splits_fa/matrix/numbers-v2.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train", "openslr53-train"]),
    # retrain v2: M5-300 + number fix + extra Kathbath/Shrutilipi, PLAN §13
    "retrain_v2": ("data/splits_fa/matrix/retrain-v2.csv", ["splits_fa-train", "cv-train", "kathbath-train", "shrutilipi-train", "openslr53-train", "kathbath-full"]),
    # Bangladeshi-only ~630 h (PROGRESS §109)
    "bd630": ("data/splits_fa/matrix/bd-630.csv", ["splits_fa-train", "openslr53-all", "subakko-train", "banglabox-gte", "regspeech12-train"]),
}
REMOTE_PROJ, WORK = "/root/proj", "/root/work"

# set -> local zip, local manifest, manifest path under /vol/manifests, audio kind.
# /vol/manifests is mounted as data/splits_fa, /vol/manifests/external as data/external, so every
# manifest keeps its local path (eval_zero_shot.py names results after it: splits_fa-eval, fleurs-test, ...).
SETS = {
    "splits_fa-train": ("data/kaggle_hishab/zips/splits_fa-train.zip", "data/splits_fa/train_clean.csv", "train_clean.csv", "flac"),
    "splits_fa-dev": ("data/kaggle_hishab/zips/splits_fa-dev.zip", "data/splits_fa/dev.csv", "dev.csv", "flac"),
    "splits_fa-eval": ("data/kaggle_hishab/zips/splits_fa-eval.zip", "data/splits_fa/eval.csv", "eval.csv", "flac"),
    "fleurs-test": ("data/kaggle_hishab/zips/fleurs-test.zip", "data/external/fleurs/test.csv", "external/fleurs/test.csv", "flac"),
    "kathbath-valid": ("data/kaggle_hishab/zips/kathbath-valid.zip", "data/external/kathbath/valid.csv", "external/kathbath/valid.csv", "flac"),
    "cv-test": ("data/modal/cv-test-mp3.zip", "data/external/cv/test.csv", "external/cv/test.csv", "mp3"),
    "subakko-test": ("data/modal/subakko-test.zip", "data/external/subakko/test.csv", "external/subakko/test.csv", "flac"),
    "banspeech-test": ("data/modal/banspeech-test.zip", "data/external/banspeech/test.csv", "external/banspeech/test.csv", "flac"),
    "regspeech12-unseen": ("data/modal/regspeech12-unseen.zip", "data/external/regspeech12/unseen.csv", "external/regspeech12/unseen.csv", "flac"),
    "regspeech12-seen": ("data/modal/regspeech12-seen.zip", "data/external/regspeech12/seen.csv", "external/regspeech12/seen.csv", "flac"),
    "uap-dialect": ("data/modal/uap-dialect.zip", "data/external/uap_dialect/test.csv", "external/uap_dialect/test.csv", "flac"),
}
TRAIN_SETS = ["splits_fa-train", "splits_fa-dev"]
TEST_SETS = ["splits_fa-dev", "splits_fa-eval", "fleurs-test", "kathbath-valid", "cv-test"]  # the runners' order

app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
# Same library versions as the local venv (run_info.json records them).
# ctranslate2 4.9.1's Linux wheel dlopens libcublas.so.12 (python/tools/prepare_build_environment_linux.sh
# at tag v4.9.1: CUDA 12.8, -DWITH_CUDNN=OFF -DCUDA_DYNAMIC_LOADING=ON; src/cuda/cublas_stub.cc).
# Whisper conv1d in that build is the pure CUDA kernel (src/ops/conv1d_gpu.cu), so cuDNN is not linked.
# torch 2.13.0 on PyPI depends on cuda-toolkit==13.0.3 and nvidia-cudnn-cu13, which install
# libcublas.so.13 and libnvJitLink.so.13 under nvidia/cu13/lib, not the .12 sonames. The CUDA 12
# wheels below sit beside those and are put on LD_LIBRARY_PATH only for run_remote.
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.13.0", "transformers==5.15.0", "peft==0.21.2", "accelerate==1.14.0",
                 "safetensors==0.8.0", "numpy==2.5.2", "pandas==3.0.5", "soundfile==0.14.0",
                 "rapidfuzz==3.14.5", "jiwer==4.0.0", "librosa==1.0.0", "soxr==1.1.0", "tqdm==4.70.0",
                 "faster-whisper==1.2.1", "ctranslate2==4.9.1",
                 "nvidia-cublas-cu12==12.8.4.1", "nvidia-nvjitlink-cu12==12.8.93")
    .env({"PYTHONPATH": f"{REMOTE_PROJ}/src", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
          "HF_HOME": "/vol/hf", "TQDM_MININTERVAL": "30"})
    .add_local_dir("src/bangla_asr", f"{REMOTE_PROJ}/src/bangla_asr", ignore=["**/__pycache__"])
    .add_local_file("pipeline/11_finetune.py", f"{REMOTE_PROJ}/pipeline/11_finetune.py")
    .add_local_file("pipeline/checkpoint_to_model.py", f"{REMOTE_PROJ}/pipeline/checkpoint_to_model.py")
    .add_local_file("pipeline/eval_zero_shot.py", f"{REMOTE_PROJ}/pipeline/eval_zero_shot.py")
    .add_local_file("pipeline/eval_context.py", f"{REMOTE_PROJ}/pipeline/eval_context.py")
    .add_local_file("pipeline/stream_sim.py", f"{REMOTE_PROJ}/pipeline/stream_sim.py")
    .add_local_file("pipeline/convert_ct2.py", f"{REMOTE_PROJ}/pipeline/convert_ct2.py")
    .add_local_file("pipeline/modal_cmds.py", f"{REMOTE_PROJ}/pipeline/modal_cmds.py")
    .add_local_file("analysis/context_errors.py", f"{REMOTE_PROJ}/analysis/context_errors.py")
    # Originals, start column kept. The volume copies (data/splits_fa via _prepare) have start/end emptied.
    .add_local_file("data/splits_fa/dev.csv", f"{REMOTE_PROJ}/data/splits_fa/dev.csv")
    .add_local_file("data/splits_fa/eval.csv", f"{REMOTE_PROJ}/data/splits_fa/eval.csv")
    # Word times for a later whole-recording script. data/ is gitignored; these mount from this machine at deploy.
    .add_local_dir("data/processed_fa/words", f"{REMOTE_PROJ}/data/processed_fa/words")
)
# CPU-only image for moving and preparing data (no torch; a separate image so the GPU image stays cached).
data_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("huggingface_hub==1.27.0", "hf_xet==1.6.0", "numpy==2.5.2", "pandas==3.0.5", "pyarrow==25.0.1",
                 "soundfile==0.14.0", "librosa==1.0.0", "soxr==1.1.0", "tqdm==4.70.0")
    .env({"PYTHONPATH": f"{REMOTE_PROJ}/src", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
          "HF_HOME": "/vol/hf_data", "TQDM_MININTERVAL": "30"})
    .add_local_dir("src/bangla_asr", f"{REMOTE_PROJ}/src/bangla_asr", ignore=["**/__pycache__"])
    .add_local_dir("pipeline/data", f"{REMOTE_PROJ}/pipeline/data", ignore=["**/__pycache__"])
)
CPU_FN = dict(image=data_image, cpu=2, memory=8192, volumes={"/vol": vol}, secrets=[modal.Secret.from_name(HF_SECRET)])
# Number fix (pipeline/data/verbalize_numbers.py): MMS_FA forced alignment needs torchaudio + uroman; its own image so
# the training image stays cached. torch/torchaudio 2.11 = the versions the script was tested with on the RTX 3060.
align_image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.11.0", "torchaudio==2.11.0", "uroman==1.3.1.1", "numpy==2.5.2", "pandas==3.0.5",
                 "soundfile==0.14.0", "librosa==1.0.0", "soxr==1.1.0", "rapidfuzz==3.14.5", "jiwer==4.0.0",
                 "huggingface_hub==1.27.0",  # rapidfuzz + jiwer: bangla_asr.common.variants -> metrics
                 "transformers==5.15.0", "accelerate==1.14.0", "safetensors==0.8.0")  # the judge (judge_numbers.py)
    .env({"PYTHONPATH": f"{REMOTE_PROJ}/src", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
          "TORCH_HOME": "/vol/torch", "HF_HOME": "/vol/hf", "TRANSFORMERS_VERBOSITY": "error"})
    .add_local_dir("src/bangla_asr", f"{REMOTE_PROJ}/src/bangla_asr", ignore=["**/__pycache__"])
    .add_local_dir("pipeline/data", f"{REMOTE_PROJ}/pipeline/data", ignore=["**/__pycache__"])
)
NUMBERS_SETS = ["splits_fa-train", "openslr53-train"]  # the only sources whose text has digits
DEFAULT_NUMBERS_MANIFEST = "data/splits_fa/matrix/m5-300.csv"
SOURCE_ZIP = {"train_clean": "splits_fa-train"}


def _manifest_on_vol(manifest: str) -> Path:
    parts = Path(manifest).parts
    if "splits_fa" in parts:
        i = parts.index("splits_fa")
        return Path("/vol/manifests").joinpath(*parts[i + 1:])
    if "external" in parts:
        i = parts.index("external")
        return Path("/vol/manifests/external").joinpath(*parts[i + 1:])
    return Path("/vol") / manifest


def _sets_from_manifest(manifest: str, zips: str = "") -> list[str]:
    """Audio zips a numbers job needs: --zips, else the manifest's source column, else NUMBERS_SETS."""
    if zips:
        return [s.strip() for s in zips.split(",") if s.strip()]
    if not manifest or manifest == DEFAULT_NUMBERS_MANIFEST:
        return list(NUMBERS_SETS)
    import pandas as pd

    path = _manifest_on_vol(manifest)
    if not path.is_file():
        return list(NUMBERS_SETS)
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "source" not in df.columns:
        return list(NUMBERS_SETS)
    return sorted({SOURCE_ZIP.get(str(s), str(s)) for s in df["source"].dropna().unique()})


# ---------------------------------------------------------------- local side: data

def _cv_zip(manifest: str, dst: str):
    """Zip the original Common Voice mp3s of the test manifest (stored, mp3 is already compressed)."""
    import pandas as pd

    if Path(dst).exists():
        return
    df = pd.read_csv(manifest, encoding="utf-8-sig")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(dst + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        for p in df["audio_path"]:
            z.write(p, f"cv-test-mp3/clips/{Path(p).name}")
    tmp.replace(dst)
    print(f"built {dst} ({Path(dst).stat().st_size / 1e9:.2f} GB, {len(df)} mp3)")


def build_manifest(set_name: str, out: Path) -> Path:
    """Modal copy of one manifest: audio_path -> the uploaded file, start/end emptied; checked against the zip."""
    import pandas as pd

    zpath, src, _, kind = SETS[set_name]
    df = pd.read_csv(src, encoding="utf-8-sig")
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith("." + kind)]
    if kind == "flac":
        have, want = {Path(n).stem for n in names}, list(df["utt_id"])
        df["audio_path"] = [f"data/clips/{set_name}/audio/{u}.flac" for u in df["utt_id"]]
    else:
        have, want = {Path(n).name for n in names}, [Path(p).name for p in df["audio_path"]]
        df["audio_path"] = [f"data/clips/cv-test-mp3/clips/{Path(p).name}" for p in df["audio_path"]]
    missing = set(want) - have
    if missing or len(have) != len(df):
        sys.exit(f"{zpath} does not match {src}: {len(missing)} files missing, {len(have)} in zip vs {len(df)} rows")
    for col in ("start", "end"):  # whole clip: load_row_audio falls back to load_audio
        if col in df.columns:
            df[col] = None
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{set_name}: {len(df)} rows ({kind})")
    return out


def _exists(path):
    try:
        vol.listdir(path)
        return True
    except Exception:
        return False


@app.local_entrypoint()
def upload():
    """Upload every set's audio (zips already on the volume with the same size are skipped) and all manifests."""
    import tempfile

    _cv_zip(SETS["cv-test"][1], SETS["cv-test"][0])
    have = {e.path.strip("/"): e.size for e in vol.listdir("/zips")} if _exists("/zips") else {}
    with tempfile.TemporaryDirectory() as tmp:
        manifests = {s: build_manifest(s, Path(tmp) / SETS[s][2]) for s in SETS}
        with vol.batch_upload(force=True) as batch:
            for s, m in manifests.items():
                batch.put_file(str(m), f"/manifests/{SETS[s][2]}")
            for s, (local, *_) in SETS.items():
                size = Path(local).stat().st_size
                if have.get(f"zips/{s}.zip") == size:
                    print(f"{s}.zip already on the volume, skipped")
                    continue
                print(f"uploading {local} ({size / 1e9:.2f} GB); this can take a while")
                batch.put_file(local, f"/zips/{s}.zip")
    print("done:", [(e.path, round(e.size / 1e9, 2)) for e in vol.listdir("/zips")])


@app.local_entrypoint()
def upload_set(set_name: str):
    """Upload one set's zip (skip if the same size is already on the volume) and its manifest."""
    import tempfile

    if set_name not in SETS:
        sys.exit(f"unknown set {set_name}; choose from {list(SETS)}")
    have = {e.path.strip("/"): e.size for e in vol.listdir("/zips")} if _exists("/zips") else {}
    with tempfile.TemporaryDirectory() as tmp:
        manifest = build_manifest(set_name, Path(tmp) / SETS[set_name][2])
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(manifest), f"/manifests/{SETS[set_name][2]}")
            local = SETS[set_name][0]
            size = Path(local).stat().st_size
            if have.get(f"zips/{set_name}.zip") == size:
                print(f"{set_name}.zip already on the volume, skipped")
            else:
                print(f"uploading {local} ({size / 1e9:.2f} GB); this can take a while")
                batch.put_file(local, f"/zips/{set_name}.zip")


def _upload_local(zip_path: str, manifest: str, name: str):
    """Put a zip + manifest that are not in SETS on the volume (regspeech12-train from E:)."""
    zp, mp = Path(zip_path), Path(manifest)
    if not zp.is_file():
        sys.exit(f"zip not found: {zp}")
    if not mp.is_file():
        sys.exit(f"manifest not found: {mp}")
    have = {e.path.strip("/"): e.size for e in vol.listdir("/zips")} if _exists("/zips") else {}
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(mp), f"/manifests/matrix/{name}.csv")
        size = zp.stat().st_size
        if have.get(f"zips/{name}.zip") == size:
            print(f"{name}.zip already on the volume, skipped")
        else:
            print(f"uploading {zp} ({size / 1e9:.2f} GB) -> /zips/{name}.zip")
            batch.put_file(str(zp), f"/zips/{name}.zip")
    print(f"uploaded manifest /manifests/matrix/{name}.csv")


def _upload_list(manifest: str, name: str = ""):
    """Upload one training-list CSV to /manifests/matrix/."""
    mp = Path(manifest)
    if not mp.is_file():
        sys.exit(f"manifest not found: {mp}")
    stem = name or mp.stem
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(mp), f"/manifests/matrix/{stem}.csv")
    print(f"uploaded {mp} -> /manifests/matrix/{stem}.csv")


@app.local_entrypoint()
def upload_local(zip_path: str, manifest: str, name: str):
    """Upload a zip + manifest that are not in SETS (e.g. regspeech12-train from E:)."""
    _upload_local(zip_path, manifest, name)


@app.local_entrypoint()
def upload_manifest(manifest: str, name: str = ""):
    """Upload a single training list to /manifests/matrix/."""
    _upload_list(manifest, name)


@app.local_entrypoint()
def upload_run(local: str, run: str, resume: bool = False):
    """Upload a local run to /checkpoints/<run>/. Default: a finished run (final/ + logs) for scoring.
    --resume: an unfinished run with its checkpoint/, to continue training on Modal with
    train --run <run> (same recipe; 11_finetune.py resumes from the saved step, optimizer and data position)."""
    root = Path(local)
    if resume:
        if not (root / "checkpoint" / "state.pt").exists():
            sys.exit(f"{root}/checkpoint/state.pt not found: stop the local run with Ctrl+C first (it saves)")
        if _exists(f"/checkpoints/{run}/checkpoint"):
            sys.exit(f"/checkpoints/{run}/checkpoint already exists on the volume; not overwriting it")
        skip = ("checkpoint.old", "checkpoint.tmp", "final", "partial")
    else:
        if not (root / "final").exists():
            sys.exit(f"{root}/final not found: the run has not finished (use --resume, or checkpoint_to_model.py)")
        skip = ("checkpoint", "checkpoint.old", "checkpoint.tmp")
    files = [p for p in root.rglob("*") if p.is_file() and p.relative_to(root).parts[0] not in skip]
    with vol.batch_upload(force=True) as batch:
        for p in files:
            batch.put_file(str(p), f"/checkpoints/{run}/{p.relative_to(root).as_posix()}")
    print(f"uploaded {len(files)} files ({sum(p.stat().st_size for p in files) / 1e6:.0f} MB) -> /checkpoints/{run}/")


# ---------------------------------------------------------------- remote side

def _prepare(sets: list[str]):
    """Unpack the needed audio to local disk (fast reads) and lay out the working dir like the repo."""
    import os

    work, clips = Path(WORK), Path("/tmp/clips")
    (work / "data").mkdir(parents=True, exist_ok=True)
    for s in sets:
        folder = clips / ("cv-test-mp3" if s == "cv-test" else s)
        if not folder.exists():
            with zipfile.ZipFile(f"/vol/zips/{s}.zip") as z:
                z.extractall(clips)
            print(f"unpacked {s}: {sum(1 for _ in folder.rglob('*.*'))} files")
    for link, target in [(work / "data" / "clips", clips), (work / "data" / "splits_fa", Path("/vol/manifests")),
                         (work / "data" / "external", Path("/vol/manifests/external")),
                         (work / "checkpoints", Path("/vol/checkpoints")), (work / "results", Path("/vol/results"))]:
        Path(target).mkdir(parents=True, exist_ok=True)
        if not link.exists():
            os.symlink(target, link)


def _supervise(cmds: list[list[str]], spend_file: Path, budget: float, launch: dict | None, label: str) -> tuple[int, bool]:
    """Run commands one after another under a dollar cap for the whole run (earlier calls count):
    one Ctrl+C before the cap (clean stop), kill at the cap. Returns (last exit code, hard stopped)."""
    import json
    import signal
    import threading
    import time

    before = (json.loads(spend_file.read_text())["dollars"] if spend_file.exists() else 0.0) + STARTUP_DOLLARS
    t0 = time.time()
    spent = lambda: before + (time.time() - t0) / 3600 * RATE_PER_H  # noqa: E731
    soft = budget - RESERVE_MIN / 60 * RATE_PER_H
    if spent() >= soft:
        sys.exit(f"{label}: ${before:.2f} already spent of a ${budget:.2f} budget (clean stop at ${soft:.2f}). "
                 f"Pass a higher --budget to continue.")
    spend_file.parent.mkdir(parents=True, exist_ok=True)
    if launch:  # the container has no git: record which local commit launched this call
        with spend_file.with_name(spend_file.stem + "_launches.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**launch, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "budget": budget,
                                 "spent_before": round(before, 4), "commands": cmds}) + "\n")
    print(f"{label}: budget ${budget:.2f}, ${before:.2f} spent before; clean stop at ${soft:.2f}, hard stop at "
          f"${budget:.2f} (${RATE_PER_H:.2f}/h for {GPU} + 4 cores + 24 GiB)", flush=True)

    state = {"child": None, "soft": False, "hard": False}

    def stop(*_):
        if not state["soft"]:
            state["soft"] = True
            if state["child"] is not None:
                state["child"].send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, stop)  # Modal preemption interrupts the container: save, then exit
    signal.signal(signal.SIGTERM, stop)

    def watchdog():
        while True:
            spend_file.write_text(json.dumps({"dollars": round(spent(), 4), "rate_per_h": RATE_PER_H}))
            if spent() >= soft and not state["soft"]:
                print(f"[budget] ${spent():.2f} spent: stopping cleanly", flush=True)
                stop()
            if spent() >= budget and not state["hard"]:
                state["hard"] = True
                print(f"[budget] ${spent():.2f} spent: hard stop", flush=True)
                if state["child"] is not None:
                    state["child"].kill()
            time.sleep(10)

    threading.Thread(target=watchdog, daemon=True).start()
    code = 0
    for cmd in cmds:
        if state["soft"]:
            break
        print("$", " ".join(cmd), flush=True)
        # Own session: a signal sent to the whole container must not reach the child twice
        # (a second Ctrl+C makes 11_finetune.py quit without saving); stop() forwards exactly one.
        state["child"] = subprocess.Popen(cmd, cwd=WORK, start_new_session=True)
        code = state["child"].wait()
        vol.commit()
        if code != 0:
            break
    spend_file.write_text(json.dumps({"dollars": round(spent(), 4), "rate_per_h": RATE_PER_H}))
    vol.commit()
    print(f"{label}: exit code {code} | spent about ${spent():.2f} of ${budget:.2f}", flush=True)
    return code, state["hard"]


def _run_finetune(method: str, run: str, extra: list[str], budget: float, launch: dict | None,
                  source: str = "dlsprint") -> int:
    manifest, sets = TRAIN_SOURCES[source]
    _prepare(sets + ["splits_fa-dev"])
    out_dir = f"checkpoints/{run}"
    cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/11_finetune.py", "--method", method,
           "--train_manifest", manifest, "--dev_manifest", "data/splits_fa/dev.csv",
           "--out_dir", out_dir, "--num_workers", "4", *extra]
    code, hard = _supervise([cmd], Path("/vol") / out_dir / "modal_spend.json", budget, launch, run)
    if code != 0 and not hard and (Path(WORK) / out_dir / "checkpoint" / "state.pt").exists():
        # Stopped early: also leave a scorable model, so the work done is usable even if nothing runs again.
        subprocess.run([sys.executable, f"{REMOTE_PROJ}/pipeline/checkpoint_to_model.py", "--out_dir", out_dir], cwd=WORK)
        vol.commit()
    print("0 = finished (final/); 3 = stopped early and saved (partial/); run again (higher --budget) to continue")
    return code


GPU_FN = dict(image=image, gpu=GPU, cpu=4, memory=24576, volumes={"/vol": vol})


@app.function(**GPU_FN, timeout=12 * 3600)
def train_remote(method: str, run: str, extra: list[str], budget: float, launch: dict, source: str = "dlsprint") -> int:
    return _run_finetune(method, run, extra, budget, launch, source)


@app.function(**GPU_FN, timeout=40 * 60)
def smoke_remote(method: str, launch: dict) -> int:
    # Fresh smoke dir each time; no --max_minutes: the budget watchdog stops it (clean stop at ~$0.88,
    # about 21 min after start), so the smoke test also exercises the stop path and the partial/ export.
    subprocess.run(["rm", "-rf", f"/vol/checkpoints/smoke_{method}"])
    extra = ["--dev_limit", "64", "--eval_every", "40", "--memory_probe"]
    if method == "distill":
        # --student_layers is required. The teacher is v1.0, not 11_finetune.py's tugstugi default.
        extra = ["--student_layers", "2", "--model", "OmiKhan/bangla-asr-whisper-medium",
                 "--teacher", "OmiKhan/bangla-asr-whisper-medium", *extra]
    return _run_finetune(method, f"smoke_{method}", extra, 1.5, launch)


@app.function(**GPU_FN, timeout=12 * 3600)
def score_remote(run: str, model: str, adapter: str, sets: list[str], out: str, budget: float, launch: dict) -> int:
    _prepare(sets)
    cmds = []
    for s in sets:
        cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/eval_zero_shot.py", "--manifest", SETS[s][1],
               "--model", model, "--name", run, "--out_dir", f"results/{out}", "--batch_size", "8"]
        cmds.append(cmd + (["--adapter", adapter] if adapter else []))
    code, _ = _supervise(cmds, Path("/vol/results") / out / "_spend" / f"{run}.json", budget, launch, f"score {run}")
    print("0 = all sets scored; otherwise run again (higher --budget): finished sets and batches are kept")
    return code


def _ct2_cuda_libs() -> None:
    """Point later child processes at CUDA 12 cuBLAS. Does not change the process-wide path for training:
    run_remote is the only caller. torch's CUDA 13 libs stay under nvidia/cu13 and are not added here."""
    import os
    import site

    roots: list[str] = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    extra = []
    for sp in roots:
        cublas = Path(sp) / "nvidia" / "cublas" / "lib"
        jit = Path(sp) / "nvidia" / "nvjitlink" / "lib"
        if any(cublas.glob("libcublas.so.12*")):
            extra.append(str(cublas))
        if any(jit.glob("libnvJitLink.so.12*")):
            extra.append(str(jit))
    if not extra:
        return
    old = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(extra + ([old] if old else []))


def _unzip_longform() -> None:
    """longform-eval.zip's top folder is longform-eval/ (audio/*.flac, annotation/*.txt). Unpack into the work dir."""
    dest = Path(WORK) / "longform-eval"
    if dest.exists():
        return
    with zipfile.ZipFile("/vol/zips/longform-eval.zip") as z:
        z.extractall(WORK)
    if not dest.is_dir():
        sys.exit("longform-eval.zip did not unpack to longform-eval/ in the work dir")
    print(f"unpacked longform-eval: {sum(1 for _ in dest.rglob('*.*'))} files")


def _link_repo_dirs() -> None:
    """So a command written for the repo root can see scripts and word times. data/splits_fa stays the volume symlink."""
    import os

    work = Path(WORK)
    for name in ("pipeline", "analysis"):
        link = work / name
        if not link.exists():
            os.symlink(Path(REMOTE_PROJ) / name, link)
    words = Path(REMOTE_PROJ) / "data" / "processed_fa"
    dest = work / "data" / "processed_fa"
    if words.is_dir() and not dest.exists():
        os.symlink(words, dest, target_is_directory=True)


def _ensure_v1_ct2() -> None:
    """Hub v1.0 (HF) -> /vol/models/v1-ct2, once. convert_ct2.py refuses to overwrite and requires a -ct2 name."""
    import os
    import shutil
    import tempfile

    final = Path("/vol/models/v1-ct2")
    if (final / "model.bin").is_file():
        return
    _ct2_cuda_libs()
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.parent / "v1-partial-ct2"
    if staging.exists():
        shutil.rmtree(staging)
    with tempfile.TemporaryDirectory(prefix="v1hf-") as tmp:
        from huggingface_hub import snapshot_download

        local = snapshot_download("OmiKhan/bangla-asr-whisper-medium", local_dir=str(Path(tmp) / "hf"))
        subprocess.run([sys.executable, f"{REMOTE_PROJ}/pipeline/convert_ct2.py",
                        "--model", local, "--out", str(staging)], cwd=REMOTE_PROJ, check=True)
    if final.exists():
        shutil.rmtree(final)
    os.replace(staging, final)
    vol.commit()


@app.function(**GPU_FN, timeout=12 * 3600)
def run_remote(run: str, cmds: list[str], sets: list[str], out: str, budget: float, launch: dict) -> int:
    """Prepare sets, make v1.0 available as CTranslate2, run each command under the budget watchdog.
    Outputs under results/<out>/ land on the volume the same way as score_remote (work dir symlink + commit)."""
    sys.path.insert(0, f"{REMOTE_PROJ}/pipeline")
    from modal_cmds import argv_for, expand_command

    _ct2_cuda_libs()
    _prepare([s for s in sets if s != "longform-eval"])
    if "longform-eval" in sets:
        _unzip_longform()
    _link_repo_dirs()
    _ensure_v1_ct2()
    manifests = {name: spec[1] for name, spec in SETS.items()}
    argv = [argv_for(expand_command(c, manifests), python=sys.executable, root=REMOTE_PROJ) for c in cmds]
    code, _ = _supervise(argv, Path("/vol/results") / out / "_spend" / f"{run}.json", budget, launch, f"run {run}")
    print("0 = every command finished; otherwise run again (higher --budget): finished commands are kept")
    return code


# ---------------------------------------------------------------- local entry points

SHIPPED = ["src/bangla_asr", "src/bangla_asr/streaming", "pipeline/11_finetune.py", "pipeline/checkpoint_to_model.py",
           "pipeline/eval_zero_shot.py", "pipeline/eval_context.py", "pipeline/stream_sim.py",
           "pipeline/convert_ct2.py",
           "pipeline/modal_cmds.py", "pipeline/modal_finetune.py", "pipeline/data", "pipeline/kaggle_jobs.py",
           "pipeline/03_generate_nbest.py", "pipeline/rescore_nbest.py",
           "analysis/context_errors.py"]  # the code Modal runs


def _git_state() -> dict:
    """Local commit and whether the files shipped to Modal differ from it (run_info.json cannot see git there)."""
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty_shipped": bool(git("status", "--porcelain", "--", *SHIPPED))}


def _download(entries, base: str, dest: Path, skip=lambda rel: False) -> int:
    got = 0
    for e in entries:
        rel = e.path.strip("/")[len(base) + 1:]
        if skip(rel):
            continue
        f = dest / rel
        if f.exists() and f.stat().st_size == e.size:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_name(f.name + ".part")
        with part.open("wb") as fh:
            for chunk in vol.read_file(e.path):
                fh.write(chunk)
        part.replace(f)
        got += e.size
        print(f"  {rel} ({e.size / 1e6:.1f} MB)")
    return got


@app.local_entrypoint()
def pull(run: str, with_checkpoint: bool = False, logs_only: bool = False):
    """Download a training run to checkpoints/modal/<run>/: logs + final/ (or partial/); checkpoint/ only if asked
    or if no scorable model exists. Files already downloaded with the right size are skipped (resumable)."""
    from modal.volume import FileEntryType

    base = f"checkpoints/{run}"
    entries = [e for e in vol.listdir(base, recursive=True) if e.type == FileEntryType.FILE]
    names = {e.path.strip("/")[len(base) + 1:] for e in entries}
    has_model = any(n.startswith(("final/", "partial/")) for n in names)
    keep_ck = with_checkpoint or not has_model

    def skip(rel):
        if rel.startswith(("checkpoint.tmp/", "checkpoint.old/")) or (rel.startswith("checkpoint/") and not keep_ck):
            return True
        return logs_only and "/" in rel and not rel.startswith("dev_predictions/")

    dest = Path("checkpoints/modal") / run
    got = _download(entries, base, dest, skip)
    print(f"downloaded {got / 1e9:.2f} GB -> {dest}" + ("" if has_model else
          "  (no final/ or partial/: make one with  pipeline/checkpoint_to_model.py --out_dir " + str(dest) + ")"))


@app.local_entrypoint()
def pull_results(run: str, out: str = "finetuned"):
    """Download a run's scores (every set) to results/modal/<out>/<set>/<run>/ (small files)."""
    from modal.volume import FileEntryType

    base = f"results/{out}"
    entries = [e for e in vol.listdir(base, recursive=True) if e.type == FileEntryType.FILE
               and (f"/{run}/" in "/" + e.path.strip("/") + "/" or e.path.strip("/").endswith(f"_spend/{run}.json"))]
    got = _download(entries, base, Path("results/modal") / out)
    print(f"downloaded {got / 1e6:.1f} MB -> results/modal/{out}/")


# ---------------------------------------------------------------- Hugging Face hub (CPU only, no GPU)
# Run with  PYTHONIOENCODING=utf-8 ./Scripts/modal.exe run pipeline/modal_finetune.py::<name> [...]
# (each finishes in minutes; keep the window open until it prints "done").

def _finish(code: int):
    """End a local entrypoint: quiet on success (sys.exit(0) makes Modal print a scary 'uncaught exception')."""
    if code:
        sys.exit(code)


HUB_PRESETS = {  # volume path -> path in HUB
    "data": [("zips", "zips"), ("manifests", "manifests")],
    "models": [("checkpoints/m1_full/final", "models/m1_full"), ("checkpoints/m1_lora/final", "models/m1_lora")],
    "results": [("results/zeroshot", "results/zeroshot"), ("results/finetuned", "results/finetuned")],
}


@app.function(**CPU_FN, timeout=90 * 60)
def to_hf_remote(pairs: list[list[str]], dry: bool, code: bytes = b"", commit: str = "") -> int:
    import os

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    if not dry:
        api.create_repo(HUB, repo_type="dataset", private=True, exist_ok=True)
    if code and not dry:  # the code Kaggle runs (the GitHub repo is private): src/ + pipeline/ at this commit
        api.upload_file(repo_id=HUB, repo_type="dataset", path_or_fileobj=code, path_in_repo=f"code/{commit}.tar.gz")
        api.upload_file(repo_id=HUB, repo_type="dataset", path_or_fileobj=commit.encode(), path_in_repo="code/latest.txt")
        print(f"code/{commit}.tar.gz ({len(code) / 1e6:.1f} MB) = code/latest.txt", flush=True)
    for src, dst in pairs:
        root = Path("/vol") / src
        if root.is_file():  # one file (--files): same path in HUB
            print(f"{src} -> {HUB}/{dst}: {root.stat().st_size / 1e9:.2f} GB", flush=True)
            if not dry:
                api.upload_file(repo_id=HUB, repo_type="dataset", path_or_fileobj=str(root), path_in_repo=dst,
                                commit_message=f"{src} from the Modal volume")
            continue
        files = [p for p in root.rglob("*") if p.is_file() and p.name not in ("state.pt",) and "_spend" not in p.parts
                 and not p.name.endswith((".tmp", ".part"))]
        size = sum(p.stat().st_size for p in files)
        print(f"{src} -> {HUB}/{dst}: {len(files)} files, {size / 1e9:.2f} GB", flush=True)
        if not dry and files:
            api.upload_folder(repo_id=HUB, repo_type="dataset", folder_path=str(root), path_in_repo=dst,
                              ignore_patterns=["**/_spend/**", "*.tmp", "*.part"],
                              commit_message=f"{src} from the Modal volume")
    print("done", flush=True)
    return 0


@app.local_entrypoint()
def to_hf(what: str = "data,models,results", run: str = "", which: str = "final", dry: bool = False, files: str = ""):
    """Copy volume folders to the private HUB repo, plus the code of the current commit (Kaggle runs it).
    --what: comma list of data, models, results, code (--what code sends only the code);
    --run m2_cv: only that run's final/ model (-> models/m2_cv); --which best: its best/ model instead
    (-> models/m2_cv_best, from --keep_best). --files zips/a.zip,manifests/matrix/b.csv: only those volume files,
    same paths in HUB (moving a training set to another account; pull it there with from_hf). --dry: list only."""
    if files:
        pairs = [[f, f] for f in files.split(",")]
    elif run:
        pairs = [[f"checkpoints/{run}/{which}", f"models/{run}" + ("" if which == "final" else f"_{which}")]]
    else:
        pairs = [list(p) for w in what.split(",") if w != "code" for p in HUB_PRESETS[w]]
    state = _git_state()
    if state["git_dirty_shipped"]:
        sys.exit("Commit the code first: Kaggle gets the code of the current commit.")
    code = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "src", "pipeline"], capture_output=True,
                          check=True).stdout
    _finish(to_hf_remote.remote(pairs, dry, code, state["git_commit"][:12]))


@app.function(**CPU_FN, timeout=90 * 60)
def from_hf_remote(patterns: list[str]) -> int:
    import os

    from huggingface_hub import snapshot_download

    path = snapshot_download(HUB, repo_type="dataset", allow_patterns=patterns, local_dir="/tmp/hub",
                             token=os.environ["HF_TOKEN"])
    n = 0
    for p in Path(path).rglob("*"):
        rel = p.relative_to(path)
        if p.is_file() and rel.parts[0] in ("zips", "manifests"):
            dst = Path("/vol") / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", str(p), str(dst)], check=True)
            n += 1
            print(f"  {rel} ({p.stat().st_size / 1e6:.1f} MB)", flush=True)
    vol.commit()
    print(f"done: {n} files into the volume", flush=True)
    return 0


@app.local_entrypoint()
def from_hf(patterns: str = "zips/splits_fa-train.zip,zips/splits_fa-dev.zip,zips/cv-train.zip,manifests/*"):
    """Fill THIS account's volume from HUB (for a second Modal account): audio zips + manifests."""
    _finish(from_hf_remote.remote(patterns.split(",")))


@app.function(**CPU_FN, timeout=4 * 3600)
def prep_matrix_remote(sources: list[str], max_hours: float, push: bool, launch: dict | None = None) -> int:
    import os
    import shutil

    from huggingface_hub import HfApi

    out = Path("/tmp/matrix")
    script = f"{REMOTE_PROJ}/pipeline/data/prepare_matrix.py"
    for s in sources:
        cmd = [sys.executable, script, s, "--out", str(out), "--max_hours", str(max_hours)]
        if s == "kathbath":
            cmd += ["--exclude_groups", "/vol/manifests/matrix/kathbath_valid_speakers.txt"]
        if s == "openslr53":  # final model: 144 h of joined clips (156 + 144 = 300 h); test sentences dropped
            cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/data/prepare_openslr53.py", "--download",
                   "--raw", "/tmp/openslr53_raw", "--out", str(out), "--hours", "144", "--delete_raw",
                   "--exclude_text", *[f"/vol/manifests/{m}" for m in ("eval.csv", "dev.csv", "external/fleurs/test.csv",
                                                                     "external/kathbath/valid.csv", "external/cv/test.csv")]]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        name = f"{s}-train"
        Path("/vol/manifests/matrix").mkdir(parents=True, exist_ok=True)
        shutil.copy(out / name / "manifest.csv", f"/vol/manifests/matrix/{name}.csv")
        shutil.copy(out / name / "report.json", f"/vol/manifests/matrix/{name}_report.json")
        shutil.copy(out / "zips" / f"{name}.zip", f"/vol/zips/{name}.zip")
        vol.commit()
    # M5: 10 h from each source that exists on the volume.
    srcs = ["/vol/manifests/train_clean.csv"] + [f"/vol/manifests/matrix/{n}-train.csv" for n in ("cv", "kathbath", "shrutilipi")]
    srcs = [s for s in srcs if Path(s).exists()]
    subprocess.run([sys.executable, script, "merged", "--out", str(out), "--hours_each", "10", "--from", *srcs], check=True)
    shutil.copy(out / "m5-merged" / "manifest.csv", "/vol/manifests/matrix/m5-merged.csv")
    # final-model lists: every hour of the four corpora (m5-full), and the same + OpenSLR 53 (m5-300)
    subprocess.run([sys.executable, script, "merged", "--out", str(out), "--hours_each", "0", "--name", "m5-full",
                    "--from", *srcs], check=True)
    shutil.copy(out / "m5-full" / "manifest.csv", "/vol/manifests/matrix/m5-full.csv")
    slr = "/vol/manifests/matrix/openslr53-train.csv"
    if Path(slr).exists():
        subprocess.run([sys.executable, script, "merged", "--out", str(out), "--hours_each", "0", "--name", "m5-300",
                        "--from", *srcs, slr], check=True)
        shutil.copy(out / "m5-300" / "manifest.csv", "/vol/manifests/matrix/m5-300.csv")
    shutil.rmtree("/vol/hf_data", ignore_errors=True)  # downloaded parquet shards: not needed any more
    vol.commit()
    if push:
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.upload_folder(repo_id=HUB, repo_type="dataset", folder_path="/vol/manifests/matrix", path_in_repo="manifests/matrix")
        for s in sources:
            if s == "openslr53":  # ~15 GB, public at openslr.org anyway: only its manifest goes to the hub
                continue
            api.upload_file(repo_id=HUB, repo_type="dataset", path_or_fileobj=f"/vol/zips/{s}-train.zip",
                            path_in_repo=f"zips/{s}-train.zip")
    print("done", flush=True)
    return 0


@app.function(**CPU_FN, timeout=8 * 3600)
def prep_openslr_remote(hours: float, set_name: str, launch: dict | None = None) -> int:
    """Download OpenSLR 53 shards onto the volume and pack them as <set_name> (CPU)."""
    import shutil

    out = Path("/tmp/matrix")
    raw = Path("/vol/openslr53_raw")
    exclude = [f"/vol/manifests/{m}" for m in (
        "eval.csv", "dev.csv", "external/fleurs/test.csv",
        "external/kathbath/valid.csv", "external/cv/test.csv",
    ) if Path(f"/vol/manifests/{m}").is_file()]
    cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/data/prepare_openslr53.py", "--download",
           "--raw", str(raw), "--out", str(out), "--hours", str(hours), "--name", set_name, "--delete_raw"]
    if exclude:
        cmd += ["--exclude_text", *exclude]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    Path("/vol/manifests/matrix").mkdir(parents=True, exist_ok=True)
    Path("/vol/zips").mkdir(parents=True, exist_ok=True)
    shutil.copy(out / set_name / "manifest.csv", f"/vol/manifests/matrix/{set_name}.csv")
    shutil.copy(out / set_name / "report.json", f"/vol/manifests/matrix/{set_name}_report.json")
    shutil.copy(out / "zips" / f"{set_name}.zip", f"/vol/zips/{set_name}.zip")
    vol.commit()
    print("done", flush=True)
    return 0


@app.function(**CPU_FN, timeout=6 * 3600)
def prep_extra_remote(source: str, max_hours: float, set_name: str, max_files: int = 0, limit: int = 0,
                      launch: dict | None = None) -> int:
    """A bigger Kathbath or Shrutilipi pull under a new set name. Does not build an m5 list or push to the hub."""
    import shutil

    if set_name in ("kathbath-train", "shrutilipi-train"):
        print(f"refusing set_name {set_name}: those names are the existing pulls", flush=True)
        return 1
    out = Path("/tmp/matrix")
    script = f"{REMOTE_PROJ}/pipeline/data/prepare_matrix.py"
    cmd = [sys.executable, script, source, "--out", str(out), "--max_hours", str(max_hours), "--set_name", set_name]
    cmd += (["--max_files", str(max_files)] if max_files else []) + (["--limit", str(limit)] if limit else [])  # probes
    if source == "kathbath":
        cmd += ["--exclude_groups", "/vol/manifests/matrix/kathbath_valid_speakers.txt"]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    Path("/vol/manifests/matrix").mkdir(parents=True, exist_ok=True)
    Path("/vol/zips").mkdir(parents=True, exist_ok=True)
    shutil.copy(out / set_name / "manifest.csv", f"/vol/manifests/matrix/{set_name}.csv")
    shutil.copy(out / set_name / "report.json", f"/vol/manifests/matrix/{set_name}_report.json")
    shutil.copy(out / "zips" / f"{set_name}.zip", f"/vol/zips/{set_name}.zip")
    shutil.rmtree("/vol/hf_data", ignore_errors=True)  # downloaded parquet shards: not needed any more
    vol.commit()
    print("done", flush=True)
    return 0


@app.local_entrypoint()
def prep_matrix(sources: str = "kathbath,shrutilipi", max_hours: float = 34.0, push: bool = True):
    """Kathbath / Shrutilipi train from Hugging Face -> 16 kHz FLAC zips + manifests on this volume (+ HUB),
    then the M5 merged manifest. Needs cv-train and the DL Sprint manifests on the volume first (from_hf)."""
    _finish(prep_matrix_remote.remote(sources.split(","), max_hours, push))


# ---------------------------------------------------------------- number fix (v1.1)

# MMS_FA (~300M parameters) runs on any GPU; A100 first because it is reliably available on these accounts (the L4
# queue stalled on 2026-11-04), small GPUs as fallbacks. The run is bound by unpacking and the Python loop, not the GPU.
@app.function(image=align_image, gpu=["A100-40GB", "L4", "A10G"], cpu=4, memory=16384, volumes={"/vol": vol},
              timeout=4 * 3600)
def numbers_align_remote(limit: int, launch: dict | None = None,
                         manifest: str = DEFAULT_NUMBERS_MANIFEST, name: str = "", zips: str = "") -> int:
    """Readings of every digit token scored against the audio -> /vol/manifests/matrix/<name>.csv."""
    _prepare(_sets_from_manifest(manifest, zips))
    out_name = name or ("numbers_report" + (f"_smoke{limit}" if limit else ""))
    cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/data/verbalize_numbers.py", "align", "--device", "cuda",
           "--manifest", manifest, "--out", f"data/splits_fa/matrix/{out_name}.csv"]
    if limit:
        cmd += ["--limit", str(limit)]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=WORK).returncode
    vol.commit()
    return code


# The released model writes every clip's numbers in words (digits blocked); mix keeps the readings it wrote (MMS cannot
# hear long number words: 82% of years). Resumable: a re-run continues the file.
@app.function(image=align_image, gpu=["A100-40GB", "L4", "A10G"], cpu=4, memory=24576, volumes={"/vol": vol},
              timeout=4 * 3600)
def numbers_judge_remote(launch: dict | None = None, manifest: str = DEFAULT_NUMBERS_MANIFEST,
                         name: str = "", model: str = "OmiKhan/bangla-asr-whisper-medium",
                         zips: str = "", report: str = "numbers_report") -> int:
    _prepare(_sets_from_manifest(manifest, zips))
    m = "data/splits_fa/matrix"
    out_name = name or "numbers_judge"
    cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/data/judge_numbers.py", "--manifest", manifest,
           "--report", f"{m}/{report}.csv", "--out", f"{m}/{out_name}.csv",
           "--model", model]
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=WORK).returncode
    vol.commit()
    return code


@app.function(image=align_image, cpu=2, memory=8192, volumes={"/vol": vol}, secrets=[modal.Secret.from_name(HF_SECRET)],
              timeout=30 * 60)
def numbers_mix_remote(min_score: float, judge: bool, balance: bool = False, launch: dict | None = None) -> int:
    """Training list numbers-v1.csv from the full report, readings by the judge (or by MMS score without it),
    + copies on HUB for the other accounts and Kaggle."""
    import os

    from huggingface_hub import HfApi

    _prepare([])
    m = "data/splits_fa/matrix"
    name = "numbers-v2" if balance else "numbers-v1"
    cmd = [sys.executable, f"{REMOTE_PROJ}/pipeline/data/verbalize_numbers.py", "mix", "--manifest", f"{m}/m5-300.csv",
           "--report", f"{m}/numbers_report.csv", "--out", f"{m}/{name}.csv"]
    cmd += ["--judge", f"{m}/numbers_judge.csv"] if judge else ["--min_score", str(min_score)]
    cmd += ["--balance"] if balance else []
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=WORK).returncode
    vol.commit()
    if code == 0:
        api = HfApi(token=os.environ["HF_TOKEN"])
        files = [f"{name}.csv", f"{name}.json", "numbers_report.csv"]
        files += ["numbers_judge.csv", f"{name}_choices.csv"] if judge else []
        for f in files:
            api.upload_file(repo_id=HUB, repo_type="dataset", path_or_fileobj=f"/vol/manifests/matrix/{f}",
                            path_in_repo=f"manifests/matrix/{f}")
        print("copied to the hub", flush=True)
    return code
