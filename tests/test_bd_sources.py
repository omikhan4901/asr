"""Bangladeshi-only retrain sources (PROGRESS §109). Run: PYTHONPATH=src python tests/test_bd_sources.py"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "data"))
from build_retrain_list import BANGLADESHI_SOURCES  # noqa: E402
from prepare_regspeech12 import clean_regspeech_text  # noqa: E402

FORBIDDEN = ("cv", "kathbath", "shrutilipi", "indicvoices", "fleurs")


def _literal_assign(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    raise SystemExit(f"{name} not found in {path}")


def _forbidden(name: str) -> bool:
    n = name.lower()
    return any(f in n for f in FORBIDDEN)


def test_whitelist_has_no_indian_names() -> None:
    sources = _literal_assign(ROOT / "pipeline" / "modal_finetune.py", "TRAIN_SOURCES")
    _, zips = sources["bd630"]
    for z in zips:
        assert not _forbidden(z), z
    for s in BANGLADESHI_SOURCES:
        assert not _forbidden(s), s


def test_bangladeshi_only_rejects_kathbath() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        man = tmp_p / "bad.csv"
        man.write_text(
            "utt_id,audio_path,text,group,duration,source\n"
            "u1,a.flac,hello,g,1.0,kathbath-train\n",
            encoding="utf-8-sig",
        )
        report = tmp_p / "numbers_report.csv"
        report.write_text("utt_id,status\n", encoding="utf-8-sig")
        judge = tmp_p / "numbers_judge.csv"
        judge.write_text("utt_id,judge\n", encoding="utf-8-sig")
        out = tmp_p / "out.csv"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        r = subprocess.run(
            [
                sys.executable,
                str(ROOT / "pipeline" / "data" / "build_retrain_list.py"),
                "--base", str(man),
                "--numbers_report", str(report),
                "--numbers_judge", str(judge),
                "--out", str(out),
                "--bangladeshi_only",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        assert r.returncode != 0, r.stdout + r.stderr
        assert "kathbath-train" in (r.stderr + r.stdout)


def test_regspeech12_text_cleaner() -> None:
    assert clean_regspeech_text("ক <> খ") == "ক খ"
    assert clean_regspeech_text("< > ক") == "ক"
    assert clean_regspeech_text("<। ক খ <>") == "। ক খ"
    assert clean_regspeech_text("<>") is None


def main() -> None:
    test_whitelist_has_no_indian_names()
    test_bangladeshi_only_rejects_kathbath()
    test_regspeech12_text_cleaner()
    print("[PASS] bd sources: whitelist, --bangladeshi_only, RegSpeech12 cleaner")


if __name__ == "__main__":
    main()
