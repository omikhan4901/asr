"""UAP dialect manifest labels and sentence-identification metrics. Run: PYTHONPATH=src python tests/test_uap_dialect.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "data"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

from bangla_asr.common.text import normalize_bangla_text  # noqa: E402
from dialect_sentence_id import cluster_bootstrap, content_words, identify  # noqa: E402
from prepare_uap_dialect import category_number, script_labels, sentence_number  # noqa: E402


def test_script_labels() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "script.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            pd.DataFrame({"No.": [1, 2], "category": ["One", "Two"]}).to_excel(writer, sheet_name="Category", index=False)
            pd.DataFrame({"Standard Bangla": ["আমি ভাত খাই।", "  তুমি যাও  "]}).to_excel(writer, sheet_name="C1", index=False)
            pd.DataFrame({"Standard Bangla": ["সে আসে"]}).to_excel(writer, sheet_name="C2", index=False)
        labels = script_labels(path)
    assert labels[(1, 1)] == "আমি ভাত খাই।"
    assert labels[(1, 2)] == "তুমি যাও"
    assert labels[(2, 1)] == "সে আসে"
    assert set(labels) == {(1, 1), (1, 2), (2, 1)}


def test_category_and_sentence_parsing() -> None:
    assert category_number("noa_Cate_08") == 8
    assert category_number("noa_cate _01") == 1
    assert category_number("syl_cate_19") == 19
    assert sentence_number("noa_Cate_08") == 8
    assert sentence_number("noa_cate _01") == 1
    assert sentence_number("syl_cate_19") == 19
    assert sentence_number("sentence_07.wav") == 7


def test_identify() -> None:
    sentences = ["ab", "ba", "xyz"]
    assert identify(["ab"], ["ab"], sentences) == [1.0]
    assert identify(["a"], ["ab"], sentences) == [0.5]
    assert identify(["xyz"], ["ab"], sentences) == [0.0]
    assert normalize_bangla_text("আমি ভাত.") == normalize_bangla_text("আমি ভাত")
    collapsed = identify(["আমি ভাত"], ["আমি ভাত."], ["আমি ভাত.", "আমি ভাত", "তুমি যাও"])
    assert collapsed == [1.0], collapsed


def test_content_words() -> None:
    sentences = [f"commonword extra{i:03d}" for i in range(100)]
    sentences[0] += " cat"
    sentences[1] += " do"
    sentences[2] += " twice"
    sentences[3] += " twice"
    words = content_words(sentences)
    assert "cat" in words
    assert "do" not in words
    assert "twice" not in words
    assert "commonword" not in words
    assert "extra000" in words


def test_bootstrap_deterministic() -> None:
    groups = ["a", "a", "b", "c", "c"]
    num = [1.0, 0.0, 1.0, 0.0, 1.0]
    den = [1.0, 1.0, 1.0, 1.0, 1.0]
    first = cluster_bootstrap(groups, num, den)
    second = cluster_bootstrap(groups, num, den)
    assert first["value"] == second["value"] == 0.6
    assert first["ci_lo"] == second["ci_lo"]
    assert first["ci_hi"] == second["ci_hi"]
    assert np.array_equal(first["draws"], second["draws"])
    assert len(first["draws"]) == 2000
    assert first["ci_lo"] < first["ci_hi"]


def main() -> None:
    test_script_labels()
    test_category_and_sentence_parsing()
    test_identify()
    test_content_words()
    test_bootstrap_deterministic()
    print("[PASS] uap dialect: script labels, parsing, identify, content words, bootstrap")


if __name__ == "__main__":
    main()
