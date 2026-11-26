"""Placeholder expansion for Modal inference commands. No Modal credentials."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from modal_cmds import (  # noqa: E402
    LONGFORM_DIR,
    ORDER_MANIFESTS,
    V1_CT2,
    PlaceholderError,
    argv_for,
    command_sets,
    expand_command,
)

MANIFESTS = {
    "splits_fa-dev": "data/splits_fa/dev.csv",
    "splits_fa-eval": "data/splits_fa/eval.csv",
    "fleurs-test": "data/external/fleurs/test.csv",
    "kathbath-valid": "data/external/kathbath/valid.csv",
    "cv-test": "data/external/cv/test.csv",
}


def test_expands_manifest_order_model_and_longform() -> None:
    cmd = expand_command(
        "pipeline/eval_context.py --manifest {manifest:splits_fa-dev} "
        "--order_manifest {order:splits_fa-dev} --model {v1ct2} --recordings {longform}",
        MANIFESTS,
    )
    assert "--manifest data/splits_fa/dev.csv" in cmd
    assert f"--order_manifest {ORDER_MANIFESTS['splits_fa-dev']}" in cmd
    assert f"--model {V1_CT2}" in cmd
    assert f"--recordings {LONGFORM_DIR}" in cmd
    assert "{" not in cmd


def test_eval_manifests() -> None:
    cmd = expand_command(
        "--manifest {manifest:splits_fa-eval} --order_manifest {order:splits_fa-eval} "
        "--manifest {manifest:fleurs-test}",
        MANIFESTS,
    )
    assert "data/splits_fa/eval.csv" in cmd
    assert ORDER_MANIFESTS["splits_fa-eval"] in cmd
    assert "data/external/fleurs/test.csv" in cmd


def test_unchanged_without_placeholders() -> None:
    raw = "pipeline/eval_zero_shot.py --name ct2_f16 --compute_type float16"
    assert expand_command(raw, MANIFESTS) == raw


def test_unknown_manifest_set() -> None:
    try:
        expand_command("{manifest:no-such-set}", MANIFESTS)
    except PlaceholderError as exc:
        assert "no-such-set" in str(exc)
        return
    raise AssertionError("expected PlaceholderError")


def test_unknown_order_set() -> None:
    try:
        expand_command("{order:fleurs-test}", MANIFESTS)
    except PlaceholderError as exc:
        assert "fleurs-test" in str(exc)
        return
    raise AssertionError("expected PlaceholderError")


def test_unknown_placeholder() -> None:
    try:
        expand_command("{model}", MANIFESTS)
    except PlaceholderError as exc:
        assert "model" in str(exc)
        return
    raise AssertionError("expected PlaceholderError")


def test_command_sets() -> None:
    manifests, orders, longform = command_sets(
        "{manifest:splits_fa-eval} {order:splits_fa-dev} {v1ct2} {longform}"
    )
    assert manifests == {"splits_fa-eval"}
    assert orders == {"splits_fa-dev"}
    assert longform


def test_argv_prefixes_python_for_scripts() -> None:
    argv = argv_for(
        'pipeline/eval_zero_shot.py --name "ct2 f16" --manifest data/splits_fa/eval.csv',
        python="/usr/bin/python",
        root="/root/proj",
    )
    assert argv == [
        "/usr/bin/python",
        "/root/proj/pipeline/eval_zero_shot.py",
        "--name",
        "ct2 f16",
        "--manifest",
        "data/splits_fa/eval.csv",
    ]


def test_argv_leaves_other_programs() -> None:
    assert argv_for("echo hi", python="/usr/bin/python", root="/root/proj") == ["echo", "hi"]


def test_argv_rejects_empty() -> None:
    try:
        argv_for("   ", python="/usr/bin/python", root="/root/proj")
    except PlaceholderError:
        return
    raise AssertionError("expected PlaceholderError")


if __name__ == "__main__":
    test_expands_manifest_order_model_and_longform()
    test_eval_manifests()
    test_unchanged_without_placeholders()
    test_unknown_manifest_set()
    test_unknown_order_set()
    test_unknown_placeholder()
    test_command_sets()
    test_argv_prefixes_python_for_scripts()
    test_argv_leaves_other_programs()
    test_argv_rejects_empty()
    print("pass")
