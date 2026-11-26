"""Placeholders in Modal inference commands. This module does not import modal.

  {manifest:<set>}  the set's manifest path from the work dir (the volume copy)
  {order:<set>}     original manifest shipped in the image, start column kept
  {v1ct2}           CTranslate2 v1.0 directory on the volume
  {longform}        unpacked longform-eval directory in the work dir
"""

from __future__ import annotations

import re
import shlex
from pathlib import PurePosixPath

V1_CT2 = "/vol/models/v1-ct2"
LONGFORM_DIR = "/root/work/longform-eval"
# Volume copies of these manifests have start/end emptied. eval_context needs the
# originals, which are mounted from the image (not through the work-dir symlink).
ORDER_MANIFESTS = {
    "splits_fa-dev": "/root/proj/data/splits_fa/dev.csv",
    "splits_fa-eval": "/root/proj/data/splits_fa/eval.csv",
}

_TOKEN = re.compile(r"\{([^{}]+)\}")


class PlaceholderError(ValueError):
    pass


def expand_command(cmd: str, manifests: dict[str, str]) -> str:
    """Replace placeholders. manifests maps a set name to its remote manifest path."""

    def repl(match: re.Match[str]) -> str:
        body = match.group(1)
        if body == "v1ct2":
            return V1_CT2
        if body == "longform":
            return LONGFORM_DIR
        if body.startswith("manifest:"):
            name = body.split(":", 1)[1]
            try:
                return manifests[name]
            except KeyError:
                raise PlaceholderError(f"unknown set for {{manifest:{name}}}") from None
        if body.startswith("order:"):
            name = body.split(":", 1)[1]
            try:
                return ORDER_MANIFESTS[name]
            except KeyError:
                known = ", ".join(sorted(ORDER_MANIFESTS))
                raise PlaceholderError(f"unknown set for {{order:{name}}} (shipped: {known})") from None
        raise PlaceholderError(f"unknown placeholder {{{body}}}")

    return _TOKEN.sub(repl, cmd)


def command_sets(cmd: str) -> tuple[set[str], set[str], bool]:
    """Sets named by {manifest:}, sets named by {order:}, and whether {longform} appears."""
    manifests: set[str] = set()
    orders: set[str] = set()
    longform = False
    for match in _TOKEN.finditer(cmd):
        body = match.group(1)
        if body == "longform":
            longform = True
        elif body.startswith("manifest:"):
            manifests.add(body.split(":", 1)[1])
        elif body.startswith("order:"):
            orders.add(body.split(":", 1)[1])
    return manifests, orders, longform


def argv_for(cmd: str, *, python: str, root: str) -> list[str]:
    """shlex-split a command and prefix python for a .py script (path under root if relative)."""
    argv = shlex.split(cmd)
    if not argv:
        raise PlaceholderError("empty command")
    if argv[0].endswith(".py"):
        prog = argv[0]
        if not PurePosixPath(prog).is_absolute():
            prog = str(PurePosixPath(root) / prog)
        argv = [python, prog, *argv[1:]]
    return argv
