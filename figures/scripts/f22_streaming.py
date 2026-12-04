"""
F22: Streaming committed-text WER and latency against chunk size: the 4-layer student with standard
decoding, without the second decode, and with the fixes chosen on dev, and the final model (SERIES).
Other runs in the folder are not drawn. Reads results/stream/<rec600_<model>_c<chunk>_<prompt>>/metrics.json.
The dashed line is the student's offline WER on the same 600 s windows (rec600_k4_offline).

Inputs: <results_dir>/<name>/metrics.json (default results/stream)
Run:    .venv/Scripts/python.exe figures/scripts/f22_streaming.py
        .venv/Scripts/python.exe figures/scripts/f22_streaming.py --results_dir <dir> --out_name <name>
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from style import ACL_PAGE_W, OKABE, ROOT, plt, save  # noqa: E402

NAME = re.compile(r"^rec600_(?P<model>.+)_c(?P<chunk>\d+(?:\.\d+)?)_(?P<prompt>.+)$")
PALETTE = [OKABE["blue"], OKABE["orange"], OKABE["green"], OKABE["sky"], OKABE["purple"],
           OKABE["red"], OKABE["yellow"], OKABE["grey"]]
# (model, prompt or setting) in the directory name -> legend label, in legend order
SERIES = {("k4", "none"): "student, standard", ("k4", "lo"): "student, no second decode",
          ("k4", "lo_trimguard"): "student, all chosen fixes", ("k4", "lo_guard"): "student, all chosen fixes",
          ("v1", "lo"): "v1.0, no second decode"}
NONE = "no streaming metrics found in {path}: expected directories named rec600_<model>_c<chunk>_<prompt> containing metrics.json"


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load(results_dir):
    if not results_dir.is_dir():
        raise SystemExit(NONE.format(path=results_dir))
    rows = []
    for path in sorted(results_dir.glob("*/metrics.json")):
        match = NAME.match(path.parent.name)
        if not match or (match.group("model"), match.group("prompt")) not in SERIES:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        named = float(match.group("chunk"))
        recorded = data.get("chunk_s")
        if recorded is not None and abs(float(recorded) - named) > 1e-6:
            raise SystemExit(f"{path.parent.name}: chunk_s {recorded} does not match the directory name")
        if "wer" not in data or "wer_ci95" not in data or len(data["wer_ci95"]) != 2:
            raise SystemExit(f"{path.parent.name}: metrics.json needs wer and wer_ci95")
        latency = data.get("latency") or {}
        lo, hi = data["wer_ci95"]
        rows.append({
            "name": path.parent.name,
            "model": match.group("model"),
            "chunk_s": float(recorded) if recorded is not None else named,
            "prompt": match.group("prompt"),
            "wer": 100 * data["wer"],
            "lo": 100 * lo,
            "hi": 100 * hi,
            "latency_median": latency.get("median"),
            "latency_p90": latency.get("p90"),
        })
    if not rows:
        raise SystemExit(NONE.format(path=results_dir))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Streaming WER and latency against chunk size.")
    parser.add_argument("--results_dir", default="results/stream")
    parser.add_argument("--out_name", default="f22_streaming")
    args = parser.parse_args()
    d = load(resolve(args.results_dir))
    d["series"] = [SERIES[key] for key in zip(d.model, d.prompt)]
    order = [label for label in dict.fromkeys(SERIES.values()) if label in set(d.series)]
    colors = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(order)}
    chunks = np.sort(d.chunk_s.unique())
    gap = float(np.min(np.diff(chunks))) if len(chunks) > 1 else 1.0
    dodge = gap * 0.12
    shifts = {name: (i - (len(order) - 1) / 2) * dodge for i, name in enumerate(order)}

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(ACL_PAGE_W, 2.35), sharex=True)
    for name in order:
        g = d[d.series == name].sort_values("chunk_s")
        x = g.chunk_s.to_numpy() + shifts[name]
        color = colors[name]
        ax.errorbar(x, g.wer, yerr=[g.wer - g.lo, g.hi - g.wer], fmt="-o", ms=4, lw=1, capsize=1.5,
                    color=color, label=name)
        lat = g[g.latency_median.notna()]
        if lat.empty:
            continue
        lx = lat.chunk_s.to_numpy() + shifts[name]
        bx.plot(lx, lat.latency_median, "-o", ms=4, lw=1, color=color, label=name)
        have_p90 = lat[lat.latency_p90.notna()]
        if not have_p90.empty:
            px = have_p90.chunk_s.to_numpy() + shifts[name]
            bx.vlines(px, have_p90.latency_median, have_p90.latency_p90, color=color, lw=0.6, zorder=2)
            bx.plot(px, have_p90.latency_p90, linestyle="none", marker="_", ms=7, color=color)
    offline = resolve(args.results_dir) / "rec600_k4_offline" / "metrics.json"
    if offline.is_file():
        ax.axhline(100 * json.loads(offline.read_text(encoding="utf-8"))["wer"], color=OKABE["grey"], lw=0.8, ls="--",
                   zorder=1, label="student, offline")
    ax.set_ylabel("WER of the final words (%)")
    bx.set_ylabel("median delay (s)")
    for panel in (ax, bx):
        panel.set_xlabel("chunk size (s)")
        panel.set_ylim(bottom=0)
        panel.grid(lw=0.3, alpha=0.5)
    bx.text(0.02, 0.98, "thin bar: 90th percentile", transform=bx.transAxes, ha="left", va="top", fontsize=6.5,
            color=OKABE["grey"])
    ax.legend(frameon=False, fontsize=6.5, loc="best")
    fig.tight_layout()
    save(fig, args.out_name, d.drop(columns=["series"]))


if __name__ == "__main__":
    main()
