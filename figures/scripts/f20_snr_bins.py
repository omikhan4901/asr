"""
F20: DL Sprint eval WER by fixed WADA-SNR bin, v1.0 against the zero-shot model.
Error bars are the 95% CI. The clip count of each bin sits under the x label.

Inputs: results/snr/snr_bins.json (set splits_fa-eval, systems final_a100 and tugstugi_a100)
Run:    .venv/Scripts/python.exe figures/scripts/f20_snr_bins.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from style import ACL_COL_W, OKABE, ROOT, plt, save  # noqa: E402

SET = "splits_fa-eval"
SYSTEMS = [("v1.0", "final_a100", OKABE["blue"]), ("zero-shot", "tugstugi_a100", OKABE["grey"])]

doc = json.loads((ROOT / "results/snr/snr_bins.json").read_text(encoding="utf-8"))
block = doc["sets"][SET]
edges = doc["fixed_edges_db"]

rows = []
for label, key, _ in SYSTEMS:
    by_bin = {row["bin"]: row for row in block["systems"][key]["fixed_bins"]}
    missing = [b for b in edges if b not in by_bin]
    if missing:
        raise SystemExit(f"{key} is missing SNR bins: {', '.join(missing)}")
    for b in edges:
        row = by_bin[b]
        lo, hi = row["wer_ci95"]
        rows.append({"bin": b, "system": label, "n_clips": row["n_clips"], "wer": 100 * row["wer"],
                     "lo": 100 * lo, "hi": 100 * hi})
d = pd.DataFrame(rows)

counts = d.pivot(index="bin", columns="system", values="n_clips").reindex(edges)
if not counts["v1.0"].equals(counts["zero-shot"]):
    raise SystemExit("v1.0 and zero-shot do not have the same clip count in every SNR bin")

fig, ax = plt.subplots(figsize=(ACL_COL_W, 2.45))
x = np.arange(len(edges))
for i, (label, _, color) in enumerate(SYSTEMS):
    g = d[d.system == label].set_index("bin").reindex(edges)
    shift = (i - 0.5) * 0.16
    ax.errorbar(x + shift, g.wer, yerr=[g.wer - g.lo, g.hi - g.wer], fmt="o", ms=4, lw=0.8, capsize=1.5,
                color=color, label=label)
ax.set_xticks(x)
ax.set_xticklabels([f"{b}\nn={int(n)}" for b, n in zip(edges, counts["v1.0"])], fontsize=6)
ax.set_ylim(0, d.hi.max() * 1.08)
ax.set_xlabel("SNR (dB)")
ax.set_ylabel("DL Sprint eval WER (%)")
ax.grid(axis="y", lw=0.3, alpha=0.5)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
save(fig, "f20_snr_bins", d)
