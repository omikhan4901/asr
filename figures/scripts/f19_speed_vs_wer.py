"""
F19: RTX 3060 decode speed against DL Sprint eval WER. The x axis is real-time factor
(wall time / audio time, batch 1, 200 eval clips, log scale). Error bars are the 95% CI.
The dashed line is the v1.0 WER plus 2.5 points. Students: 4 of 24 decoder layers (orange; the
4-epoch run shares the 2-epoch speed) and 8 layers (green; its ct2 point is hollow: the HF WER).

Inputs: results/speed/bench/{hf_fp16_b1,ct2_float16,ct2_int8_float16,k4_*,k8_*}.json
        results/modal/finetuned/splits_fa-eval/{final_a100,distill_k4,distill_k4_e4,distill_k8}/metrics.json
        results/speed/wer/splits_fa-eval/{ct2_float16,ct2_int8_float16,k4_ct2_float16}/metrics.json
Run:    .venv/Scripts/python.exe figures/scripts/f19_speed_vs_wer.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
from matplotlib.ticker import FormatStrFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from style import ACL_COL_W, OKABE, ROOT, plt, save  # noqa: E402

# (label, bench json, metrics json, hollow, csv note, marker)
POINTS = [
    ("v1.0, HF", "results/speed/bench/hf_fp16_b1.json",
     "results/modal/finetuned/splits_fa-eval/final_a100/metrics.json", False, "", "o"),
    ("v1.0, CTranslate2 16-bit", "results/speed/bench/ct2_float16.json",
     "results/speed/wer/splits_fa-eval/ct2_float16/metrics.json", False, "", "s"),
    ("v1.0, CTranslate2 8-bit", "results/speed/bench/ct2_int8_float16.json",
     "results/speed/wer/splits_fa-eval/ct2_int8_float16/metrics.json", False, "", "D"),
    ("4 layers, HF", "results/speed/bench/k4_hf_fp16_b1.json",
     "results/modal/finetuned/splits_fa-eval/distill_k4/metrics.json", False, "", "o"),
    ("4 layers, CTranslate2", "results/speed/bench/k4_ct2_float16.json",
     "results/speed/wer/splits_fa-eval/k4_ct2_float16/metrics.json", False, "", "s"),
    ("4 layers, 4 epochs, HF", "results/speed/bench/k4_hf_fp16_b1.json",
     "results/modal/finetuned/splits_fa-eval/distill_k4_e4/metrics.json", False,
     "same architecture as the 2-epoch student, so its speed", "^"),
    ("8 layers, HF", "results/speed/bench/k8_hf_fp16_b1.json",
     "results/modal/finetuned/splits_fa-eval/distill_k8/metrics.json", False, "", "o"),
    ("8 layers, CTranslate2", "results/speed/bench/k8_ct2_float16.json",
     "results/modal/finetuned/splits_fa-eval/distill_k8/metrics.json", True, "WER of the HF 8-layer student", "s"),
]
def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


rows = []
for label, bench, metrics, hollow, note, marker in POINTS:
    speed = load(bench)
    wer = load(metrics)
    lo, hi = wer["wer_ci95"]
    rows.append({"label": label, "rtf": speed["rtf"], "wer": 100 * wer["wer"], "lo": 100 * lo, "hi": 100 * hi,
                 "hollow": hollow, "note": note, "marker": marker})
d = pd.DataFrame(rows)
limit = float(d.loc[d.label == "v1.0, HF", "wer"].iloc[0]) + 2.5
d["acceptance_limit"] = limit

fig, ax = plt.subplots(figsize=(ACL_COL_W, 2.55))
ax.axhline(limit, color=OKABE["grey"], ls="--", lw=0.7, zorder=0)
ax.annotate("acceptance limit", xy=(1, limit), xycoords=("axes fraction", "data"), xytext=(-1, 1),
            textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=OKABE["grey"])
for _, r in d.iterrows():
    color = (OKABE["orange"] if str(r.label).startswith("4 layers")
             else OKABE["green"] if str(r.label).startswith("8 layers") else OKABE["blue"])
    ax.errorbar(r.rtf, r.wer, yerr=[[r.wer - r.lo], [r.hi - r.wer]], fmt=r.marker, ms=4.5, lw=0.8, capsize=1.5,
                color=color, mfc=("white" if r.hollow else color), mec=color, zorder=3, label=r.label)
# The two v1.0 ct2 points are too close on a log axis for direct labels. The lower half is
# empty because WER starts at 0, so the legend sits there, frameless.
ax.legend(frameon=False, fontsize=6.5, loc="lower left", borderaxespad=0.2)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax.set_xticks([0.03, 0.05, 0.1, 0.2])
ax.minorticks_off()
ax.set_xlim(d.rtf.min() / 1.45, d.rtf.max() * 1.35)
ax.set_ylim(0, 16.5)
ax.set_yticks([0, 4, 8, 12, 16])
ax.set_xlabel("decoding time / audio length (RTX 3060)")
ax.set_ylabel("DL Sprint eval WER (%)")
ax.grid(lw=0.3, alpha=0.5)
fig.tight_layout()
save(fig, "f19_speed_vs_wer", d.drop(columns=["marker"]))
