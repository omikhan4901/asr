"""
F21: Edit counts the 4-layer student adds over v1.0 on DL Sprint eval, by error type.
Count = type_share[type].value * edits. Spelling variants (segmentation, convention,
vowel_shift) are orange; every other type is blue. No title; the caption is the CSV comment.

Inputs: results/error_types/distill/splits_fa-eval/{final_a100,distill_k4}/summary.json
Run:    .venv/Scripts/python.exe figures/scripts/f21_added_errors.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from style import ACL_COL_W, OKABE, ROOT, plt, save  # noqa: E402

SPELLING = ["segmentation", "convention", "vowel_shift"]
OTHER = ["substitution", "deletion", "insertion", "near_miss", "number", "script"]
CAPTION = (
    "Added edits of the 4-layer student (distill_k4) minus v1.0 (final_a100) on DL Sprint eval. "
    "Count = type_share[type].value * edits. Spelling variants are segmentation, convention, and "
    "vowel_shift; every other type is the rest. Positive means the student makes more edits of that type."
)


def summary(name):
    path = ROOT / "results/error_types/distill/splits_fa-eval" / name / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def counts(doc):
    edits = doc["edits"]
    return {name: share["value"] * edits for name, share in doc["type_share"].items()}


def as_count(share, edits):
    value = share * edits
    nearest = round(value)
    return float(nearest) if abs(value - nearest) < 1e-4 else value


v1 = counts(summary("final_a100"))
student = counts(summary("distill_k4"))
extra = sorted((set(v1) | set(student)) - set(SPELLING) - set(OTHER))
order = [(name, "spelling variants") for name in SPELLING] + [(name, "other") for name in OTHER + extra]

rows = []
for name, group in order:
    base, new = as_count(1.0, v1.get(name, 0.0)), as_count(1.0, student.get(name, 0.0))
    rows.append({"error_type": name, "group": group, "v1_edits": base, "student_edits": new, "added": new - base})
d = pd.DataFrame(rows)

gap = 0.8
n_spell = int((d.group == "spelling variants").sum())
n_other = int((d.group == "other").sum())
# First rows are the spelling types. Put that group above the others, first name at the top.
y = np.array([(n_spell - 1 - i) + n_other + gap for i in range(n_spell)] + [n_other - 1 - i for i in range(n_other)],
             float)
colors = [OKABE["orange"] if g == "spelling variants" else OKABE["blue"] for g in d.group]

fig, ax = plt.subplots(figsize=(ACL_COL_W, 2.7))
ax.barh(y, d.added, color=colors, height=0.62, zorder=2)
ax.axvline(0, color="black", lw=0.4, zorder=1)
span = max(abs(d.added.min()), abs(d.added.max()), 1.0)
for yi, added in zip(y, d.added):
    ax.text(added + (0.02 * span if added >= 0 else -0.02 * span), yi, f"{added:.0f}",
            va="center", ha=("left" if added >= 0 else "right"), fontsize=6.5)
ax.set_yticks(y)
ax.set_yticklabels([name.replace("_", " ") for name in d.error_type])
ax.set_xlabel("added errors (student minus v1.0)")
ax.set_xlim(-150, 1080)
ax.set_xticks([0, 250, 500, 750, 1000])
ax.legend(handles=[Patch(facecolor=OKABE["orange"], label="spelling variants"),
                   Patch(facecolor=OKABE["blue"], label="other errors")],
          frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
save(fig, "f21_added_errors", d)
csv_path = ROOT / "figures" / "data" / "f21_added_errors.csv"
body = "\n".join(line for line in csv_path.read_text(encoding="utf-8").splitlines() if not line.startswith("#"))
csv_path.write_text("# " + CAPTION + "\n" + body + "\n", encoding="utf-8")
