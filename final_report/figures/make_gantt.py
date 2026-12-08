"""Gantt chart of the CSE499B work, from the dated entries in docs/PROGRESS.md. Writes figures/gantt.pdf.

Run from final_report/:  python figures/make_gantt.py
"""
from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

# (task, start, end inclusive, group); dates from the PROGRESS.md section headings named in the comments
TASKS = [
    ("Audit of the 499A work, re-measurement, plan", date(2026, 10, 6), date(2026, 10, 7), "eval"),      # §1-19
    ("Forced-alignment test split, zero-shot baselines", date(2026, 10, 6), date(2026, 10, 8), "eval"),  # §20
    ("Error analysis of the N-best lists", date(2026, 10, 8), date(2026, 10, 9), "analysis"),            # §21-33
    ("Labeling site and human verification", date(2026, 10, 8), date(2026, 10, 27), "analysis"),         # §22, §64, §73
    ("List correction (no retraining)", date(2026, 10, 9), date(2026, 10, 9), "fix"),                    # §39, §45
    ("Fine-tuning regimes and train-test matrix", date(2026, 10, 9), date(2026, 10, 12), "fix"),         # §47-61
    ("Final model: 300 h training, weight averaging", date(2026, 10, 12), date(2026, 10, 23), "fix"),    # §62-72
    ("Spelling-aware WER, web demo", date(2026, 10, 27), date(2026, 10, 27), "analysis"),               # §74, §76
    ("Spelling keys, search, content words", date(2026, 11, 3), date(2026, 11, 4), "analysis"),          # §78-96
    ("Numbers, SUBAK.KO, BanSpeech, dialect tests", date(2026, 11, 4), date(2026, 11, 6), "analysis"),   # §88-116
    ("Speed: CTranslate2, vocabulary, distillation", date(2026, 11, 26), date(2026, 12, 3), "deploy"),   # §118-138
    ("Live captions (streaming)", date(2026, 12, 3), date(2026, 12, 5), "deploy"),                      # §138-147
    ("Model release on Hugging Face", date(2026, 12, 8), date(2026, 12, 8), "deploy"),                   # §149
    ("Papers, poster, final report", date(2026, 12, 4), date(2026, 12, 8), "write"),                     # §141, §150-153
]
COLOURS = {"eval": "#7f7f7f", "analysis": "#1f77b4", "fix": "#2ca02c", "deploy": "#ff7f0e", "write": "#9467bd"}
LABELS = {"eval": "evaluation set-up", "analysis": "analysis and checks", "fix": "training",
          "deploy": "deployment", "write": "writing"}

fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (name, start, end, group) in enumerate(TASKS):
    ax.barh(i, (end - start).days + 1, left=mdates.date2num(start), color=COLOURS[group], height=0.6)
ax.set_yticks(range(len(TASKS)), [t[0] for t in TASKS], fontsize=8)
ax.invert_yaxis()
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.tick_params(axis="x", labelsize=8, rotation=45)
ax.set_xlim(mdates.date2num(date(2026, 10, 5)), mdates.date2num(date(2026, 12, 10)))
ax.grid(axis="x", alpha=0.3)
for g, c in COLOURS.items():
    ax.barh(0, 0, color=c, label=LABELS[g])
ax.legend(fontsize=8, loc="lower left", frameon=False)
ax.set_xlabel("2026 (CSE499B); week starts on Monday", fontsize=8)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("gantt.pdf"))
print("wrote gantt.pdf")
