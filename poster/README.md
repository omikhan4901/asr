# Showcase poster

One HTML page, printed to PDF by headless Edge. Charts and QR codes are drawn from the result files, so the
numbers on the poster are the paper's numbers.

| File | What it is |
|---|---|
| `poster.html` | The words and the design. Edit text here. |
| `build.py` | Fills in the charts (`figures/data/f0_hero.csv`, `figures/data/f1_example.csv`, `data/live_comparison.csv`) and QR codes, sets the page size, prints the PDF and checks that nothing spills over. |
| `data/live_comparison.csv` | Live captions numbers, with the result file each comes from. |
| `fonts/` | Geist and Noto Sans Bengali (static TTF, SIL Open Font License); static files so the PDF embeds real fonts. |
| `out/` | Built PDFs and PNG previews. |

Build (Windows, from the repo root; needs `pip install segno pymupdf` in `.venv`):

```powershell
.venv\Scripts\python.exe poster\build.py
```

It prints `overflow: none` for each layout when every block fits. Two layouts exist until the showcase size is
known: `portrait` (A0, 841 x 1189 mm) and `landscape` (6 x 3 ft, 1829 x 914 mm). For the real size, add an
entry to `LAYOUTS` in `build.py` with the width and height in mm; text scales with the page area.
