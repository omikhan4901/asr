# Showcase poster

A standard academic poster in LaTeX (`tikzposter`), A0 portrait (841 x 1189 mm). Its figures are the paper's
figures (`../figures/*.pdf`) and its numbers are the paper's numbers.

| File | What it is |
|---|---|
| `poster.tex` | Page size and which block goes in which column |
| `content.tex` | The text, tables and figures of each block. Edit words here. |
| `style.tex` | Fonts, colours, title and block style, title and authors |
| `qr/` | QR codes for the live demo, the model and the code (made with `segno`) |
| `fonts/` | Noto Sans Bengali (SIL Open Font License) |
| `data/live_comparison.csv` | Live captions numbers, with the result file each comes from |
| `poster.pdf`, `out/poster-a0-preview.png` | The built poster and a small preview |

Build (XeLaTeX, for the Bangla text): `tectonic poster.tex`, or upload the folder together with `../figures/` to
Overleaf and compile with XeLaTeX.

Other sizes: change `a0paper, portrait` in `poster.tex` (for example `landscape`) and rebalance the columns. Only
the A0 portrait layout has been built and checked.
