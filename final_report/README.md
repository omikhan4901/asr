# CSE499 final report

The NSU CSE/EEE499 senior design report for this project, filled in from the papers in `ieee_paper/` and the
numbers in `docs/PROGRESS.md`. `sdp.pdf` is the current build (55 pages).

## Open it in Overleaf

1. Zip this folder (`final_report/`) and upload it: New Project > Upload Project.
2. Menu > Settings: Compiler **XeLaTeX**, Main document **sdp.tex**. (XeLaTeX is needed for the Bangla words; the
   Noto Serif Bengali font is in `fonts/`.)
3. Recompile.

Locally: `tectonic -X compile sdp.tex` or `latexmk` (the `latexmkrc` selects XeLaTeX).

## Still to fill in

Text printed in **red brackets** comes from `\fillin{...}` and still needs real details:

- the three student IDs (`0.0.title.tex`, `0.1.approval.tex`);
- the supervisor's designation, and the chairman's name and designation (`0.1.approval.tex`).

## Files

| File | Content |
| --- | --- |
| `sdp.tex` | main file: packages, macros, front matter and chapter order |
| `0.*.tex` | title, approval, declaration, acknowledgements, abstract, publication list |
| `1.intro.tex` ... `8.conclusions.tex` | chapters 1 to 8 |
| `fig_overview.tex` | the overview figure (TikZ, same as the papers') |
| `figures/` | figure PDFs copied from `figures/` and `ieee_paper/figures/`; `make_gantt.py` draws `gantt.pdf` from the project log |
| `sdp.bib` | references (a copy of `ieee_paper/references.bib`) |

Redraw the Gantt chart from the repository root with
`.venv\Scripts\python.exe final_report/figures/make_gantt.py`.
