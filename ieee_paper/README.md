# IEEE paper drafts: Bangla ASR capstone

The same study written twice, so the team can compare the two registers and then write its own version. Every
number is the same in both.

| File | What it is | Pages |
|---|---|---|
| `technical.tex` / `.pdf` | Written as for an IEEE journal submission: standard terms, compact, all key intervals | 6 |
| `plain.tex` / `.pdf` | Plain language for readers outside speech recognition; terms explained once | 5 |

Both are two-column IEEE journal layout (`IEEEtran`) and share `preamble.tex`, `references.bib`, `figures/`,
`fonts/` and the overview drawing `fig_pipeline.tex` (used by the plain version). The earlier 13-page draft is in
the git history (commit `e0971b5`).

## Build

- **Locally:** `tectonic technical.tex` and `tectonic plain.tex` (XeLaTeX is needed for the Bangla script).
- **Overleaf:** New Project -> Upload Project -> a zip of this folder. Menu -> Main document -> `technical.tex` or
  `plain.tex`. The included `latexmkrc` selects XeLaTeX; if not, Menu -> Compiler -> XeLaTeX. Warnings about
  `TU/ptm` font shapes come from inside the IEEE class and are harmless.

## What is where

| Path | What it holds |
|---|---|
| `preamble.tex` | Packages, fonts and small macros shared by both papers |
| `fig_pipeline.tex` | Fig. 1 of the plain version, drawn in TikZ (edit the text in the boxes directly) |
| `references.bib` | All references; only the cited ones are printed |
| `figures/` | Figure PDFs, copied from `../figures/` (made by `../figures/scripts/`) |
| `fonts/` | Noto Serif Bengali for the Bangla words (SIL Open Font License, `OFL.txt`) |

## Common changes

- **Conference layout:** change `\documentclass[journal]{IEEEtran}` to `[conference]` and use an
  `\IEEEauthorblockN` / `\IEEEauthorblockA` author block.
- **Black links for printing:** in `preamble.tex`, replace `colorlinks=true` with `hidelinks`.
- **Bangla text:** write it inside `\bn{...}`, for example `\bn{ছিল}`.

## Before submitting

- Check the author list, affiliations and emails.
- Open every reference and confirm it exists and says what the text claims (several are 2026 preprints).
