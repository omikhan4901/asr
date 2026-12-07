# IEEE paper drafts: Bangla ASR capstone

The same study written twice, so the team can compare the two registers and then write its own version. The
plain version uses fewer numbers; every number that appears in both is the same.

| File | What it is | Pages |
|---|---|---|
| `technical.tex` / `.pdf` | Written as for an IEEE journal submission: standard terms, all key intervals, the full train-test matrix, hand verification and its sensitivity check, independent (SUBAK.KO, BanSpeech) and dialect (RegSpeech12, UAP) test sets, streaming | 8 (last page balanced) |
| `plain.tex` / `.pdf` | Plain language for readers outside speech recognition; terms explained once | 5 (reference list without URLs) |

Both are two-column IEEE journal layout (`IEEEtran`) and share `preamble.tex`, `references.bib`, `figures/`,
`fonts/` and the overview drawing `fig_pipeline.tex` (Fig. 1 of both). The earlier 13-page draft is in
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
| `fig_pipeline.tex` | Fig. 1 of both versions, drawn in TikZ. `\figtext{plain}{technical}` holds each version's wording ("clips"/"segments", "candidates"/"hypotheses"); `plain.tex` sets `\plainfigtrue` |
| `references.bib` | All references; only the cited ones are printed |
| `plain_ctl.bib` | IEEEtran style switch used by `plain.tex` only: no URLs in its reference list, so it fits five pages |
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
- **AI-assistance disclosure.** These capstone drafts carry none, by the team's current rule. Before any external
  submission, add the disclosure the venue requires (IEEE asks for it in the acknowledgments), including how the
  103 annotator disagreements were first settled (Section VI-C of the technical paper) and how the drafts were
  written.
