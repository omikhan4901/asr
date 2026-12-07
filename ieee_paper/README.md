# IEEE paper: Bangla ASR capstone

Two-column IEEE journal layout (`IEEEtran`, the style of IEEE/ACM Transactions on Audio, Speech, and Language
Processing). Everything compiles from `main.tex`; each section is its own file in `sections/`.

## Open it in Overleaf

1. Overleaf -> **New Project -> Upload Project** -> choose `ieee_paper_overleaf.zip`.
2. Press **Recompile**. The included `latexmkrc` tells Overleaf to use XeLaTeX, which the Bangla text needs.
   If you get font errors anyway: **Menu -> Compiler -> XeLaTeX**, then recompile.
3. Expected result: 12 pages, no errors. Warnings about `TU/ptm` font shapes are harmless (they come from inside
   the IEEE class; the text font is still Times-like TeX Gyre Termes).

## What is where

| Path | What it holds |
|---|---|
| `main.tex` | Title, authors, packages, and the list of sections |
| `sections/00_abstract.tex` ... `12_acknowledgment.tex` | One file per section, in reading order |
| `sections/fig_pipeline.tex` | Fig. 1, drawn in TikZ (edit the text in the boxes directly) |
| `references.bib` | All references; entries with a link become clickable in the PDF |
| `figures/` | The figure PDFs used in the paper |
| `fonts/` | Noto Serif Bengali for the Bangla words (SIL Open Font License, `OFL.txt`) |

## Common changes

- **Conference layout** instead of journal: in `main.tex` change `\documentclass[journal]{IEEEtran}` to
  `[conference]` and swap in the conference author block that is commented out below the title.
- **Black links for printing**: in the `\usepackage[...]{hyperref}` line, replace `colorlinks=true` with
  `hidelinks`. The links still work; they are just not blue.
- **Bangla text**: write it inside `\bn{...}`, for example `\bn{ছিল}`.
- **Add a reference**: add the entry to `references.bib` with a `url` field, then cite it with `\cite{key}`.

## Before submitting

- Check the author list, affiliations and emails in `main.tex`.
- The acknowledgment discloses AI assistance, as IEEE requires. Edit it so it matches what the team actually did.
