#!/bin/sh
# Build report.pdf (needs TeX Live with latex-extra). Figures: python scripts/make_paper_figures.py
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode report.tex >/dev/null
bibtex report >/dev/null || true
pdflatex -interaction=nonstopmode report.tex >/dev/null
pdflatex -interaction=nonstopmode report.tex >/dev/null
grep -E "Overfull|undefined|^!" report.log || true
rm -f report.aux report.bbl report.blg report.log report.out
