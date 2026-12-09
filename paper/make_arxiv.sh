#!/usr/bin/env bash
# Package paper.tex + figures for arXiv upload and verify it compiles from a clean folder with pdflatex.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf arxiv_build arxiv_submission.zip
mkdir -p arxiv_build/figures
cp paper.tex arxiv_build/
cp figures/*.png arxiv_build/figures/
(cd arxiv_build && pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null && pdflatex -interaction=nonstopmode -halt-on-error paper.tex >/dev/null)
rm -f arxiv_build/*.aux arxiv_build/*.log arxiv_build/*.out arxiv_build/*.pdf
(cd arxiv_build && zip -qr ../arxiv_submission.zip .)
echo "arxiv_submission.zip ready (compiles cleanly with pdflatex)"
