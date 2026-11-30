#!/usr/bin/env bash
# Regenerate every rerun number and rebuild paper/main.pdf from the result files.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"; [ -x "$PY" ] || PY="python"
[ -d "$HOME/AppData/Roaming/TinyTeX/bin/windows" ] && export PATH="$HOME/AppData/Roaming/TinyTeX/bin/windows:$PATH"
"$PY" tasks/make_paper_numbers.py
"$PY" paper/_tmpl/splice_cr.py
cd paper
pdflatex -interaction=nonstopmode main.tex > /dev/null 2>&1 || true
pdflatex -interaction=nonstopmode main.tex > /dev/null 2>&1 || true
echo "undefined: $(grep -c 'Undefined control sequence' main.log || true)  overfull: $(grep -c Overfull main.log || true)  undefined refs: $(grep -c 'There were undefined references' main.log || true)"
