#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
if [[ -x .venv/bin/python ]]; then
  paper_python=.venv/bin/python
else
  paper_python=python3
fi
"$paper_python" scripts/render_prefinal_results.py
"$paper_python" scripts/render_additional_results.py
if command -v latexmk >/dev/null 2>&1; then
  paper_latexmk="$(command -v latexmk)"
elif [[ -x /Library/TeX/texbin/latexmk ]]; then
  paper_latexmk=/Library/TeX/texbin/latexmk
else
  echo 'Для сборки установите TeX Live/MacTeX с latexmk и поддержкой кириллицы.' >&2
  exit 1
fi
"$paper_latexmk" -pdf -cd -interaction=nonstopmode -halt-on-error paper/main.tex
