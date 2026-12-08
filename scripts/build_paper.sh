#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
if [[ -x .venv/bin/python ]]; then
  paper_python=.venv/bin/python
else
  paper_python=python3
fi
"$paper_python" scripts/render_reported_results.py
latexmk -pdf -cd -interaction=nonstopmode -halt-on-error paper/main.tex
