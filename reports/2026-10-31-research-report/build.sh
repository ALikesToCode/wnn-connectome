#!/usr/bin/env bash
# Rebuild figures, the self-contained HTML report and its PDF from REPORT.md and data.json.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -I make_figures.py

pandoc REPORT.md --standalone --embed-resources --toc --toc-depth=1 --math-method=mathml \
  --css report.css --metadata pagetitle="Alpha Connectome research report" -o REPORT.html

profile=$(mktemp -d)
trap 'rm -rf "$profile"' EXIT
chromium --headless=new --disable-gpu --no-first-run --no-default-browser-check \
  --user-data-dir="$profile" --no-pdf-header-footer --run-all-compositor-stages-before-draw \
  --virtual-time-budget=10000 --print-to-pdf="$PWD/REPORT.pdf" "file://$PWD/REPORT.html" 2>/dev/null
echo "built REPORT.html and REPORT.pdf"
