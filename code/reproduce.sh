#!/usr/bin/env bash
# Reproduce the entire study from a fixed seed list, end to end.
#   1. verify admissibility + suboptimality bounds
#   2. run all experiments  (writes results/results.csv)
#   3. regenerate every table and figure from that CSV
#
# Usage:  bash reproduce.sh
# Re-running resumes the experiment phase (skips completed cells).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
RESULTS="$(cd "$HERE/.." && pwd)/results"
PY="${PYTHON:-python3}"

echo "== [1/3] verification harness (admissibility + bounds) =="
"$PY" -m ssearch.tests.test_search

echo "== [2/3] experiments (fixed seeds) -> $RESULTS/results.csv =="
"$PY" -m ssearch.experiments.run --out "$RESULTS/results.csv" --fresh

echo "== [3/3] tables + figures from the real CSV =="
"$PY" -m ssearch.experiments.tables  --csv "$RESULTS/results.csv" --outdir "$RESULTS/tables"
"$PY" -m ssearch.experiments.figures --csv "$RESULTS/results.csv" --outdir "$RESULTS/figures"

echo "Done. Tables in results/tables/, figures in results/figures/."
