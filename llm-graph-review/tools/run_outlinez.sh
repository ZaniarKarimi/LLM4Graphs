#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IN="${ROOT}/data/raw/master_bibliography.csv"
OUT="${ROOT}/data/processed/enriched_master.csv"
ART="${ROOT}"
python "${ROOT}/tools/outlinez/run_pipeline.py"   --input "${IN}"   --output "${OUT}"   --artifacts-dir "${ART}"   --match-mode exact
