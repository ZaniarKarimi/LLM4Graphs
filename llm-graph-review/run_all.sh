#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="llm_graph_review"

if ! conda env list | grep -q "$ENV_NAME"; then
  echo "[setup] creating conda env $ENV_NAME"
  conda env create -f environment.yml
fi

echo "[setup] activating env $ENV_NAME"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "[run] pipeline start"
python -m src.cli all
echo "[done] artifacts in figures/, tables/, releases/"
