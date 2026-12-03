#!/usr/bin/env bash
# Evaluate FID, sFID, IS, Precision, and Recall using OpenAI's ADM evaluator.
#
# Prerequisites:
#   git clone https://github.com/openai/guided-diffusion.git
#   Download VIRTUAL_imagenet256_labeled.npz into datasets/
#
# Usage:
#   bash run_fid_eval.sh <sample_folder_or_npz> [max_num_samples]

set -euo pipefail

SAMPLE_INPUT=${1:?Usage: bash run_fid_eval.sh <sample_folder_or_npz> [max_num_samples]}
MAX_NUM=${2:-10000}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REFERENCE_NPZ="${REFERENCE_NPZ:-datasets/VIRTUAL_imagenet256_labeled.npz}"
EVALUATOR_PY="${EVALUATOR_PY:-guided-diffusion/evaluations/evaluator.py}"

if [[ ! -f "$EVALUATOR_PY" ]]; then
    echo "ERROR: ADM evaluator not found at $EVALUATOR_PY"
    echo "Clone https://github.com/openai/guided-diffusion.git in the repo root or set EVALUATOR_PY."
    exit 1
fi

if [[ "$SAMPLE_INPUT" == *.npz ]]; then
    SAMPLE_NPZ="$SAMPLE_INPUT"
else
    SAMPLE_NPZ="${SAMPLE_INPUT%/}/samples_${MAX_NUM}.npz"
    python tools/imgs_to_npz.py "$SAMPLE_INPUT" "$SAMPLE_NPZ" --max_num "$MAX_NUM"
fi

RESULTS_TXT="${SAMPLE_NPZ%.npz}_metrics.txt"
python "$EVALUATOR_PY" "$REFERENCE_NPZ" "$SAMPLE_NPZ" 2>&1 | tee "$RESULTS_TXT"
echo "Saved ADM evaluation metrics to $RESULTS_TXT"
