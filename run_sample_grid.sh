#!/usr/bin/env bash
# Quick-start single-GPU image grid sampling for SRC.
#
# Usage:
#   bash run_sample_grid.sh configs/src_b/inference_src.yaml
#   bash run_sample_grid.sh configs/src_b/inference_src.yaml --progression --out demo_images/src_progression.png

set -euo pipefail

CONFIG_PATH=${1:-configs/src_b/inference_src.yaml}
if [[ $# -ge 1 ]]; then
    shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python sample_grid.py --config "$CONFIG_PATH" "$@"
