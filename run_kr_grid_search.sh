#!/usr/bin/env bash
# Run K x R grid search to find the SRC quality-compute (FID vs. NFE) frontier.
#
# Usage:
#   bash run_kr_grid_search.sh configs/src_b/inference_src.yaml --preset quick
#   bash run_kr_grid_search.sh configs/src_b/inference_src.yaml --preset full --use_adm

set -euo pipefail

CONFIG_PATH=${1:?Usage: bash run_kr_grid_search.sh <config_path> [extra kr_grid_search.py flags...]}
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python tools/kr_grid_search.py --config "$CONFIG_PATH" "$@"
