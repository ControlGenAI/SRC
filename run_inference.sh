#!/usr/bin/env bash
# Launch multi-GPU SRC inference (and optional reference FID evaluation).
#
# Usage:
#   bash run_inference.sh configs/src_b/inference_src.yaml
#   bash run_inference.sh configs/src_b/inference_src.yaml --K 4 --R 2 --fid_num 10000
#   bash run_inference.sh configs/src_b/inference_src_bestofn_refine_then_select.yaml --n_candidates 8

set -euo pipefail

CONFIG_PATH=${1:?Usage: bash run_inference.sh <config_path> [extra inference.py flags...]}
shift

PRECISION=${PRECISION:-bf16}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-12356}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

accelerate launch \
    --main_process_ip "$MASTER_ADDR" \
    --main_process_port "$MASTER_PORT" \
    --machine_rank "$NODE_RANK" \
    --num_processes "$((GPUS_PER_NODE * NNODES))" \
    --num_machines "$NNODES" \
    --mixed_precision "$PRECISION" \
    inference.py \
    --config "$CONFIG_PATH" \
    "$@"
