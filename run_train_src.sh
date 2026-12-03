#!/usr/bin/env bash
# Launch multi-GPU SRC training with accelerate.
#
# Usage:
#   bash run_train_src.sh configs/src_b/stage1_selfcond.yaml
#   GPUS_PER_NODE=4 bash run_train_src.sh configs/src_b/stage3_src.yaml

set -euo pipefail

CONFIG_PATH=${1:?Usage: bash run_train_src.sh <config_path>}

PRECISION=${PRECISION:-bf16}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-12355}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

accelerate launch \
    --main_process_ip "$MASTER_ADDR" \
    --main_process_port "$MASTER_PORT" \
    --machine_rank "$NODE_RANK" \
    --num_processes "$((GPUS_PER_NODE * NNODES))" \
    --num_machines "$NNODES" \
    --mixed_precision "$PRECISION" \
    train_src.py \
    --config "$CONFIG_PATH"
