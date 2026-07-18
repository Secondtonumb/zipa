#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
build_zipa_train_args

NNODES="${NNODES:?NNODES is required}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NODE_RANK="${OMPI_COMM_WORLD_RANK:?OMPI_COMM_WORLD_RANK is required}"
MASTER_ADDR="${MASTER_ADDR:?MASTER_ADDR is required}"
MASTER_PORT="${MASTER_PORT:-29500}"
WORLD_SIZE="$((NNODES * NPROC_PER_NODE))"

cd "${ZIPA_ROOT}"
echo "host=$(hostname) node_rank=${NODE_RANK} world_size=${WORLD_SIZE}"

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes "${NNODES}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  zipformer_crctc/train.py \
  --world-size "${WORLD_SIZE}" \
  "${ZIPA_TRAIN_ARGS[@]}"
