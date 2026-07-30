#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export TORCHRUN=1
export NODE_RANK="${OMPI_COMM_WORLD_RANK:?OMPI_COMM_WORLD_RANK is required}"

echo "host=$(hostname) node_rank=${NODE_RANK} nnodes=${NNODES} master=${MASTER_ADDR}:${MASTER_PORT}"
cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/train_wavlm_ottc_ipapack_interactive.sh
