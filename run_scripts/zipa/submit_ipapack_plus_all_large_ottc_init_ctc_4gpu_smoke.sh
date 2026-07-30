#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export ZIPA_ROOT
export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export EPOCHS=1

# Exercise the same four-node topology as the long run.
export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export WALLTIME=00:05:00
export QUEUE=regular-g
export GROUP=gm64

# One real full-data batch is enough to verify init, DDP, OTTC backward,
# optimizer update, and checkpoint saving within the short allocation.
export MAX_TRAIN_BATCHES=1
export MAX_DURATION=120
export NUM_WORKERS=2
export USE_FP16=true
export BASE_LR=0.003
export SAVE_EVERY_N=4000
export VALID_EVERY_EPOCHS=0
export VALID_INTERVAL=999999999
export VALID_DECODE=false
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"

export INIT_CHECKPOINT="${ZIPA_ROOT}/checkpoints/zipa-large-crctc-500k/zipa_large_crctc_500000_avg10.pth"
export INIT_STRICT=false

export RUN_ID=ipapackpp_all_large_ottc_init_crctc500k_4gpu_smoke
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export JOB_NAME=zipa_all_ot4_sm

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: initialization checkpoint is missing: ${INIT_CHECKPOINT}" >&2
  exit 2
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
