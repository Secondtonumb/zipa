#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export ZIPA_ROOT
export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export EPOCHS=1

export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export WALLTIME=00:05:00
export QUEUE=regular-g
export GROUP=gm64

# One real full-corpus optimizer step verifies strict backbone-only
# initialization, the two new linear heads, DDP, OTTC backward, and saving.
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

export INIT_CHECKPOINT="/work/gm64/m64000/IF-MDD/zipa_try/zipa-large-crctc-ns-800k/zipa_large_crctc_0.5_scale_800000_avg10.pth"
export INIT_MODULES="encoder"
export INIT_STRICT=true

export RUN_ID=ipapackpp_all_large_ottc_crns800k_backbone_newlinear_4gpu_1ep_smoke
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export JOB_NAME=zipa_crns_bb_sm

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: initialization checkpoint is missing: ${INIT_CHECKPOINT}" >&2
  exit 2
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
