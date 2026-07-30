#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
EXP_DIR="${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000"
SOURCE_CHECKPOINT="${EXP_DIR}/epoch-10.pt"

if [[ ! -f "${SOURCE_CHECKPOINT}" ]]; then
  if [[ -z "${DEPEND_AFTEROK:-}" ]]; then
    echo "ERROR: epoch 10 is not complete; missing ${SOURCE_CHECKPOINT}" >&2
    exit 1
  fi
  echo "epoch 10 is still running; submission is protected by afterok:${DEPEND_AFTEROK}"
fi

export ZIPA_ROOT
export EXP_DIR
export RUN_ID=ipapackpp_all_large_final_ottc_d1600_nb128_resume12000
export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export START_EPOCH="${START_EPOCH:-11}"
export START_BATCH="${START_BATCH:-0}"
export EPOCHS="${EPOCHS:-11}"
export RESUME_SAMPLER=true

# Match the requested original-ZIPA-style batch budget:
# 320 seconds per rank x 2 one-GPU nodes = 640 seconds aggregate.
export NNODES="${NNODES:-2}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export NCPUS="${NCPUS:-32}"
export MAX_DURATION="${MAX_DURATION:-320}"
export MIN_DURATION=0.12
export QUADRATIC_DURATION=40
export NUM_WORKERS="${NUM_WORKERS:-16}"
export PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
export PIN_MEMORY=true
export NUM_BUCKETS=128
export USE_FP16=true

export CTC_LOSS_SCALE=1.0
export INTERMEDIATE_OTTC_POSITION=none
export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
export BASE_LR=0.025
export LR_BATCHES=7500
export LR_EPOCHS=3.5
export REF_DURATION=600
export ENABLE_SPEC_AUG=true
export SPEC_AUG_NUM_FRAME_MASKS=20
export SPEC_AUG_MAX_MASK_FRACTION=0.3

export VALID_SCOPE=fleurs_balanced
export VALID_EVERY_EPOCHS=1
export VALID_DECODE=true
export VALID_MAX_DURATION="${VALID_MAX_DURATION:-320}"
export VALID_NUM_WORKERS=16
export VALID_SAVE_PREDICTIONS=false

export MAX_SHARDS=0
export MAX_TRAIN_BATCHES=0
export SAVE_EVERY_N="${SAVE_EVERY_N:-10000}"
export AVERAGE_PERIOD=200
export LOG_INTERVAL=50
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export WANDB=true
export WANDB_PROJECT=zipa-ipapack
export WANDB_RUN=ipapackpp_all_large_final_ottc_d1600_nb128_resume12000
export WANDB_RUN_ID=obzwh05x
export WANDB_MODE=online
export WANDB_DIR="${EXP_DIR}/wandb"

export QUEUE=regular-g
export GROUP=gm64
export JOB_NAME="${JOB_NAME:-zipa_ot_e11_d320_2gpu}"
export WALLTIME="${WALLTIME:-24:00:00}"

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
