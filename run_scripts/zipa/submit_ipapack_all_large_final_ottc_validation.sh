#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export ZIPA_ROOT

export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export CTC_LOSS_SCALE=1.0
export INTERMEDIATE_OTTC_POSITION=none
export INTERMEDIATE_OTTC_LOSS_SCALE=0.0

export NNODES=1
export NPROC_PER_NODE=1
export NCPUS=32
export VALID_ONLY=true
export START_BATCH="${START_BATCH:-6000}"
export MIN_DURATION=0.12
export MAX_DURATION=720
export VALID_MAX_DURATION=720
export NUM_WORKERS=0
export VALID_NUM_WORKERS=16
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=32
export USE_FP16=true

export VALID_SCOPE=fleurs_balanced
export VALID_DECODE=true
export VALID_SAVE_PREDICTIONS=false
export WANDB=false

export BASE_LR=0.025
export LR_BATCHES=7500
export LR_EPOCHS=3.5
export REF_DURATION=600
export SAVE_EVERY_N=1000
export AVERAGE_PERIOD=200
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export RUN_ID=ipapackpp_all_large_final_ottc_scratch_2ep_gh200_d720
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export JOB_NAME="zot_val_${START_BATCH}"
export QUEUE=regular-g
export GROUP=gm64
export WALLTIME=01:00:00

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
