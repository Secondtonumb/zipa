#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export ZIPA_ROOT
MODE="${MODE:-full}"
if [[ "${MODE}" != "full" && "${MODE}" != "smoke" ]]; then
  echo "ERROR: MODE must be full or smoke; got ${MODE}" >&2
  exit 2
fi

# Matched control for the final-layer OTTC-only run: change only the final
# criterion to ordinary CTC and keep architecture, data, batching, optimizer,
# scheduler, augmentation, seed, and checkpoint cadence identical.
export LOSS_TYPE=ctc
export MODEL_SIZE=large
export DATA_SCOPE=all
export EPOCHS=2
export CTC_LOSS_SCALE=1.0
export INTERMEDIATE_OTTC_POSITION=none
export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT

export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export MAX_DURATION=720
export MAX_PADDED_DURATION=720
export PADDED_QUADRATIC_DURATION=40
export MIN_DURATION=0.12
export NUM_WORKERS=16
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=32
export USE_FP16=true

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
export VALID_MAX_DURATION=720
export VALID_NUM_WORKERS=16
export VALID_SAVE_PREDICTIONS=false

export MAX_SHARDS=0
export MAX_TRAIN_BATCHES=0
export SAVE_EVERY_N=1000
export AVERAGE_PERIOD=200
export LOG_INTERVAL=50
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export RUN_ID=ipapackpp_all_large_final_ctc_scratch_overnight_gh200_d720
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export WANDB=true
export WANDB_PROJECT=zipa-ipapack
export WANDB_RUN="${RUN_ID}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${EXP_DIR}/wandb"
export JOB_NAME=zipa_ctc_ctrl
export QUEUE=regular-g
export GROUP=gm64
export WALLTIME=08:00:00

if [[ "${MODE}" == "smoke" ]]; then
  export EPOCHS=1
  export MAX_TRAIN_BATCHES=50
  export SAVE_EVERY_N=50
  export AVERAGE_PERIOD=50
  export VALID_EVERY_EPOCHS=0
  export VALID_DECODE=false
  export RUN_ID=ipapackpp_all_large_final_ctc_scratch_overnight_gh200_d720_smoke
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export WANDB=false
  export WANDB_RUN="${RUN_ID}"
  export WANDB_DIR="${EXP_DIR}/wandb"
  export JOB_NAME=zctc_smoke
  export WALLTIME=00:05:00
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
