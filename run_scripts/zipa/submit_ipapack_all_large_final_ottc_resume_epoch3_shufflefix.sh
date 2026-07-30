#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODE="${MODE:-full}"
SOURCE_EXP="${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000"
SOURCE_CHECKPOINT="${SOURCE_EXP}/epoch-3.pt"

if [[ ! -f "${SOURCE_CHECKPOINT}" ]]; then
  echo "ERROR: missing ${SOURCE_CHECKPOINT}" >&2
  exit 1
fi
if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: MODE must be smoke or full" >&2
  exit 2
fi

export ZIPA_ROOT
export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export START_EPOCH="${START_EPOCH:-4}"
export START_BATCH="${START_BATCH:-0}"
export RESUME_SAMPLER=true
export CTC_LOSS_SCALE=1.0
export INTERMEDIATE_OTTC_POSITION=none
export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT

export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export MAX_DURATION=1600
export QUADRATIC_DURATION=40
export MAX_PADDED_DURATION=2800
export PADDED_QUADRATIC_DURATION=40
export MIN_DURATION=0.12
export NUM_WORKERS=16
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=128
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
export SAVE_EVERY_N=1000
export AVERAGE_PERIOD=200
export LOG_INTERVAL=50
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export QUEUE=regular-g
export GROUP=gm64

if [[ "${MODE}" == "smoke" ]]; then
  export EPOCHS=4
  export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-20}"
  export VALID_EVERY_EPOCHS=0
  export VALID_DECODE=false
  export WANDB=false
  export RUN_ID=ipapackpp_all_large_final_ottc_epoch3_shufflefix_smoke
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export JOB_NAME=zot_e4_shuffle_sm
  export WALLTIME=00:05:00
  mkdir -p "${EXP_DIR}"
  if [[ ! -e "${EXP_DIR}/epoch-3.pt" ]]; then
    ln "${SOURCE_CHECKPOINT}" "${EXP_DIR}/epoch-3.pt"
  fi
else
  export EPOCHS="${EPOCHS:-10}"
  export MAX_TRAIN_BATCHES=0
  export WANDB=true
  export WANDB_PROJECT=zipa-ipapack
  export WANDB_RUN=ipapackpp_all_large_final_ottc_d1600_nb128_resume12000
  export WANDB_RUN_ID=obzwh05x
  export WANDB_MODE=online
  export WANDB_DIR="${SOURCE_EXP}/wandb"
  export RUN_ID=ipapackpp_all_large_final_ottc_d1600_nb128_resume12000
  export EXP_DIR="${SOURCE_EXP}"
  export JOB_NAME="${JOB_NAME:-zipa_ot_e4_10_shufflefix}"
  export WALLTIME="${WALLTIME:-24:00:00}"
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
