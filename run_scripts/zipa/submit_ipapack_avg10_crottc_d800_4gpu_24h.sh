#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODE="${MODE:-smoke}"
SOURCE_EXP="${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000"
INIT_CHECKPOINT="${SOURCE_EXP}/epoch-1-10-avg10.pt"

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: missing avg10 initializer: ${INIT_CHECKPOINT}" >&2
  exit 1
fi
if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: MODE must be smoke or full" >&2
  exit 2
fi

export ZIPA_ROOT
export LOSS_TYPE=crottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export START_EPOCH=1
export START_BATCH=0
export RESUME_SAMPLER=true
export INIT_CHECKPOINT
export INIT_MODULES=
export INIT_STRICT=true

# CR forms two augmented views, so halve the prior OTTC per-rank duration
# budget from 1600 to 800 while preserving the same four-node topology.
export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export MAX_DURATION="${MAX_DURATION:-800}"
export MIN_DURATION=0.12
export QUADRATIC_DURATION=40
export MAX_PADDED_DURATION=1400
export PADDED_QUADRATIC_DURATION=40
export NUM_WORKERS=16
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=128
export USE_FP16=true

export CTC_LOSS_SCALE=1.0
export CR_LOSS_SCALE="${CR_LOSS_SCALE:-0.15}"
export INTERMEDIATE_OTTC_POSITION=none
export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
export BASE_LR=0.025
export LR_BATCHES=7500
export LR_EPOCHS=3.5
export REF_DURATION=600
# CR applies independent SpecAugment views inside model.forward(); the outer
# dataloader augmentation must stay disabled to avoid a third shared view.
export ENABLE_SPEC_AUG=false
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
export LOG_INTERVAL=10
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export QUEUE=regular-g
export GROUP=gm64

if [[ "${MODE}" == "smoke" ]]; then
  export EPOCHS=1
  export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-20}"
  export VALID_EVERY_EPOCHS=0
  export VALID_DECODE=false
  export WANDB=false
  export RUN_ID=ipapackpp_all_large_avg10_crottc_d800_nb128_smoke
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export JOB_NAME=zcr_ot_a10_sm
  export WALLTIME=00:05:00
else
  export EPOCHS="${EPOCHS:-100}"
  export MAX_TRAIN_BATCHES=0
  export WANDB=true
  export WANDB_PROJECT=zipa-ipapack
  export WANDB_RUN=ipapackpp_all_large_avg10_crottc_d800_nb128_24h
  export WANDB_MODE=online
  export RUN_ID=ipapackpp_all_large_avg10_crottc_d800_nb128_24h
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export WANDB_DIR="${EXP_DIR}/wandb"
  export JOB_NAME=zcr_ot_a10_24h
  export WALLTIME=24:00:00
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
