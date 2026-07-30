#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export ZIPA_ROOT
MODE="${MODE:-full}"
RESUME_BATCH="${RESUME_BATCH:-0}"
PADDED_GUARD_BUDGET="${PADDED_GUARD_BUDGET:-2800}"
if [[ "${MODE}" != "full" && "${MODE}" != "smoke" ]]; then
  echo "ERROR: MODE must be full or smoke; got ${MODE}" >&2
  exit 2
fi

# ZIPA-Large trained from scratch with final-layer OTTC supervision only.
export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export EPOCHS="${EPOCHS:-2}"
export CTC_LOSS_SCALE=1.0
export INTERMEDIATE_OTTC_POSITION=none
export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT

# Four GH200s using the throughput/stability balance selected by stress test.
# This gives an aggregate dynamic-batch ceiling of 6400 seconds per step.
export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export MAX_DURATION=1600
# Keep Lhotse's native transformer-aware dynamic batching unchanged.
export QUADRATIC_DURATION=40
# Add a second, padding-aware safety guard. It only splits a native Lhotse
# batch when batch_size * padded_transformer_cost exceeds this budget.
export MAX_PADDED_DURATION="${PADDED_GUARD_BUDGET}"
export PADDED_QUADRATIC_DURATION=40
export MIN_DURATION=0.12
export NUM_WORKERS=16
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=128
export USE_FP16=true

# Match the ZIPA-Large recipe where it is meaningful after increasing the
# effective batch: ScaledAdam + Eden are selected in train.py.
export BASE_LR=0.025
export LR_BATCHES=7500
export LR_EPOCHS=3.5
export REF_DURATION=600
export ENABLE_SPEC_AUG=true
export SPEC_AUG_NUM_FRAME_MASKS=20
export SPEC_AUG_MAX_MASK_FRACTION=0.3

# Do not interrupt training for step-level validation.  Use the fixed,
# language-balanced FLEURS dev collection once after each complete epoch.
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
export START_BATCH="${RESUME_BATCH}"
export RESUME_SAMPLER="${RESUME_SAMPLER:-true}"

export RUN_ID=ipapackpp_all_large_final_ottc_d1600_nb128_resume12000
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export WANDB=true
export WANDB_PROJECT=zipa-ipapack
export WANDB_RUN="${RUN_ID}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${EXP_DIR}/wandb"
export JOB_NAME="${JOB_NAME:-zipa_ot_s_d1600n128}"
if [[ "${RESUME_BATCH}" -gt 0 ]]; then
  export JOB_NAME="zipa_ot_r${RESUME_BATCH}_p${PADDED_GUARD_BUDGET}"
fi
export QUEUE=regular-g
export GROUP=gm64
export WALLTIME=24:00:00

if [[ "${MODE}" == "smoke" ]]; then
  export EPOCHS="${SMOKE_EPOCHS:-1}"
  export MAX_TRAIN_BATCHES=50
  export SAVE_EVERY_N=50
  export AVERAGE_PERIOD=50
  export VALID_EVERY_EPOCHS=0
  export VALID_DECODE=false
  export RUN_ID="ipapackpp_all_large_final_ottc_resume${RESUME_BATCH}_d1600_nb128_pad${PADDED_GUARD_BUDGET}_smoke"
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export WANDB_RUN="${RUN_ID}"
  export WANDB_DIR="${EXP_DIR}/wandb"
  export JOB_NAME="zot_r${RESUME_BATCH}_p${PADDED_GUARD_BUDGET}_sm"
  export WALLTIME=00:05:00
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
