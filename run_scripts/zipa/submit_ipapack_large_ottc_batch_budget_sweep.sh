#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
INIT_CKPT="${INIT_CKPT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_scratch_2ep_gh200_d720/checkpoint-12000.pt}"
BUDGETS="${1:-${BUDGETS:-1600 2000 2400}}"
NATIVE_NUM_BUCKETS="${2:-${NUM_BUCKETS:-32}}"
RUN_TAG="${3:-${RUN_TAG:-}}"

if [[ -n "${RUN_TAG}" ]]; then
  RUN_SUFFIX="_${RUN_TAG}"
else
  RUN_SUFFIX=""
fi

if [[ ! -f "${INIT_CKPT}" ]]; then
  echo "ERROR: missing initialization checkpoint: ${INIT_CKPT}" >&2
  exit 2
fi

for budget in ${BUDGETS}; do
  export LOSS_TYPE=ottc
  export MODEL_SIZE=large
  export DATA_SCOPE=all
  export EPOCHS=1
  export CTC_LOSS_SCALE=1.0
  export INTERMEDIATE_OTTC_POSITION=none
  export INTERMEDIATE_OTTC_LOSS_SCALE=0.0

  export NNODES=4
  export NPROC_PER_NODE=1
  export NCPUS=32
  export QUEUE=regular-g
  export GROUP=gm64
  export WALLTIME=00:10:00

  # Benchmark Lhotse's native transformer-aware DynamicBucketingSampler.
  # Keep the optional post-sampler implementation disabled.
  export MAX_DURATION="${budget}"
  export QUADRATIC_DURATION=40
  export MAX_PADDED_DURATION=0
  export PADDED_QUADRATIC_DURATION=40
  export MIN_DURATION=0.12
  export NUM_WORKERS=16
  export PREFETCH_FACTOR=2
  export PIN_MEMORY=true
  export NUM_BUCKETS="${NATIVE_NUM_BUCKETS}"
  export USE_FP16=true

  export ENABLE_SPEC_AUG=true
  export SPEC_AUG_NUM_FRAME_MASKS=20
  export SPEC_AUG_MAX_MASK_FRACTION=0.3
  export BASE_LR=0.025
  export LR_BATCHES=7500
  export LR_EPOCHS=3.5
  export REF_DURATION=600

  export INIT_CHECKPOINT="${INIT_CKPT}"
  export INIT_MODULES=
  export INIT_STRICT=false
  export START_EPOCH=1
  export START_BATCH=0

  export MAX_SHARDS=0
  export MAX_TRAIN_BATCHES=120
  export VALID_INTERVAL=1000000
  export VALID_EVERY_EPOCHS=0
  export VALID_DECODE=false
  export SAVE_EVERY_N=100000
  export AVERAGE_PERIOD=100000
  export LOG_INTERVAL=10
  export WANDB=false
  export MONITOR_INTERVAL=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

  export RUN_ID="ipapack_large_ottc_native_b${budget}_nb${NUM_BUCKETS}_bench${RUN_SUFFIX}"
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export JOB_NAME="zot_b${budget}_n${NUM_BUCKETS}${RUN_SUFFIX}"

  mkdir -p "${EXP_DIR}"
  bash "${ZIPA_ROOT}/run_scripts/zipa/submit_multinode.sh"
done
