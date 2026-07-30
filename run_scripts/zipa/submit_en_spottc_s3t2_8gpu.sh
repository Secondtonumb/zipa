#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODE="${MODE:-smoke}"
TOPOLOGY_MODE="${TOPOLOGY_MODE:?Set TOPOLOGY_MODE to s3t2 or s3t2ss}"
SEED="${SEED:-42}"
SOURCE_EXP="${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000"
INIT_CHECKPOINT="${SOURCE_EXP}/epoch-1-10-avg10.pt"

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: missing initializer: ${INIT_CHECKPOINT}" >&2
  exit 1
fi
if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: MODE must be smoke or full" >&2
  exit 2
fi

case "${TOPOLOGY_MODE}" in
  s3t2)
    topology="s3_t2"
    decode="s3t2_greedy_complete"
    topology_label="s3t2"
    ;;
  s3t2ss)
    topology="s3_t2_star_star"
    decode="s3t2_star_star_greedy_complete"
    topology_label="s3t2ss"
    ;;
  *)
    echo "ERROR: TOPOLOGY_MODE must be s3t2 or s3t2ss" >&2
    exit 2
    ;;
esac

export ZIPA_ROOT
export LANGUAGE_SCOPE=en
export LOSS_TYPE=subphonetic_ottc
export SUBPHONETIC_TOPOLOGY="${topology}"
export SUBPHONETIC_DECODE="${decode}"
export TOPOLOGY_FORWARD_SCALE="${TOPOLOGY_FORWARD_SCALE:-1.0}"
case "${TOPOLOGY_FORWARD_SCALE}" in
  0|0.0)
    forward_label="nofs"
    ;;
  1|1.0)
    forward_label="tfs1"
    ;;
  *)
    forward_label="tfs${TOPOLOGY_FORWARD_SCALE//./p}"
    ;;
esac
export MODEL_SIZE=large
export DATA_SCOPE=all
export START_EPOCH=1
export START_BATCH=0
export RESUME_SAMPLER=true
export INIT_CHECKPOINT
# Preserve the mature acoustic encoder, but leave both the 379-row S0/S1/S2
# classifier and its new OTTC frame-weight head randomly initialized.
export INIT_MODULES=encoder
export INIT_STRICT=true
export SEED

export NNODES=8
export NPROC_PER_NODE=1
export NCPUS=32
export MAX_DURATION=1600
export MIN_DURATION=0.12
export QUADRATIC_DURATION=40
export MAX_PADDED_DURATION=2800
export PADDED_QUADRATIC_DURATION=40
export NUM_WORKERS=12
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=128
export USE_FP16=true

export CTC_LOSS_SCALE=1.0
export BASE_LR=0.001
export LR_BATCHES=7500
export LR_EPOCHS=3.5
export REF_DURATION=600
export ENABLE_SPEC_AUG=true
export SPEC_AUG_NUM_FRAME_MASKS=20
export SPEC_AUG_MAX_MASK_FRACTION=0.3

export VALID_EVERY_EPOCHS=1
export VALID_DECODE=true
# The English dev set has only two SHAR sources, which leaves empty validation
# partitions under 8-way DDP. Use the 77-source FLEURS dev pool for in-training
# health checks; English dev/test decoding is run separately from checkpoints.
export VALID_SCOPE=fleurs_balanced
export VALID_MAX_DURATION=720
export VALID_NUM_WORKERS=12
export VALID_SAVE_PREDICTIONS=true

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
  export VALID_SAVE_PREDICTIONS=false
  export WANDB=false
  export RUN_ID="en_spottc_${topology_label}_${forward_label}_seed${SEED}_8gpu_d1600_smoke"
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export JOB_NAME="zensp_${topology_label}_${forward_label}_sm"
  export WALLTIME=00:05:00
else
  export EPOCHS="${EPOCHS:-20}"
  export MAX_TRAIN_BATCHES=0
  export WANDB=true
  export WANDB_PROJECT=zipa-ipapack
  export WANDB_RUN="en_spottc_${topology_label}_${forward_label}_seed${SEED}_8gpu_d1600"
  export WANDB_MODE=online
  export RUN_ID="${WANDB_RUN}"
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export WANDB_DIR="${EXP_DIR}/wandb"
  export JOB_NAME="zensp_${topology_label}_${forward_label}"
  export WALLTIME="${WALLTIME:-12:00:00}"
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
