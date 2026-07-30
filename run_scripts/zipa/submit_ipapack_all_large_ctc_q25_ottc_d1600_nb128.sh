#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODE="${MODE:-full}"
PROBE_LABEL="${PROBE_LABEL:-q25}"
HYBRID_MAX_DURATION="${HYBRID_MAX_DURATION:-240}"
HYBRID_USE_FP16="${HYBRID_USE_FP16:-false}"
RUN_TAG="${RUN_TAG:-}"
BASE_LR="${BASE_LR:-0.0015}"
LR_TAG="${LR_TAG:-lr1p5e3}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-/work/gm64/m64000/IF-MDD/zipa_try/zipa-large-crctc-ns-800k/zipa_large_crctc_0.5_scale_800000_avg10.pth}"

if [[ "${MODE}" != "full" && "${MODE}" != "smoke" ]]; then
  echo "ERROR: MODE must be full or smoke; got ${MODE}" >&2
  exit 2
fi
if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: missing initialization checkpoint: ${INIT_CHECKPOINT}" >&2
  exit 2
fi
case "${PROBE_LABEL}" in
  q25) PROBE_POSITION=quarter ;;
  q75) PROBE_POSITION=three-quarter ;;
  *)
    echo "ERROR: PROBE_LABEL must be q25 or q75; got ${PROBE_LABEL}" >&2
    exit 2
    ;;
esac

# Final CR-CTC plus a q25 or q75 intermediate OTTC probe.
export ZIPA_ROOT
export LOSS_TYPE=crctc
export MODEL_SIZE=large
export DATA_SCOPE=all
export EPOCHS=2
export CTC_LOSS_SCALE=0.5
export INTERMEDIATE_OTTC_POSITION="${PROBE_POSITION}"
export INTERMEDIATE_OTTC_LOSS_SCALE=0.5
export NORMALIZE_CTC_OTTC_LOSSES=true
export CR_LOSS_SCALE=0.15

# Model-only initialization from the public ZIPA-Large CRCTC-NS 800k model:
# Load every shape-compatible public parameter, including the final CTC head;
# the new intermediate OTTC head remains freshly initialized.
export INIT_CHECKPOINT
export INIT_MODULES=
export INIT_STRICT=false
export START_EPOCH=1
export START_BATCH=0
export RESUME_SAMPLER=false

export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export QUEUE=regular-g
export GROUP=gm64
export MAX_DURATION="${HYBRID_MAX_DURATION}"
export QUADRATIC_DURATION=40
export MAX_PADDED_DURATION=0
export PADDED_QUADRATIC_DURATION=40
export MIN_DURATION=0.12
export NUM_WORKERS=16
export PREFETCH_FACTOR=2
export PIN_MEMORY=true
export NUM_BUCKETS=128
# The CR path is kept in FP32: on this CUDA stack its BF16 autocast forward
# can fail with an asynchronous illegal-memory-access before the first loss.
export USE_FP16="${HYBRID_USE_FP16}"

export BASE_LR
export LR_BATCHES=7500
export LR_EPOCHS=3.5
export REF_DURATION=600
# CR-CTC constructs two independently augmented views inside the model.
export ENABLE_SPEC_AUG=false
export SPEC_AUG_NUM_FRAME_MASKS=20
export SPEC_AUG_MAX_MASK_FRACTION=0.3

export VALID_SCOPE=fleurs_balanced
export VALID_EVERY_EPOCHS=1
export VALID_DECODE=true
export VALID_MAX_DURATION=300
export VALID_NUM_WORKERS=16
export VALID_SAVE_PREDICTIONS=false

export MAX_SHARDS=0
export MAX_TRAIN_BATCHES=0
export SAVE_EVERY_N=1000
export AVERAGE_PERIOD=200
export LOG_INTERVAL=50
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Required by this repo's CR-CTC CUDA path: without synchronization the first
# step can succeed and the next one reports a delayed illegal memory access.
export CUDA_LAUNCH_BLOCKING="${CR_CUDA_LAUNCH_BLOCKING:-1}"

PRECISION_TAG=fp32
if [[ "${HYBRID_USE_FP16}" == "true" ]]; then
  PRECISION_TAG=bf16
fi
export RUN_ID="ipapackpp_all_large_crctc05_cr015_${PROBE_LABEL}ottc05_d${HYBRID_MAX_DURATION}_nb128_${PRECISION_TAG}_public800k_${LR_TAG}"
if [[ -n "${RUN_TAG}" ]]; then
  export RUN_ID="${RUN_ID}_${RUN_TAG}"
fi
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export JOB_NAME="zipa_c${PROBE_LABEL}_d${HYBRID_MAX_DURATION}n128"
if [[ -n "${RUN_TAG}" ]]; then
  export JOB_NAME="${JOB_NAME}_${RUN_TAG}"
fi
export WALLTIME=24:00:00
export WANDB=true
export WANDB_PROJECT=zipa-ipapack
export WANDB_RUN="${RUN_ID}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${EXP_DIR}/wandb"

if [[ "${MODE}" == "smoke" ]]; then
  export EPOCHS=1
  export MAX_TRAIN_BATCHES="${SMOKE_MAX_TRAIN_BATCHES:-420}"
  export SAVE_EVERY_N="${MAX_TRAIN_BATCHES}"
  export AVERAGE_PERIOD="${MAX_TRAIN_BATCHES}"
  export LOG_INTERVAL=10
  export VALID_EVERY_EPOCHS=0
  export VALID_DECODE=false
  export RUN_ID="ipapackpp_all_large_crctc05_cr015_${PROBE_LABEL}ottc05_d${HYBRID_MAX_DURATION}_nb128_${PRECISION_TAG}_public800k_${LR_TAG}_smoke"
  if [[ -n "${RUN_TAG}" ]]; then
    export RUN_ID="${RUN_ID}_${RUN_TAG}"
  fi
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export JOB_NAME="zc${PROBE_LABEL}_${HYBRID_MAX_DURATION}_sm"
  if [[ -n "${RUN_TAG}" ]]; then
    export JOB_NAME="${JOB_NAME}_${RUN_TAG}"
  fi
  export WALLTIME="${SMOKE_WALLTIME:-00:35:00}"
  export WANDB_RUN="${RUN_ID}"
  export WANDB_MODE=offline
  export WANDB_DIR="${EXP_DIR}/wandb"
fi

mkdir -p "${EXP_DIR}"
cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
