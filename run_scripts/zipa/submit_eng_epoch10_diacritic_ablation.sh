#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODE="${MODE:-smoke}"
VARIANT="${VARIANT:-all}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/epoch-10.pt}"
TARGET_VOCAB="${TARGET_VOCAB:-${ZIPA_ROOT}/ipa_simplified/english_ipa_target_vocabs.json}"

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: MODE must be smoke or full; got ${MODE}" >&2
  exit 2
fi
if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: missing epoch-10 initialization checkpoint: ${INIT_CHECKPOINT}" >&2
  exit 2
fi
if [[ ! -f "${TARGET_VOCAB}" ]]; then
  echo "ERROR: missing English target vocabulary: ${TARGET_VOCAB}" >&2
  exit 2
fi

variants=(
  unicode
  unicode_reduced
  panphon
  panphon_reduced
  panphon_base_diacritic_multilabel
)
if [[ "${VARIANT}" != "all" ]]; then
  variants=("${VARIANT}")
fi

submit_one() {
  local target_mode="$1"
  local short_name init_strict
  case "${target_mode}" in
    unicode)
      short_name=u
      init_strict=true
      ;;
    unicode_reduced)
      short_name=ur
      init_strict=true
      ;;
    panphon)
      short_name=p
      init_strict=false
      ;;
    panphon_reduced)
      short_name=pr
      init_strict=false
      ;;
    panphon_base_diacritic_multilabel)
      short_name=dm
      init_strict=false
      ;;
    *)
      echo "ERROR: unsupported VARIANT=${target_mode}" >&2
      return 2
      ;;
  esac

  export ZIPA_ROOT
  export LOSS_TYPE=ottc
  export MODEL_SIZE=large
  export DATA_SCOPE=english
  export EPOCHS=1000
  export START_EPOCH=1
  export START_BATCH=0
  export RESUME_SAMPLER=false
  export INIT_CHECKPOINT
  export INIT_MODULES=
  export INIT_STRICT="${init_strict}"
  export TARGET_MODE="${target_mode}"
  export TARGET_VOCAB
  export DIACRITIC_LOSS_SCALE=0.25

  # Four GH200 nodes, matching the epoch-10 OTTC continuation architecture.
  export NNODES=4
  export NPROC_PER_NODE=1
  export NCPUS=32
  export QUEUE=regular-g
  export GROUP=gm64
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
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

  export BASE_LR=0.003
  export LR_BATCHES=7500
  export LR_EPOCHS=3.5
  export REF_DURATION=600
  export CTC_LOSS_SCALE=1.0
  export INTERMEDIATE_OTTC_POSITION=none
  export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
  export NORMALIZE_CTC_OTTC_LOSSES=false
  export ENABLE_SPEC_AUG=true
  export SPEC_AUG_NUM_FRAME_MASKS=20
  export SPEC_AUG_MAX_MASK_FRACTION=0.3
  export VALID_EVERY_EPOCHS=0
  export VALID_INTERVAL=1000
  export VALID_DECODE=true
  export VALID_MAX_DURATION=720
  export VALID_NUM_WORKERS=16
  export VALID_SAVE_PREDICTIONS=false
  export MAX_SHARDS=0
  export MAX_TRAIN_BATCHES=0
  export SAVE_EVERY_N=1000
  export KEEP_LAST_K=100
  export AVERAGE_PERIOD=200
  export LOG_INTERVAL=50
  export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
  export WANDB=true
  export WANDB_PROJECT=zipa-diacritic-eng
  export WANDB_MODE="${WANDB_MODE:-offline}"

  local suffix=""
  if [[ "${MODE}" == "smoke" ]]; then
    suffix="_smoke"
    export EPOCHS=1
    export WALLTIME=00:05:00
    export MAX_TRAIN_BATCHES=1
    export SAVE_EVERY_N=1
    export KEEP_LAST_K=2
    export AVERAGE_PERIOD=1
    export VALID_INTERVAL=999999999
    export VALID_DECODE=false
    export NUM_WORKERS=2
    export VALID_NUM_WORKERS=1
    export JOB_NAME="zed_${short_name}_sm"
  else
    export WALLTIME=04:00:00
    export JOB_NAME="zed_${short_name}_4h"
  fi

  export RUN_ID="eng_e10_ottc_${target_mode}${suffix}"
  export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
  export WANDB_RUN="${RUN_ID}"
  export WANDB_DIR="${EXP_DIR}/wandb"

  echo "ABlation mode=${MODE} target=${target_mode} exp=${EXP_DIR}"
  (
    cd "${ZIPA_ROOT}"
    bash run_scripts/zipa/submit_multinode.sh
  )
}

for variant in "${variants[@]}"; do
  submit_one "${variant}"
done
