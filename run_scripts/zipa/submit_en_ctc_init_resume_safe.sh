#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
SOURCE_EXP="${ZIPA_ROOT}/zipformer/exp/en_cv_libri_ctc_720_init_zipa_cr500k_lr1e4_fp32_pfer"
SOURCE_CHECKPOINT="${SOURCE_EXP}/checkpoint-2000.pt"
MODE="${MODE:-full}"

if [[ ! -f "${SOURCE_CHECKPOINT}" ]]; then
  echo "ERROR: resume checkpoint is missing: ${SOURCE_CHECKPOINT}" >&2
  exit 2
fi

export ZIPA_ROOT
export LANGUAGE_SCOPE=en
export LOSS_TYPE=ctc
export MODEL_SIZE=small
export DATA_SCOPE=all
export EPOCHS=20
export NNODES=2
export NPROC_PER_NODE=1
export NCPUS=32
export QUEUE=regular-g
export GROUP=gm64
export NUM_WORKERS=4
export USE_FP16=false
export BASE_LR=0.0001
export MAX_DURATION=480
export QUADRATIC_DURATION=25
export START_BATCH=2000
export SAVE_EVERY_N=1000
export AVERAGE_PERIOD=200
export VALID_EVERY_EPOCHS=1
export VALID_INTERVAL=10000
export VALID_DECODE=true
export MONITOR_INTERVAL=5
export CUDA_LAUNCH_BLOCKING=1
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"

unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT
unset TRAIN_SHAR_DIRS VALID_SHAR_DIRS
unset PYTORCH_CUDA_ALLOC_CONF

case "${MODE}" in
  smoke)
    export EPOCHS=1
    export WALLTIME=00:10:00
    export MAX_TRAIN_BATCHES=200
    export SAVE_EVERY_N=200
    export VALID_EVERY_EPOCHS=0
    export VALID_INTERVAL=999999999
    export VALID_DECODE=false
    export RUN_ID=en_cv_libri_ctc_resume2000_d480_q25_smoke
    export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
    export JOB_NAME=zipa_en_ctc_sm
    mkdir -p "${EXP_DIR}"
    ln -f "${SOURCE_CHECKPOINT}" "${EXP_DIR}/checkpoint-2000.pt"
    ;;
  full)
    export EPOCHS=1
    export WALLTIME=02:00:00
    export MAX_TRAIN_BATCHES=0
    export RUN_ID=en_cv_libri_ctc_720_init_zipa_cr500k_lr1e4_fp32_pfer
    export EXP_DIR="${SOURCE_EXP}"
    export JOB_NAME=zipa_en_ctc_r
    ;;
  *)
    echo "ERROR: MODE must be smoke or full; got ${MODE}" >&2
    exit 2
    ;;
esac

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
