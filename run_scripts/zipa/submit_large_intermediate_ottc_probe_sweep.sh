#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODE="${MODE:-smoke}"
INIT_CHECKPOINT_DEFAULT="/work/gm64/m64000/IF-MDD/zipa_try/zipa-large-crctc-ns-800k/zipa_large_crctc_0.5_scale_800000_avg10.pth"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${INIT_CHECKPOINT_DEFAULT}}"

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "ERROR: MODE must be smoke or full; got ${MODE}" >&2
  exit 2
fi
if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: initialization checkpoint is missing: ${INIT_CHECKPOINT}" >&2
  exit 2
fi

if [[ "${MODE}" == "smoke" ]]; then
  RUN_SUFFIX="_gh200_smoke"
  RUN_WALLTIME="00:05:00"
  RUN_MAX_TRAIN_BATCHES=20
  RUN_MAX_DURATION=1100
  JOB_PREFIX="zpfs"
  RUN_VALID_EVERY_EPOCHS=0
  RUN_VALID_INTERVAL=999999999
  RUN_VALID_DECODE=false
  RUN_VALID_SAVE_PREDICTIONS=false
else
  RUN_SUFFIX="_gh200"
  RUN_WALLTIME="02:00:00"
  # The all-SHAR iterator previously hung while naturally exhausting around
  # 1500 batches at max_duration=80. GH200 testing supports 1100 seconds/rank;
  # cap at 100 batches before natural exhaustion, then validate/checkpoint.
  RUN_MAX_TRAIN_BATCHES=100
  RUN_MAX_DURATION=1100
  JOB_PREFIX="zpf"
  RUN_VALID_EVERY_EPOCHS=1
  RUN_VALID_INTERVAL=3000
  RUN_VALID_DECODE=true
  RUN_VALID_SAVE_PREDICTIONS=true
fi

submit_epoch() {
  local label="$1"
  local position="$2"
  local epoch="$3"
  local dependency="${4:-}"
  local exp_dir="${ZIPA_ROOT}/zipformer/exp/large_ctc_ottc_probe_${label}_norm_3ep${RUN_SUFFIX}"
  local job_name="${JOB_PREFIX}_${label}_e${epoch}"
  local output

  output="$(
    export ZIPA_ROOT
    export LOSS_TYPE=ctc
    export MODEL_SIZE=large
    export DATA_SCOPE=all
    export EPOCHS="${epoch}"
    export START_EPOCH="${epoch}"
    export START_BATCH=0
    export NNODES=4
    export NPROC_PER_NODE=1
    export NCPUS=32
    export WALLTIME="${RUN_WALLTIME}"
    export QUEUE=regular-g
    export GROUP=gm64
    export MAX_DURATION="${RUN_MAX_DURATION}"
    export VALID_MAX_DURATION=300
    export MAX_TRAIN_BATCHES="${RUN_MAX_TRAIN_BATCHES}"
    export NUM_WORKERS=16
    export VALID_NUM_WORKERS=0
    export PREFETCH_FACTOR=2
    export PIN_MEMORY=true
    export NUM_BUCKETS=32
    export ENABLE_SPEC_AUG=true
    export SPEC_AUG_NUM_FRAME_MASKS=20
    export SPEC_AUG_MAX_MASK_FRACTION=0.3
    export USE_FP16=true
    export BASE_LR=0.003
    export LOG_INTERVAL=10
    export LR_BATCHES=7500
    export LR_EPOCHS=3.5
    export REF_DURATION=600
    export CTC_LOSS_SCALE=0.5
    export INTERMEDIATE_OTTC_POSITION="${position}"
    export INTERMEDIATE_OTTC_LOSS_SCALE=0.5
    export NORMALIZE_CTC_OTTC_LOSSES=true
    export CUDA_LAUNCH_BLOCKING=1
    export VALID_EVERY_EPOCHS="${RUN_VALID_EVERY_EPOCHS}"
    export VALID_INTERVAL="${RUN_VALID_INTERVAL}"
    export VALID_DECODE="${RUN_VALID_DECODE}"
    export VALID_SAVE_PREDICTIONS="${RUN_VALID_SAVE_PREDICTIONS}"
    export SAVE_EVERY_N=50
    export AVERAGE_PERIOD=50
    export SEED=42
    export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
    export RUN_ID="large_ctc_ottc_probe_${label}_norm_3ep${RUN_SUFFIX}"
    export EXP_DIR="${exp_dir}"
    export JOB_NAME="${job_name}"
    if [[ "${epoch}" == "1" ]]; then
      export INIT_CHECKPOINT
      export INIT_MODULES=encoder
      export INIT_STRICT=true
    else
      unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT
    fi
    if [[ -n "${dependency}" ]]; then
      export DEPEND_AFTEROK="${dependency}"
    else
      unset DEPEND_AFTEROK
    fi
    bash "${ZIPA_ROOT}/run_scripts/zipa/submit_multinode.sh"
  )"
  printf '%s\n' "${output}" >&2
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'dryrun-%s-e%s\n' "${label}" "${epoch}"
  else
    printf '%s\n' "${output}" | tail -n 1
  fi
}

submit_baseline_epoch() {
  local epoch="$1"
  local dependency="${2:-}"
  local exp_dir="${ZIPA_ROOT}/zipformer/exp/large_ctc_baseline_norm_3ep${RUN_SUFFIX}"
  local output

  output="$(
    export ZIPA_ROOT
    export LOSS_TYPE=ctc
    export MODEL_SIZE=large
    export DATA_SCOPE=all
    export EPOCHS="${epoch}"
    export START_EPOCH="${epoch}"
    export START_BATCH=0
    export NNODES=4
    export NPROC_PER_NODE=1
    export NCPUS=32
    export WALLTIME="${RUN_WALLTIME}"
    export QUEUE=regular-g
    export GROUP=gm64
    export MAX_DURATION="${RUN_MAX_DURATION}"
    export VALID_MAX_DURATION=300
    export MAX_TRAIN_BATCHES="${RUN_MAX_TRAIN_BATCHES}"
    export NUM_WORKERS=16
    export VALID_NUM_WORKERS=0
    export PREFETCH_FACTOR=2
    export PIN_MEMORY=true
    export NUM_BUCKETS=32
    export ENABLE_SPEC_AUG=true
    export SPEC_AUG_NUM_FRAME_MASKS=20
    export SPEC_AUG_MAX_MASK_FRACTION=0.3
    export USE_FP16=true
    export BASE_LR=0.003
    export LOG_INTERVAL=10
    export LR_BATCHES=7500
    export LR_EPOCHS=3.5
    export REF_DURATION=600
    export CTC_LOSS_SCALE=1.0
    export INTERMEDIATE_OTTC_POSITION=none
    export INTERMEDIATE_OTTC_LOSS_SCALE=0.0
    export NORMALIZE_CTC_OTTC_LOSSES=true
    export CUDA_LAUNCH_BLOCKING=1
    export VALID_EVERY_EPOCHS="${RUN_VALID_EVERY_EPOCHS}"
    export VALID_INTERVAL="${RUN_VALID_INTERVAL}"
    export VALID_DECODE="${RUN_VALID_DECODE}"
    export VALID_SAVE_PREDICTIONS="${RUN_VALID_SAVE_PREDICTIONS}"
    export SAVE_EVERY_N=50
    export AVERAGE_PERIOD=50
    export SEED=42
    export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"
    export RUN_ID="large_ctc_baseline_norm_3ep${RUN_SUFFIX}"
    export EXP_DIR="${exp_dir}"
    export JOB_NAME="${JOB_PREFIX}_base_e${epoch}"
    if [[ "${epoch}" == "1" ]]; then
      export INIT_CHECKPOINT
      export INIT_MODULES=encoder
      export INIT_STRICT=true
    else
      unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT
    fi
    if [[ -n "${dependency}" ]]; then
      export DEPEND_AFTEROK="${dependency}"
    else
      unset DEPEND_AFTEROK
    fi
    bash "${ZIPA_ROOT}/run_scripts/zipa/submit_multinode.sh"
  )"
  printf '%s\n' "${output}" >&2
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'dryrun-baseline-e%s\n' "${epoch}"
  else
    printf '%s\n' "${output}" | tail -n 1
  fi
}

if [[ "${MODE}" == "smoke" ]]; then
  submit_baseline_epoch 1
  submit_epoch q25 quarter 1
  submit_epoch q50 middle 1
  submit_epoch q75 three-quarter 1
  exit 0
fi

baseline_job="$(submit_baseline_epoch 1)"
q25_job="$(submit_epoch q25 quarter 1)"
q50_job="$(submit_epoch q50 middle 1)"
q75_job="$(submit_epoch q75 three-quarter 1)"

for epoch in 2 3; do
  baseline_job="$(submit_baseline_epoch "${epoch}" "${baseline_job}")"
  q25_job="$(submit_epoch q25 quarter "${epoch}" "${q25_job}")"
  q50_job="$(submit_epoch q50 middle "${epoch}" "${q50_job}")"
  q75_job="$(submit_epoch q75 three-quarter "${epoch}" "${q75_job}")"
done

printf 'baseline_final_job=%s\n' "${baseline_job}"
printf 'q25_final_job=%s\n' "${q25_job}"
printf 'q50_final_job=%s\n' "${q50_job}"
printf 'q75_final_job=%s\n' "${q75_job}"
