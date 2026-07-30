#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
NNODES="${NNODES:-4}"
NCPUS="${NCPUS:-16}"
WALLTIME="${WALLTIME:-24:00:00}"
QUEUE="${QUEUE:-regular-g}"
GROUP="${GROUP:-gm64}"
JOB_NAME="${JOB_NAME:-wavlm_ottc_ipa_all}"
LOG_DIR="${LOG_DIR:-${ZIPA_ROOT}/run_logs/pbs_stdout}"

export DATA_SCOPE="${DATA_SCOPE:-all}"
export NUM_EPOCHS="${NUM_EPOCHS:-1}"
export MAX_DURATION="${MAX_DURATION:-180}"
export QUADRATIC_DURATION="${QUADRATIC_DURATION:-25}"
export NUM_WORKERS="${NUM_WORKERS:-2}"
export VALID_NUM_WORKERS="${VALID_NUM_WORKERS:-1}"
export HEAD_LR="${HEAD_LR:-0.0002}"
export WAVLM_LR="${WAVLM_LR:-0.00002}"
export EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/wavlm_ottc_ipapack_all_ipa_target_init_4gpu}"

mkdir -p "${LOG_DIR}"
variables="ZIPA_ROOT=${ZIPA_ROOT},DATA_SCOPE=${DATA_SCOPE},NUM_EPOCHS=${NUM_EPOCHS},MAX_DURATION=${MAX_DURATION},QUADRATIC_DURATION=${QUADRATIC_DURATION},NUM_WORKERS=${NUM_WORKERS},VALID_NUM_WORKERS=${VALID_NUM_WORKERS},HEAD_LR=${HEAD_LR},WAVLM_LR=${WAVLM_LR},EXP_DIR=${EXP_DIR}"
for name in INIT_CHECKPOINT MAX_SHARDS MAX_TRAIN_BATCHES MAX_VALID_BATCHES ACCUM_GRAD USE_FP16 FREEZE_WAVLM RESUME LOG_INTERVAL SAVE_EVERY_BATCHES; do
  if [[ -n "${!name:-}" ]]; then
    variables="${variables},${name}=${!name}"
  fi
done

cmd=(
  qsub -q "${QUEUE}" -W "group_list=${GROUP}"
  -l "select=${NNODES}:ncpus=${NCPUS}:mpiprocs=1"
  -l "walltime=${WALLTIME}"
  -N "${JOB_NAME}"
  -o "${LOG_DIR}/${JOB_NAME}.out"
  -v "${variables}"
  "${ZIPA_ROOT}/run_scripts/zipa/train_wavlm_ottc_ipapack_multinode.pbs"
)

printf 'Submitting:'
printf ' %q' "${cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi
"${cmd[@]}"
