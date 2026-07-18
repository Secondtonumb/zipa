#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
NNODES="${NNODES:-2}"
NCPUS="${NCPUS:-32}"
QUEUE="${QUEUE:-regular-g}"
GROUP="${GROUP:-gm64}"
WALLTIME="${WALLTIME:-02:00:00}"
JOB_NAME="${JOB_NAME:-zipa_${LOSS_TYPE:-ctc}_${NNODES}n}"
LOG_DIR="${LOG_DIR:-${ZIPA_ROOT}/run_logs/pbs_stdout}"
mkdir -p "${LOG_DIR}"

DATA_SCOPE="${DATA_SCOPE:-smoke}"
if [[ "${DATA_SCOPE}" == "smoke" ]]; then
  EPOCHS="${EPOCHS:-1}"
else
  EPOCHS="${EPOCHS:-30}"
fi
variables="ZIPA_ROOT=${ZIPA_ROOT},LOSS_TYPE=${LOSS_TYPE:-ctc},MODEL_SIZE=${MODEL_SIZE:-small},DATA_SCOPE=${DATA_SCOPE},EPOCHS=${EPOCHS},NPROC_PER_NODE=${NPROC_PER_NODE:-1},USE_FP16=${USE_FP16:-true}"
for name in MAX_TRAIN_BATCHES MAX_SHARDS MAX_DURATION NUM_WORKERS START_EPOCH BASE_LR LABEL_PRIOR_SCALE LABEL_PRIOR_MOMENTUM CR_LOSS_SCALE EXP_DIR TRAIN_SHAR_DIRS VALID_SHAR_DIRS UNSUP_SHAR_DIRS RUN_ID; do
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
  "${ZIPA_ROOT}/run_scripts/zipa/train_multinode.pbs"
)

printf 'Submitting:'
printf ' %q' "${cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi
"${cmd[@]}"
