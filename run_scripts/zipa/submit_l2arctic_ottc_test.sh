#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_init_zipa500k_5ep/best-valid-ter.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_init_zipa500k_5ep/test_best_valid_ter_greedy_16k}"
LOG_DIR="${LOG_DIR:-${ZIPA_ROOT}/run_logs/pbs_stdout}"
JOB_NAME="${JOB_NAME:-zipa_ottc_l2_test}"

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"
qsub -q "${QUEUE:-regular-g}" \
  -W "group_list=${GROUP:-gm64}" \
  -l "select=1:ncpus=${NCPUS:-8}:mpiprocs=1" \
  -l "walltime=${WALLTIME:-01:00:00}" \
  -N "${JOB_NAME}" \
  -o "${LOG_DIR}/${JOB_NAME}.out" \
  -v "ZIPA_ROOT=${ZIPA_ROOT},CHECKPOINT=${CHECKPOINT},OUTPUT_DIR=${OUTPUT_DIR}" \
  "${ZIPA_ROOT}/run_scripts/zipa/eval_l2arctic_ottc.pbs"
