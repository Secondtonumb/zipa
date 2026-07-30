#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the checkpoint to evaluate}"
OUTPUT_ROOT="${OUTPUT_ROOT:?Set OUTPUT_ROOT for paper-eval results}"
MODEL_LABEL="${MODEL_LABEL:?Set MODEL_LABEL for summary tables}"
JOB_PREFIX="${JOB_PREFIX:-zpe}"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Missing checkpoint: ${CHECKPOINT}" >&2
  exit 1
fi

mkdir -p "${ZIPA_ROOT}/run_logs/pbs_stdout"

job_ids=()
for group in seen_a seen_b doreco other; do
  case "${group}" in
    seen_a) suffix="sa" ;;
    seen_b) suffix="sb" ;;
    doreco) suffix="do" ;;
    other) suffix="ot" ;;
  esac
  job_id="$(
    qsub \
      -N "${JOB_PREFIX}_${suffix}" \
      -v "ZIPA_ROOT=${ZIPA_ROOT},CHECKPOINT=${CHECKPOINT},OUTPUT_ROOT=${OUTPUT_ROOT},MODEL_LABEL=${MODEL_LABEL},EVAL_GROUP=${group}" \
      "${ZIPA_ROOT}/run_scripts/zipa/eval_ipapack_epoch_paper_group.pbs"
  )"
  job_ids+=("${job_id}")
  echo "${group}=${job_id}"
done

dependency="$(IFS=:; echo "${job_ids[*]}")"
summary_job="$(
  qsub \
    -N "${JOB_PREFIX}_sum" \
    -W "depend=afterok:${dependency}" \
    -v "ZIPA_ROOT=${ZIPA_ROOT},OUTPUT_ROOT=${OUTPUT_ROOT},MODEL_LABEL=${MODEL_LABEL}" \
    "${ZIPA_ROOT}/run_scripts/zipa/summarize_ipapack_epoch_paper_eval.pbs"
)"
echo "summary=${summary_job}"
echo "output_root=${OUTPUT_ROOT}"
