#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
OLD_JOB_IDS=(2453179.opbs 2453180.opbs)
RUN_TAG="crsync720_lrfix"
MAX_DURATION=720
RETRY_SECONDS=30
SMOKE_TIMEOUT_SECONDS=10800

log() {
  printf '%s %s\n' "$(date -Is)" "$*"
}

delete_old_job() {
  local job_id="$1"
  local output
  local status

  while true; do
    set +e
    output="$(qdel "${job_id}" 2>&1)"
    status=$?
    set -e
    if [[ "${status}" -eq 0 ]]; then
      log "deleted old job ${job_id}"
      return 0
    fi
    if grep -Eq 'Unknown Job|not found|does not exist|No matching job' <<<"${output}"; then
      log "old job ${job_id} is already absent: ${output}"
      return 0
    fi
    if grep -q 'SIM0801: Cannot connect to database' <<<"${output}"; then
      log "PBS database unavailable while deleting ${job_id}; retrying"
      sleep "${RETRY_SECONDS}"
      continue
    fi
    if grep -q 'SIM4559: Failed qdel' <<<"${output}"; then
      log "old job ${job_id} is no longer resolvable by PBS: ${output}"
      return 0
    fi
    log "unexpected qdel failure for ${job_id}: ${output}"
    return 1
  done
}

submit_run() {
  local mode="$1"
  local label="$2"
  local output

  output="$(
    MODE="${mode}" \
    PROBE_LABEL="${label}" \
    HYBRID_MAX_DURATION="${MAX_DURATION}" \
    RUN_TAG="${RUN_TAG}" \
    BASE_LR=0.0015 \
    LR_TAG=lr1p5e3 \
    bash "${ZIPA_ROOT}/run_scripts/zipa/submit_ipapack_all_large_ctc_q25_ottc_d1600_nb128.sh"
  )"
  printf '%s\n' "${output}" >&2
  printf '%s\n' "${output}" | tail -n 1
}

stop_smokes() {
  local job_id
  for job_id in "$@"; do
    [[ -n "${job_id}" ]] || continue
    qdel "${job_id}" >/dev/null 2>&1 || true
  done
}

wait_for_smoke() {
  local label="$1"
  local job_id="$2"
  local exp_dir="${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_crctc05_cr015_${label}ottc05_d720_nb128_fp32_public800k_lr1p5e3_smoke_${RUN_TAG}"
  local output_log="${ZIPA_ROOT}/run_logs/pbs_stdout/zc${label}_720_sm_${RUN_TAG}.out"
  local deadline=$(( $(date +%s) + SMOKE_TIMEOUT_SECONDS ))

  while (( $(date +%s) < deadline )); do
    if [[ -f "${output_log}" ]] &&
       grep -Eq 'Traceback|Caught exception while training|CUDA error|NCCL.*(error|Error)' "${output_log}"; then
      log "${label} smoke ${job_id} failed; inspect ${output_log}"
      return 1
    fi
    if [[ -f "${output_log}" ]] &&
       grep -q 'Skipping non-finite' "${output_log}"; then
      log "${label} smoke ${job_id} encountered a non-finite value; refusing full submission"
      return 1
    fi
    if [[ -f "${exp_dir}/checkpoint-420.pt" &&
          -f "${exp_dir}/epoch-1.pt" &&
          -f "${output_log}" ]] &&
       grep -q '^done=' "${output_log}"; then
      log "${label} smoke ${job_id} passed 420 steps: ${exp_dir}/checkpoint-420.pt"
      return 0
    fi
    sleep "${RETRY_SECONDS}"
  done

  log "${label} smoke ${job_id} timed out after ${SMOKE_TIMEOUT_SECONDS}s"
  return 1
}

cd "${ZIPA_ROOT}"

for job_id in "${OLD_JOB_IDS[@]}"; do
  delete_old_job "${job_id}"
done

log "old jobs are gone; submitting 420-step smokes"
q25_smoke_job="$(submit_run smoke q25)"
q75_smoke_job="$(submit_run smoke q75)"
log "submitted smoke jobs q25=${q25_smoke_job} q75=${q75_smoke_job}"

if ! wait_for_smoke q25 "${q25_smoke_job}"; then
  stop_smokes "${q25_smoke_job}" "${q75_smoke_job}"
  exit 1
fi
if ! wait_for_smoke q75 "${q75_smoke_job}"; then
  stop_smokes "${q25_smoke_job}" "${q75_smoke_job}"
  exit 1
fi

log "both smokes passed; submitting full jobs"
q25_full_job="$(submit_run full q25)"
q75_full_job="$(submit_run full q75)"
log "submitted full jobs q25=${q25_full_job} q75=${q75_full_job}"
