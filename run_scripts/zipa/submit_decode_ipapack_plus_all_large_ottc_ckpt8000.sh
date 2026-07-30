#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
LOG_DIR="${ZIPA_ROOT}/run_logs/pbs_stdout"
mkdir -p "${LOG_DIR}"

qsub \
  -o "${LOG_DIR}/zipa_all_dec8k.out" \
  -v "ZIPA_ROOT=${ZIPA_ROOT}" \
  "${ZIPA_ROOT}/run_scripts/zipa/decode_ipapack_plus_all_large_ottc_ckpt8000.pbs"
