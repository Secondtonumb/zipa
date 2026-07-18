#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOSSES="${LOSSES:-ctc ctc_label_prior ottc crctc crottc}"

for loss_type in ${LOSSES}; do
  echo "==== ${loss_type} ===="
  LOSS_TYPE="${loss_type}" \
  JOB_NAME="${JOB_PREFIX:-zipa}_${loss_type}_${NNODES:-2}n" \
  bash "${SCRIPT_DIR}/submit_multinode.sh"
done
