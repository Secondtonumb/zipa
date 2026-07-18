#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
build_zipa_train_args

GPUS="${GPUS:-1}"
cd "${ZIPA_ROOT}"

printf 'Running:'
printf ' %q' "${PYTHON_BIN}" zipformer_crctc/train.py --world-size "${GPUS}" "${ZIPA_TRAIN_ARGS[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

exec "${PYTHON_BIN}" zipformer_crctc/train.py \
  --world-size "${GPUS}" \
  "${ZIPA_TRAIN_ARGS[@]}"
