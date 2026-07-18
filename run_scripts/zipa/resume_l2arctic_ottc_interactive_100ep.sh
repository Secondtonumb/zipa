#!/usr/bin/env bash

set -euo pipefail

if [[ "${ALLOW_LEGACY_44K_RESUME:-false}" != "true" ]]; then
  cat >&2 <<'EOF'
ERROR: This experiment was trained with the legacy 44.1 kHz SHAR passed to a
16 kHz Fbank and must not be resumed on corrected data. Start the initialized
OTTC experiment with:
  bash run_scripts/zipa/train_l2arctic_ottc_initialized_interactive.sh
Set ALLOW_LEGACY_44K_RESUME=true only to inspect the legacy run.
EOF
  exit 2
fi

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_interactive_5ep}"

latest_checkpoint="$(find "${EXP_DIR}" -maxdepth 1 -type f -name 'epoch-*.pt' -print | sort -V | tail -1)"
if [[ -z "${latest_checkpoint}" ]]; then
  echo "ERROR: no epoch checkpoint found in ${EXP_DIR}" >&2
  exit 2
fi
latest_epoch="$(basename "${latest_checkpoint}" .pt | sed 's/^epoch-//')"

export ZIPA_ROOT EXP_DIR
export EPOCHS="${EPOCHS:-100}"
export START_EPOCH="${START_EPOCH:-$((latest_epoch + 1))}"
export VALID_INTERVAL="${VALID_INTERVAL:-60}"
export SHOW_PROGRESS="${SHOW_PROGRESS:-true}"
export VERBOSE="${VERBOSE:-true}"
export EPOCH_BATCHES_HINT="${EPOCH_BATCHES_HINT:-60}"
export VALID_DECODE="${VALID_DECODE:-true}"
export LOG_ZIPFORMER_INTERNALS="${LOG_ZIPFORMER_INTERNALS:-false}"
export RUN_ID="${RUN_ID:-l2arctic_ipa_interactive_100ep}"

echo "Resuming from ${latest_checkpoint}; next epoch is ${START_EPOCH}/${EPOCHS}"

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/train_l2arctic_ottc_interactive.sh
