#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_init_zipa500k_5ep}"

latest_checkpoint="$(find "${EXP_DIR}" -maxdepth 1 -type f -name 'epoch-*.pt' -print | sort -V | tail -1)"
if [[ -z "${latest_checkpoint}" ]]; then
  echo "ERROR: no epoch checkpoint found in ${EXP_DIR}" >&2
  exit 2
fi
latest_epoch="$(basename "${latest_checkpoint}" .pt | sed 's/^epoch-//')"

export ZIPA_ROOT EXP_DIR
export LOSS_TYPE=ottc
export MODEL_SIZE=small
export DATA_SCOPE=all
export EPOCHS="${EPOCHS:-600}"
export START_EPOCH="${START_EPOCH:-$((latest_epoch + 1))}"
export GPUS="${GPUS:-1}"
export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
export MAX_SHARDS="${MAX_SHARDS:-0}"
export MAX_DURATION="${MAX_DURATION:-360}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export USE_FP16="${USE_FP16:-true}"
export BASE_LR="${BASE_LR:-0.003}"
export TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/train}"
export VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/dev}"
export VALID_INTERVAL="${VALID_INTERVAL:-3000}"
export VALID_EVERY_EPOCHS="${VALID_EVERY_EPOCHS:-5}"
export VALID_DECODE="${VALID_DECODE:-true}"
export SHOW_PROGRESS="${SHOW_PROGRESS:-true}"
export EPOCH_BATCHES_HINT="${EPOCH_BATCHES_HINT:-15}"
export VERBOSE="${VERBOSE:-false}"
export LOG_ZIPFORMER_INTERNALS="${LOG_ZIPFORMER_INTERNALS:-false}"
export RUN_ID="${RUN_ID:-l2arctic_ottc_init_zipa500k_100ep}"
unset INIT_CHECKPOINT INIT_MODULES INIT_STRICT

if (( START_EPOCH > EPOCHS )); then
  echo "Nothing to do: latest epoch is ${latest_epoch}, target is ${EPOCHS}."
  exit 0
fi

echo "Resuming ${latest_checkpoint}; epochs ${START_EPOCH}-${EPOCHS}, validation every ${VALID_EVERY_EPOCHS} epochs"

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/train_single_node.sh
