#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export LOSS_TYPE="${LOSS_TYPE:-ottc}"
export MODEL_SIZE="${MODEL_SIZE:-small}"
export DATA_SCOPE=all
export EPOCHS="${EPOCHS:-5}"
export GPUS="${GPUS:-1}"
export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
export MAX_SHARDS="${MAX_SHARDS:-0}"
export MAX_DURATION="${MAX_DURATION:-120}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export USE_FP16="${USE_FP16:-true}"
export TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/train}"
export VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/dev}"
export RUN_ID="${RUN_ID:-l2arctic_ipa_interactive}"
export EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_interactive_5ep}"

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/train_single_node.sh
