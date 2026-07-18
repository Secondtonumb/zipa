#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export LOSS_TYPE=ottc
export MODEL_SIZE=small
export DATA_SCOPE=all
export EPOCHS="${EPOCHS:-20}"
export GPUS="${GPUS:-1}"
export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
export MAX_SHARDS="${MAX_SHARDS:-0}"
export MAX_DURATION="${MAX_DURATION:-360}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export USE_FP16="${USE_FP16:-true}"
export BASE_LR="${BASE_LR:-0.003}"
export TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/train}"
export VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/dev}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-${ZIPA_ROOT}/checkpoints/zipa-small-crctc-500k/zipa_small_crctc_500000_avg10.pth}"
export INIT_STRICT="${INIT_STRICT:-false}"
export VALID_INTERVAL="${VALID_INTERVAL:-60}"
export VALID_DECODE="${VALID_DECODE:-true}"
export SHOW_PROGRESS="${SHOW_PROGRESS:-true}"
export EPOCH_BATCHES_HINT="${EPOCH_BATCHES_HINT:-60}"
export VERBOSE="${VERBOSE:-false}"
export LOG_ZIPFORMER_INTERNALS="${LOG_ZIPFORMER_INTERNALS:-false}"
export RUN_ID="${RUN_ID:-l2arctic_ottc_init_zipa500k}"
export EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_init_zipa500k_5ep}"

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/train_single_node.sh
