#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
# The local Zipformer/k2 CUDA stack can report an illegal access on the next
# batch unless kernels are synchronized. This also makes failures point to the
# actual operation instead of a later lengths.max() call.
export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"

# Fine-tune the released ZipA-small CRCTC model with the native ZipA recipe.
export LOSS_TYPE=crctc
export MODEL_SIZE=small
export DATA_SCOPE=all
export EPOCHS="${EPOCHS:-200}"
export START_EPOCH="${START_EPOCH:-1}"
export GPUS="${GPUS:-1}"

export TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/train}"
export VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/dev}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-${ZIPA_ROOT}/checkpoints/zipa-small-crctc-500k/zipa_small_crctc_500000_avg10.pth}"
export INIT_STRICT="${INIT_STRICT:-false}"

export EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/crctc_small_l2arctic_ipa_public500k_finetune_200ep_lr1e4_stable}"
export RUN_ID="${RUN_ID:-l2arctic_crctc_public500k_ft200_lr1e4_stable}"

export MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
export MAX_SHARDS="${MAX_SHARDS:-0}"
# CRCTC forms two augmented views per batch. Keep the native 120-second
# duration budget and use FP32 because this environment's BF16 autocast path
# can trigger an illegal CUDA memory access in the first CRCTC forward.
export MAX_DURATION="${MAX_DURATION:-120}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export NUM_BUCKETS="${NUM_BUCKETS:-8}"
export USE_FP16="${USE_FP16:-false}"
export BASE_LR="${BASE_LR:-0.0001}"
export CR_LOSS_SCALE="${CR_LOSS_SCALE:-0.15}"
export VALID_INTERVAL="${VALID_INTERVAL:-3000}"
export VALID_EVERY_EPOCHS="${VALID_EVERY_EPOCHS:-5}"
export VALID_DECODE="${VALID_DECODE:-true}"
export SHOW_PROGRESS="${SHOW_PROGRESS:-true}"
export EPOCH_BATCHES_HINT="${EPOCH_BATCHES_HINT:-15}"
export SAVE_EVERY_N="${SAVE_EVERY_N:-4000}"
export VERBOSE="${VERBOSE:-false}"
export LOG_ZIPFORMER_INTERNALS="${LOG_ZIPFORMER_INTERNALS:-false}"

for path in "${TRAIN_SHAR_DIRS}" "${VALID_SHAR_DIRS}" "${INIT_CHECKPOINT}"; do
  if [[ ! -e "${path}" ]]; then
    echo "ERROR: required input does not exist: ${path}" >&2
    exit 2
  fi
done

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/train_single_node.sh
