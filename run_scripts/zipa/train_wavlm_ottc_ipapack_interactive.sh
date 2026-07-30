#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
CONDA_LIB="${CONDA_LIB:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib}"
DATA_ROOT="${DATA_ROOT:-${ZIPA_ROOT}/data/ipapack_plus_all}"
DATA_SCOPE="${DATA_SCOPE:-smoke}"

discover_dirs() {
  local split_kind="$1"
  find "${DATA_ROOT}" \
    -path '*/.cache' -prune -o \
    -type f -name 'cuts.*.jsonl.gz' -printf '%h\n' \
    | sort -u \
    | awk -v kind="${split_kind}" '
        kind == "train" && $0 !~ /(^|[\/_-])(dev|test)([\/_-]|$)/ {print}
        kind == "dev" && $0 ~ /(^|[\/_-])dev([\/_-]|$)/ {print}
      ' \
    | paste -sd, -
}

if [[ "${DATA_SCOPE}" == "smoke" ]]; then
  TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-${DATA_ROOT}/ipapack_plus_1/mls_french_shar/train}"
  VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${DATA_ROOT}/ipapack_plus_1/mls_french_shar/dev}"
  MAX_SHARDS="${MAX_SHARDS:-1}"
  MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-1}"
  MAX_VALID_BATCHES="${MAX_VALID_BATCHES:-1}"
  NUM_EPOCHS="${NUM_EPOCHS:-1}"
  EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/wavlm_ottc_ipapack_libri_init_smoke}"
elif [[ "${DATA_SCOPE}" == "all" ]]; then
  TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-$(discover_dirs train)}"
  VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-$(discover_dirs dev)}"
  MAX_SHARDS="${MAX_SHARDS:-0}"
  MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
  MAX_VALID_BATCHES="${MAX_VALID_BATCHES:-0}"
  NUM_EPOCHS="${NUM_EPOCHS:-20}"
  EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/wavlm_ottc_ipapack_all_ipa_target_init}"
else
  echo "DATA_SCOPE must be smoke or all; got ${DATA_SCOPE}" >&2
  exit 2
fi

INIT_CHECKPOINT="${INIT_CHECKPOINT:-/work/gm64/m64000/IF-MDD/exp_l2arctic_ipa_fullft_ottc_clean_20260708/monophone/wavlm_large_PhnMonoSSL_l2arctic_ipa_monoottc_fullft_from10ms/save/CKPT+060_content_PER_24.1661_MDDF1_0.9599.ckpt}"

export LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${ZIPA_ROOT}/scripts:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

cd "${ZIPA_ROOT}"
args=(
  scripts/train_wavlm_ottc_ipapack.py
  --train-shar-dir "${TRAIN_SHAR_DIRS}"
  --valid-shar-dir "${VALID_SHAR_DIRS}"
  --bpe-model "${ZIPA_ROOT}/ipa_simplified/unigram_127.model"
  --exp-dir "${EXP_DIR}"
  --init-checkpoint "${INIT_CHECKPOINT}"
  --num-epochs "${NUM_EPOCHS}"
  --max-duration "${MAX_DURATION:-160}"
  --quadratic-duration "${QUADRATIC_DURATION:-25}"
  --num-buckets "${NUM_BUCKETS:-8}"
  --num-workers "${NUM_WORKERS:-2}"
  --valid-num-workers "${VALID_NUM_WORKERS:-1}"
  --max-shards "${MAX_SHARDS}"
  --max-train-batches "${MAX_TRAIN_BATCHES}"
  --max-valid-batches "${MAX_VALID_BATCHES}"
  --head-lr "${HEAD_LR:-0.0001}"
  --wavlm-lr "${WAVLM_LR:-0.00001}"
  --accum-grad "${ACCUM_GRAD:-1}"
  --log-interval "${LOG_INTERVAL:-20}"
  --save-every-batches "${SAVE_EVERY_BATCHES:-5000}"
  --device "${DEVICE:-cuda}"
)
if [[ "${USE_FP16:-1}" == "0" ]]; then
  args+=(--no-use-fp16)
fi
if [[ "${FREEZE_WAVLM:-0}" == "1" ]]; then
  args+=(--freeze-wavlm)
fi
if [[ -n "${RESUME:-}" ]]; then
  args+=(--resume "${RESUME}")
fi

printf 'Running:'
launcher=("${PYTHON_BIN}")
if [[ "${TORCHRUN:-0}" == "1" ]]; then
  launcher+=(
    -m torch.distributed.run
    --nnodes "${NNODES:?NNODES is required with TORCHRUN=1}"
    --nproc-per-node "${NPROC_PER_NODE:-1}"
    --node-rank "${NODE_RANK:?NODE_RANK is required with TORCHRUN=1}"
    --master-addr "${MASTER_ADDR:?MASTER_ADDR is required with TORCHRUN=1}"
    --master-port "${MASTER_PORT:-29500}"
  )
fi
printf ' %q' "${launcher[@]}" "${args[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi
exec "${launcher[@]}" "${args[@]}"
