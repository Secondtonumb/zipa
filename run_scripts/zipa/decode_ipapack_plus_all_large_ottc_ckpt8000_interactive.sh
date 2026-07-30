#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
CONDA_LIB="${CONDA_LIB:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib}"
CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_ottc_init_crctc500k_4gpu_20ep/checkpoint-8000.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_ottc_init_crctc500k_4gpu_20ep/decode-dev-checkpoint-8000}"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "ERROR: checkpoint does not exist: ${CHECKPOINT}" >&2
  exit 2
fi

export LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

cd "${ZIPA_ROOT}"
args=(
  scripts/decode_ipapack_shar_checkpoint.py
  --checkpoint "${CHECKPOINT}"
  --output-dir "${OUTPUT_DIR}"
  --bpe-model "${ZIPA_ROOT}/ipa_simplified/unigram_127.model"
  --max-duration "${MAX_DURATION:-120}"
  --max-shards "${MAX_SHARDS:-0}"
  --num-workers "${NUM_WORKERS:-1}"
  --device "${DEVICE:-cuda}"
  --panphon-site-packages "${ZIPA_ROOT}/.deps/panphon_site"
)
if [[ -n "${SHAR_DIRS:-}" ]]; then
  args+=(--shar-dir "${SHAR_DIRS}")
fi
if [[ "${MAX_CUTS:-0}" -gt 0 ]]; then
  args+=(--max-cuts "${MAX_CUTS}")
fi
if [[ "${USE_FP16:-1}" == "1" ]]; then
  args+=(--use-fp16)
fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  args+=(--overwrite)
fi
if [[ "${SHOW_PROGRESS:-1}" == "0" ]]; then
  args+=(--no-progress)
fi
# Forward normal CLI options such as --overwrite, --max-cuts, or --output-dir.
args+=("$@")

printf 'Running:'
printf ' %q' "${PYTHON_BIN}" "${args[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi
exec "${PYTHON_BIN}" "${args[@]}"
