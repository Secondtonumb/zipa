#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
CONDA_LIB="${CONDA_LIB:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib}"
CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_init_zipa500k_5ep/best-valid-ter.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ottc_small_l2arctic_ipa_init_zipa500k_5ep/test_best_valid_ter_greedy_16k}"

export LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${PYTHONPATH:-}"

cd "${ZIPA_ROOT}"
args=(
  scripts/eval_l2arctic_ottc.py
  --checkpoint "${CHECKPOINT}" \
  --test-shar-dir "${ZIPA_ROOT}/data/l2arctic_zipa_ipa_shar_16k/test" \
  --source-manifest "/work/gm64/m64000/IF-MDD/data/l2arctic_zipa_ipa_ctc/test.json" \
  --tokenizer "${ZIPA_ROOT}/ipa_simplified/unigram_127.model" \
  --output-dir "${OUTPUT_DIR}" \
  --device "${DEVICE:-cuda}" \
  --max-duration "${MAX_DURATION:-120}" \
  --num-workers "${NUM_WORKERS:-4}"
)
if [[ -n "${LIMIT:-}" ]]; then
  args+=(--limit "${LIMIT}")
fi
exec "${PYTHON_BIN}" "${args[@]}"
