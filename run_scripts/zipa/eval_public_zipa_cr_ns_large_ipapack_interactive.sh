#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
CHECKPOINT="${CHECKPOINT:-/work/gm64/m64000/IF-MDD/zipa_try/zipa-large-crctc-ns-800k/zipa_large_crctc_0.5_scale_800000_avg10.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/public_zipa_large_crctc_ns_800k_ipapack_test}"
DATA_ROOT="${ZIPA_ROOT}/data/ipapack_plus_all"

cd "${ZIPA_ROOT}"
export LD_LIBRARY_PATH="/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

languages=(eng deu nld fra ita spa por pol tam kaz cmn)
shar_dirs=(
  "${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-clean,${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-other"
  "${DATA_ROOT}/ipapack_plus_1/mls_german_shar/test"
  "${DATA_ROOT}/ipapack_plus_3/mls_dutch_shar/test"
  "${DATA_ROOT}/ipapack_plus_1/mls_french_shar/test"
  "${DATA_ROOT}/ipapack_plus_3/mls_italian_shar/test"
  "${DATA_ROOT}/ipapack_plus_3/mls_spanish_shar/test"
  "${DATA_ROOT}/ipapack_plus_3/mls_portuguese_shar/test"
  "${DATA_ROOT}/ipapack_plus_3/mls_polish_shar/test"
  "${DATA_ROOT}/ipapack_plus_4/tamil_shar/test"
  "${DATA_ROOT}/ipapack_plus_4/kazakh_shar/test"
  "${DATA_ROOT}/ipapack_plus_2/aishell_shar/test"
)

for index in "${!languages[@]}"; do
  language="${languages[$index]}"
  language_output="${OUTPUT_DIR}/${language}"
  if [[ -f "${language_output}/summary.json" && "${OVERWRITE:-0}" != "1" ]]; then
    echo "Skipping completed language=${language}: ${language_output}/summary.json"
    continue
  fi
  echo "Decoding language=${language} shar=${shar_dirs[$index]}"
  args=(
    scripts/decode_ipapack_shar_checkpoint.py
    --checkpoint "${CHECKPOINT}"
    --public-model-size large
    --shar-dir "${shar_dirs[$index]}"
    --output-dir "${language_output}"
    --bpe-model "${ZIPA_ROOT}/ipa_simplified/unigram_127.model"
    --max-duration "${MAX_DURATION:-120}"
    --num-workers "${NUM_WORKERS:-1}"
    --device cuda
    --use-fp16
    --panphon-site-packages "${ZIPA_ROOT}/.deps/panphon_site"
  )
  if [[ "${MAX_CUTS:-0}" -gt 0 ]]; then
    args+=(--max-cuts "${MAX_CUTS}")
  fi
  if [[ "${OVERWRITE:-0}" == "1" ]]; then
    args+=(--overwrite)
  fi
  "${PYTHON_BIN}" "${args[@]}"
  "${PYTHON_BIN}" scripts/summarize_public_zipa_ipapack_pfer.py \
    "${OUTPUT_DIR}" --allow-partial
done

"${PYTHON_BIN}" scripts/summarize_public_zipa_ipapack_pfer.py "${OUTPUT_DIR}"
