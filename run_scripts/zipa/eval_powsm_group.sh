#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
MODEL="${MODEL:?Set MODEL to powsm or powsm_ctc}"
EVAL_GROUP="${EVAL_GROUP:?Set EVAL_GROUP to seen_one, seen_a, seen_b, doreco, or other}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ZIPA_ROOT}/zipformer/exp/${MODEL}_paper_eval_full}"
PYTHON_BIN=/work/gm64/m64000/miniforge3/envs/espnet/bin/python
DATA_ROOT="${ZIPA_ROOT}/data/ipapack_plus_all"
ESPNET_SITE="${ESPNET_SITE:-${ZIPA_ROOT}/.deps/espnet_202412_site}"

case "${EVAL_GROUP}" in
  seen_one)
    names=("eng-c")
    langs=("<eng>")
    dirs=(
      "${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-clean"
    )
    ;;
  seen_a)
    names=("eng-c" "eng-o" "ger" "por")
    langs=("<eng>" "<eng>" "<deu>" "<por>")
    dirs=(
      "${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-clean"
      "${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-other"
      "${DATA_ROOT}/ipapack_plus_1/mls_german_shar/test"
      "${DATA_ROOT}/ipapack_plus_3/mls_portuguese_shar/test"
    )
    ;;
  seen_b)
    names=("fre" "spa" "dut" "ita" "cmn")
    langs=("<fra>" "<spa>" "<nld>" "<ita>" "<cmn>")
    dirs=(
      "${DATA_ROOT}/ipapack_plus_1/mls_french_shar/test"
      "${DATA_ROOT}/ipapack_plus_3/mls_spanish_shar/test"
      "${DATA_ROOT}/ipapack_plus_3/mls_dutch_shar/test"
      "${DATA_ROOT}/ipapack_plus_3/mls_italian_shar/test"
      "${DATA_ROOT}/ipapack_plus_2/aishell_shar/test"
    )
    ;;
  doreco)
    names=("Doreco")
    langs=("<unk>")
    dirs=("$(
      find "${DATA_ROOT}/ipapack_plus_2/doreco_shar" \
        -mindepth 1 -maxdepth 1 -type d -print | sort | paste -sd, -
    )")
    ;;
  other)
    names=("VoxAngeles" "L2-Perceived")
    langs=("<unk>" "<eng>")
    dirs=(
      "${ZIPA_ROOT}/data/evaluation/shar/voxangeles"
      "${ZIPA_ROOT}/data/evaluation/shar/l2arctic_perceived"
    )
    ;;
  *)
    echo "Unknown EVAL_GROUP=${EVAL_GROUP}" >&2
    exit 2
    ;;
esac

export PYTHONPATH="${ESPNET_SITE}:${ZIPA_ROOT}/.deps/espnet_runtime_site:${ZIPA_ROOT}/.deps/espnet_model_zoo_site:${ZIPA_ROOT}/.deps/panphon_site"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/powsm_numba_cache"
export HF_HOME="${ZIPA_ROOT}/.cache/huggingface"
export XDG_CACHE_HOME="${ZIPA_ROOT}/.cache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${CPU_THREADS:-1}"
export MKL_NUM_THREADS="${CPU_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${CPU_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${CPU_THREADS:-1}"
mkdir -p "${NUMBA_CACHE_DIR}" "${HF_HOME}" "${OUTPUT_ROOT}"

for index in "${!names[@]}"; do
  output_dir="${OUTPUT_ROOT}/${names[$index]}"
  args=(
    "${ZIPA_ROOT}/scripts/decode_powsm_shar.py"
    --model "${MODEL}"
    --shar-dir "${dirs[$index]}"
    --output-dir "${output_dir}"
    --lang-sym "${langs[$index]}"
    --batch-size "${BATCH_SIZE:-8}"
    --device "${DEVICE:-cuda}"
  )
  if [[ "${MAX_CUTS:-0}" -gt 0 ]]; then
    args+=(--max-cuts "${MAX_CUTS}")
  fi
  if [[ "${OVERWRITE:-0}" == "1" ]]; then
    args+=(--overwrite)
  fi
  if [[ "${NO_PROGRESS:-1}" == "1" ]]; then
    args+=(--no-progress)
  fi
  "${PYTHON_BIN}" "${args[@]}"
done

"${PYTHON_BIN}" "${ZIPA_ROOT}/scripts/summarize_zipa_paper_eval.py" \
  "${OUTPUT_ROOT}" \
  --model-label "${MODEL}" \
  --allow-partial
