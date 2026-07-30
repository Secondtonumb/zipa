#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
EXP_DIR="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000}"
EVAL_GROUP="${EVAL_GROUP:?Set EVAL_GROUP to seen_a, seen_b, doreco, or other}"
EPOCH="${EPOCH:-}"
if [[ -z "${CHECKPOINT:-}" ]]; then
  EPOCH="${EPOCH:?Set EPOCH when CHECKPOINT is not supplied}"
  CHECKPOINT="${EXP_DIR}/epoch-${EPOCH}.pt"
fi
if [[ -z "${OUTPUT_ROOT:-}" ]]; then
  EPOCH="${EPOCH:?Set EPOCH when OUTPUT_ROOT is not supplied}"
  OUTPUT_ROOT="${EXP_DIR}/paper-eval-epoch-${EPOCH}"
fi
MODEL_LABEL="${MODEL_LABEL:-OTTC-large-epoch-${EPOCH:-custom}}"
PUBLIC_MODEL_SIZE="${PUBLIC_MODEL_SIZE:-auto}"
DATA_ROOT="${ZIPA_ROOT}/data/ipapack_plus_all"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Missing checkpoint: ${CHECKPOINT}" >&2
  exit 1
fi

cd "${ZIPA_ROOT}"
export LD_LIBRARY_PATH="/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

case "${EVAL_GROUP}" in
  seen_a)
    names=("eng-c" "eng-o" "ger" "por")
    dirs=(
      "${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-clean"
      "${DATA_ROOT}/ipapack_plus_2/librispeech_shar/test-other"
      "${DATA_ROOT}/ipapack_plus_1/mls_german_shar/test"
      "${DATA_ROOT}/ipapack_plus_3/mls_portuguese_shar/test"
    )
    ;;
  seen_b)
    names=("fre" "spa" "dut" "ita" "cmn")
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
    doreco_dirs="$(
      find "${DATA_ROOT}/ipapack_plus_2/doreco_shar" \
        -mindepth 1 -maxdepth 1 -type d -print | sort | paste -sd, -
    )"
    dirs=("${doreco_dirs}")
    ;;
  other)
    names=("VoxAngeles" "L2-Perceived")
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

for index in "${!names[@]}"; do
  name="${names[$index]}"
  output_dir="${OUTPUT_ROOT}/${name}"
  if [[ -f "${output_dir}/summary.json" && "${OVERWRITE:-0}" != "1" ]]; then
    echo "Skipping completed set ${name}"
    continue
  fi
  echo "model=${MODEL_LABEL} group=${EVAL_GROUP} set=${name}"
  args=(
    scripts/decode_ipapack_shar_checkpoint.py
    --checkpoint "${CHECKPOINT}"
    --public-model-size "${PUBLIC_MODEL_SIZE}"
    --shar-dir "${dirs[$index]}"
    --output-dir "${output_dir}"
    --bpe-model "${ZIPA_ROOT}/ipa_simplified/unigram_127.model"
    --max-duration "${MAX_DURATION:-180}"
    --num-workers "${NUM_WORKERS:-4}"
    --device cuda
    --use-fp16
    --panphon-site-packages "${ZIPA_ROOT}/.deps/panphon_site"
    --no-progress
  )
  if [[ "${OVERWRITE:-0}" == "1" ]]; then
    args+=(--overwrite)
  fi
  if [[ "${MAX_CUTS:-0}" -gt 0 ]]; then
    args+=(--max-cuts "${MAX_CUTS}")
  fi
  "${PYTHON_BIN}" "${args[@]}"
done

"${PYTHON_BIN}" scripts/summarize_zipa_paper_eval.py \
  "${OUTPUT_ROOT}" \
  --model-label "${MODEL_LABEL}" \
  --allow-partial
