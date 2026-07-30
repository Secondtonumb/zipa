#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
 #CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/checkpoint-19000.pt}"
# CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/epoch-2.pt}"
# CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/checkpoint-71000.pt}"
CHECKPOINT="${CHECKPOINT:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/checkpoint-149000.pt}"
# OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/decode-english-dev-test-checkpoint-19000}"
# OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/decode-english-dev-test-epoch-2}"
# OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/decode-english-dev-test-checkpoint-71000}"
OUTPUT_DIR="${OUTPUT_DIR:-${ZIPA_ROOT}/zipformer/exp/ipapackpp_all_large_final_ottc_d1600_nb128_resume12000/decode-english-dev-test-checkpoint-149000}"
MAX_DURATION="${MAX_DURATION:-320}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MAX_CUTS="${MAX_CUTS:-0}"
OVERWRITE="${OVERWRITE:-1}"
RUN_DEV=1
RUN_TEST=1

usage() {
  cat <<'EOF'
Usage:
  bash run_scripts/zipa/decode_english_dev_test_ckpt19000_interactive.sh [options]

Options:
  --checkpoint PATH     Override checkpoint-19000.pt.
  --output-dir PATH     Override the output root.
  --max-duration N      Decode batch duration (default: 120).
  --num-workers N       DataLoader workers (default: 1).
  --max-cuts N          Decode only N examples per split; 0 means all.
  --dev-only            Decode only English dev.
  --test-only           Decode only English test.
  --overwrite           Replace existing result files.
  -h, --help            Show this message.

Outputs under <output-dir>/{dev,test}/:
  per.txt               MPD_eval/SpeechBrain-style aggregate phone PER
  per_summary.txt       Compact aggregate summary
  per_example.tsv       One row per example with S/D/I/PER and ref/hyp
  per_example.jsonl     Same per-example results as structured JSONL
  hypotheses.jsonl      Full decode metadata and token/phone details
  ref.txt, hyp.txt      Kaldi-like keyed reference and hypothesis
  by_dataset/*/per.txt  Separate LibriSpeech and FLEURS aggregate PER
  decode.log            Timestamped progress log
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --max-duration)
      MAX_DURATION="$2"
      shift 2
      ;;
    --num-workers)
      NUM_WORKERS="$2"
      shift 2
      ;;
    --max-cuts)
      MAX_CUTS="$2"
      shift 2
      ;;
    --dev-only)
      RUN_DEV=1
      RUN_TEST=0
      shift
      ;;
    --test-only)
      RUN_DEV=0
      RUN_TEST=1
      shift
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "ERROR: checkpoint does not exist: ${CHECKPOINT}" >&2
  exit 2
fi
if [[ "${MAX_CUTS}" -gt 0 && "${OUTPUT_DIR}" == *"decode-english-dev-test-checkpoint-19000" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR}-smoke${MAX_CUTS}"
fi

DATA_ROOT="${ZIPA_ROOT}/data/ipapack_plus_all/ipapack_plus_2"
DEV_SHAR_DIRS="${DATA_ROOT}/librispeech_shar/dev-clean,${DATA_ROOT}/librispeech_shar/dev-other"
TEST_SHAR_DIRS="${DATA_ROOT}/librispeech_shar/test-clean,${DATA_ROOT}/librispeech_shar/test-other,${DATA_ROOT}/fleurs_shar/en_us-test"

cd "${ZIPA_ROOT}"
export LD_LIBRARY_PATH="/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

decode_split() {
  local split="$1"
  local shar_dirs="$2"
  local split_output="${OUTPUT_DIR}/${split}"
  local args=(
    scripts/decode_ipapack_shar_checkpoint.py
    --checkpoint "${CHECKPOINT}"
    --shar-dir "${shar_dirs}"
    --output-dir "${split_output}"
    --bpe-model "${ZIPA_ROOT}/ipa_simplified/unigram_127.model"
    --max-duration "${MAX_DURATION}"
    --num-workers "${NUM_WORKERS}"
    --device cuda
    --use-fp16
    --panphon-site-packages "${ZIPA_ROOT}/.deps/panphon_site"
  )
  if [[ "${MAX_CUTS}" -gt 0 ]]; then
    args+=(--max-cuts "${MAX_CUTS}")
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    args+=(--overwrite)
  fi

  echo "============================================================"
  echo "Decoding English ${split}"
  echo "checkpoint=${CHECKPOINT}"
  echo "shar_dirs=${shar_dirs}"
  echo "output=${split_output}"
  echo "============================================================"
  "${PYTHON_BIN}" "${args[@]}"
  echo "English ${split} complete:"
  cat "${split_output}/per_summary.txt"
}

if [[ "${RUN_DEV}" == "1" ]]; then
  decode_split dev "${DEV_SHAR_DIRS}"
fi
if [[ "${RUN_TEST}" == "1" ]]; then
  decode_split test "${TEST_SHAR_DIRS}"
fi

echo "All requested splits completed: ${OUTPUT_DIR}"
