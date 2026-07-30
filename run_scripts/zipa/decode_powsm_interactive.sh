#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/espnet/bin/python}"
ESPNET_SITE="${ESPNET_SITE:-${ZIPA_ROOT}/.deps/espnet_202412_site}"

MODEL="powsm"
SHAR_DIR=""
OUTPUT_DIR=""
LANG_SYM="<unk>"
MAX_CUTS=0
BATCH_SIZE=8
DEVICE="cuda"
OVERWRITE=0

usage() {
  cat <<'EOF'
Run POWSM decoding directly on an allocated interactive GPU node.

Usage:
  bash run_scripts/zipa/decode_powsm_interactive.sh \
    --shar-dir /path/to/lhotse_shar \
    --output-dir /path/to/output \
    [--lang-sym '<eng>'] \
    [--max-cuts 3] \
    [--model powsm|powsm_ctc] \
    [--batch-size 8] \
    [--device cuda] \
    [--overwrite]

The official POWSM attention decoder requires --batch-size 1. POWSM-CTC
supports true end-to-end batching.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --shar-dir) SHAR_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --lang-sym) LANG_SYM="$2"; shift 2 ;;
    --max-cuts) MAX_CUTS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "${SHAR_DIR}" || -z "${OUTPUT_DIR}" ]]; then
  echo "--shar-dir and --output-dir are required" >&2
  usage >&2
  exit 2
fi

export PYTHONPATH="${ESPNET_SITE}:${ZIPA_ROOT}/.deps/espnet_runtime_site:${ZIPA_ROOT}/.deps/espnet_model_zoo_site:${ZIPA_ROOT}/.deps/panphon_site"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/powsm_numba_cache"
export HF_HOME="${ZIPA_ROOT}/.cache/huggingface"
export XDG_CACHE_HOME="${ZIPA_ROOT}/.cache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
mkdir -p "${NUMBA_CACHE_DIR}" "${HF_HOME}" "${OUTPUT_DIR}"

args=(
  "${ZIPA_ROOT}/scripts/decode_powsm_shar.py"
  --model "${MODEL}"
  --shar-dir "${SHAR_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --lang-sym "${LANG_SYM}"
  --max-cuts "${MAX_CUTS}"
  --batch-size "${BATCH_SIZE}"
  --device "${DEVICE}"
)
if [[ "${OVERWRITE}" == "1" ]]; then
  args+=(--overwrite)
fi

"${PYTHON_BIN}" -c \
  'import espnet, torch; print(f"ESPnet={espnet.__version__} torch={torch.__version__} CUDA={torch.cuda.is_available()}")'
exec "${PYTHON_BIN}" "${args[@]}"
