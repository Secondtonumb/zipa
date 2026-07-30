#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
PYTHON_BIN="${PYTHON_BIN:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python}"
CONDA_LIB="${CONDA_LIB:-/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib}"

export LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

discover_shar_dirs() {
  local split="$1"
  find "${ZIPA_ROOT}/data/ipapack_plus_all" \
    -path '*/.cache' -prune -o \
    -type f -name 'cuts.*.jsonl.gz' -printf '%h\n' \
    | sort -u \
    | awk -v split_kind="${split}" '
        split_kind == "train" &&
          $0 !~ /(^|[\/_-])(dev|test)([\/_-]|$)/ &&
          $0 !~ /\/doreco_shar\// &&
          $0 !~ /\/doreco_shar_no_diacritics(_strict)?\// {
          print
        }
        split_kind == "dev" && $0 ~ /(^|[\/_-])dev([\/_-]|$)/ {
          print
        }
      ' \
    | paste -sd, -
}

discover_english_train_shar_dirs() {
  {
    find "${ZIPA_ROOT}/data/ipapack_plus_all" \
      -type f -name 'cuts.*.jsonl.gz' -printf '%h\n' \
      | sort -u \
      | awk '
          /\/librispeech_shar\/train-(clean-(100|360)|other-500)$/ ||
          /\/cv_shar\/en_train_[0-9]+$/ {
            print
          }
        '
  } | paste -sd, -
}

build_zipa_train_args() {
  local data_scope="${DATA_SCOPE:-smoke}"
  local default_train="${ZIPA_ROOT}/data/ipapack_plus_all/ipapack_plus_1/mls_french_shar/train"
  local default_valid="${ZIPA_ROOT}/data/ipapack_plus_all/ipapack_plus_1/mls_french_shar/dev"

  if [[ "${data_scope}" == "all" ]]; then
    TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-$(discover_shar_dirs train)}"
    VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-$(discover_shar_dirs dev)}"
    MAX_SHARDS="${MAX_SHARDS:-0}"
    MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
    EPOCHS="${EPOCHS:-30}"
  elif [[ "${data_scope}" == "english" ]]; then
    TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-$(discover_english_train_shar_dirs)}"
    VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${ZIPA_ROOT}/data/ipapack_plus_all/ipapack_plus_2/librispeech_shar/dev-clean}"
    MAX_SHARDS="${MAX_SHARDS:-0}"
    MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
    EPOCHS="${EPOCHS:-30}"
  elif [[ "${data_scope}" == "smoke" ]]; then
    TRAIN_SHAR_DIRS="${TRAIN_SHAR_DIRS:-${default_train}}"
    VALID_SHAR_DIRS="${VALID_SHAR_DIRS:-${default_valid}}"
    MAX_SHARDS="${MAX_SHARDS:-1}"
    MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-1}"
    EPOCHS="${EPOCHS:-1}"
  else
    echo "ERROR: DATA_SCOPE must be smoke, english, or all; got ${data_scope}" >&2
    return 2
  fi

  local loss_type="${LOSS_TYPE:-ctc}"
  case "${loss_type}" in
    ctc|ctc_label_prior|ottc|crctc|crottc|subphonetic_ottc) ;;
    *) echo "ERROR: unsupported LOSS_TYPE=${loss_type}" >&2; return 2 ;;
  esac

  local model_size="${MODEL_SIZE:-small}"
  local -a model_args
  if [[ "${model_size}" == "small" ]]; then
    model_args=(
      --num-encoder-layers 2,2,3,4,3,2
      --feedforward-dim 512,768,1024,1536,1024,768
      --encoder-dim 192,256,384,512,384,256
      --encoder-unmasked-dim 192,192,256,256,256,192
      --query-head-dim 32 --value-head-dim 12
      --num-heads 4,4,4,8,4,4
    )
  elif [[ "${model_size}" == "large" ]]; then
    model_args=(
      --num-encoder-layers 4,3,4,5,4,4
      --feedforward-dim 768,768,1536,2048,1536,768
      --encoder-dim 512,512,768,1024,768,512
      --encoder-unmasked-dim 192,192,256,320,256,192
      --query-head-dim 64 --value-head-dim 48
      --num-heads 6,6,6,8,6,6
      --decoder-dim 1024 --joiner-dim 1024
    )
  else
    echo "ERROR: MODEL_SIZE must be small or large; got ${model_size}" >&2
    return 2
  fi

  local run_id="${RUN_ID:-${PBS_JOBID:-manual}}"
  local exp_dir="${EXP_DIR:-${ZIPA_ROOT}/zipformer/exp/${loss_type}_${model_size}_${run_id}}"
  ZIPA_TRAIN_ARGS=(
    --num-epochs "${EPOCHS}"
    --start-epoch "${START_EPOCH:-1}"
    --start-batch "${START_BATCH:-0}"
    --resume-sampler "${RESUME_SAMPLER:-true}"
    --resume-epoch-batches "${RESUME_EPOCH_BATCHES:-0}"
    --resume-sampler-max-duration "${RESUME_SAMPLER_MAX_DURATION:-0}"
    --max-train-batches "${MAX_TRAIN_BATCHES}"
    --valid-interval "${VALID_INTERVAL:-3000}"
    --valid-every-epochs "${VALID_EVERY_EPOCHS:-0}"
    --show-progress "${SHOW_PROGRESS:-false}"
    --verbose "${VERBOSE:-false}"
    --seed "${SEED:-42}"
    --epoch-batches-hint "${EPOCH_BATCHES_HINT:-0}"
    --valid-decode "${VALID_DECODE:-true}"
    --valid-only "${VALID_ONLY:-false}"
    --log-zipformer-internals "${LOG_ZIPFORMER_INTERNALS:-false}"
    --exp-dir "${exp_dir}"
    --bpe-model "${ZIPA_ROOT}/ipa_simplified/unigram_127.model"
    --target-mode "${TARGET_MODE:-unicode}"
    --target-vocab "${TARGET_VOCAB:-}"
    --diacritic-loss-scale "${DIACRITIC_LOSS_SCALE:-0.25}"
    --train-shar-dir "${TRAIN_SHAR_DIRS}"
    --valid-shar-dir "${VALID_SHAR_DIRS}"
    --max-shards "${MAX_SHARDS}"
    --min-duration "${MIN_DURATION:-0.12}"
    --max-duration "${MAX_DURATION:-120}"
    --max-padded-duration "${MAX_PADDED_DURATION:-0}"
    --padded-quadratic-duration "${PADDED_QUADRATIC_DURATION:-40}"
    --valid-max-duration "${VALID_MAX_DURATION:-0}"
    --num-workers "${NUM_WORKERS:-4}"
    --valid-num-workers "${VALID_NUM_WORKERS:-1}"
    --prefetch-factor "${PREFETCH_FACTOR:-2}"
    --pin-memory "${PIN_MEMORY:-true}"
    --num-buckets "${NUM_BUCKETS:-8}"
    --wandb "${WANDB:-false}"
    --wandb_project "${WANDB_PROJECT:-zipa}"
    --wandb_run "${WANDB_RUN:-${run_id}}"
    --use-fp16 "${USE_FP16:-false}"
    --use-transducer false --use-ctc true
    --ctc-loss-type "${loss_type}"
    --subphonetic-topology "${SUBPHONETIC_TOPOLOGY:-s3_t2_star_star}"
    --subphonetic-decode "${SUBPHONETIC_DECODE:-s3t2_star_star_greedy_complete}"
    --topology-forward-scale "${TOPOLOGY_FORWARD_SCALE:-1.0}"
    --ctc-loss-scale "${CTC_LOSS_SCALE:-0.2}"
    --intermediate-ottc-position "${INTERMEDIATE_OTTC_POSITION:-none}"
    --intermediate-ottc-loss-scale "${INTERMEDIATE_OTTC_LOSS_SCALE:-0.5}"
    --normalize-ctc-ottc-losses "${NORMALIZE_CTC_OTTC_LOSSES:-false}"
    --valid-save-predictions "${VALID_SAVE_PREDICTIONS:-false}"
    --enable-spec-aug "${ENABLE_SPEC_AUG:-false}"
    --spec-aug-num-frame-masks "${SPEC_AUG_NUM_FRAME_MASKS:-10}"
    --spec-aug-max-mask-fraction "${SPEC_AUG_MAX_MASK_FRACTION:-0.15}"
    --base-lr "${BASE_LR:-0.015}"
    --log-interval "${LOG_INTERVAL:-50}"
    --lr-batches "${LR_BATCHES:-7500}"
    --lr-epochs "${LR_EPOCHS:-3.5}"
    --ref-duration "${REF_DURATION:-600}"
    --label-prior-scale "${LABEL_PRIOR_SCALE:-0.3}"
    --label-prior-momentum "${LABEL_PRIOR_MOMENTUM:-0.9}"
    --cr-loss-scale "${CR_LOSS_SCALE:-0.15}"
    --save-every-n "${SAVE_EVERY_N:-4000}"
    --keep-last-k "${KEEP_LAST_K:-100}"
    --average-period "${AVERAGE_PERIOD:-200}"
    "${model_args[@]}"
  )

  if [[ -n "${QUADRATIC_DURATION:-}" ]]; then
    ZIPA_TRAIN_ARGS+=(
      --quadratic-duration "${QUADRATIC_DURATION}"
    )
  fi

  if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
    ZIPA_TRAIN_ARGS+=(
      --init-checkpoint "${INIT_CHECKPOINT}"
      --init-modules "${INIT_MODULES:-}"
      --init-strict "${INIT_STRICT:-false}"
    )
  fi

  if [[ -n "${UNSUP_SHAR_DIRS:-}" ]]; then
    ZIPA_TRAIN_ARGS+=(
      --use-unsup-cr-ctc true
      --unsup-shar-dir "${UNSUP_SHAR_DIRS}"
      --unsup-cr-ctc-loss-scale "${UNSUP_LOSS_SCALE:-0.5}"
    )
  fi
}
