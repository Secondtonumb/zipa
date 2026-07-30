#!/usr/bin/env bash

set -euo pipefail

ZIPA_ROOT="${ZIPA_ROOT:-/work/gm64/m64000/zipa}"
export ZIPA_ROOT
export LOSS_TYPE=ottc
export MODEL_SIZE=large
export DATA_SCOPE=all
export EPOCHS=20

# Miyabi exposes one GPU per selected node, so four GPUs means four nodes.
export NNODES=4
export NPROC_PER_NODE=1
export NCPUS=32
export WALLTIME=24:00:00
export QUEUE=regular-g
export GROUP=gm64

# Keep the tested aggregate duration budget: 4 ranks x 120 s = 480 s.
export MAX_DURATION=120
export NUM_WORKERS=2
export USE_FP16=true
export BASE_LR=0.003
export SAVE_EVERY_N=4000
export VALID_EVERY_EPOCHS=1
export VALID_DECODE=true
export PANPHON_SITE_PACKAGES="${ZIPA_ROOT}/.deps/panphon_site"

export INIT_CHECKPOINT="${ZIPA_ROOT}/checkpoints/zipa-large-crctc-500k/zipa_large_crctc_500000_avg10.pth"
export INIT_STRICT=false

export RUN_ID=ipapackpp_all_large_ottc_init_crctc500k_4gpu_20ep
export EXP_DIR="${ZIPA_ROOT}/zipformer/exp/${RUN_ID}"
export JOB_NAME=zipa_all_l_ot4

if [[ ! -f "${INIT_CHECKPOINT}" ]]; then
  echo "ERROR: initialization checkpoint is missing: ${INIT_CHECKPOINT}" >&2
  exit 2
fi
if [[ ! -d "${PANPHON_SITE_PACKAGES}/panphon" ]]; then
  echo "ERROR: project-local PanPhon is missing: ${PANPHON_SITE_PACKAGES}" >&2
  exit 2
fi

cd "${ZIPA_ROOT}"
exec bash run_scripts/zipa/submit_multinode.sh
