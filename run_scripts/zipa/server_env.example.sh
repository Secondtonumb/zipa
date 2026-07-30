#!/usr/bin/env bash

# Copy this file to server_env.sh, edit it for one compute server, and source it.
# server_env.sh is intentionally ignored because paths differ between machines.

export ZIPA_ROOT="/path/to/zipa"
export PYTHON_BIN="/path/to/conda/envs/sb_k2_cuda/bin/python"
export CONDA_LIB="/path/to/conda/envs/sb_k2_cuda/lib"

export LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${ZIPA_ROOT}/icefall:${ZIPA_ROOT}/zipformer_crctc:${ZIPA_ROOT}/scripts:${PYTHONPATH:-}"

# PBS defaults. Override these per launch when needed.
export QUEUE="regular-g"
export GROUP="gm64"
export NNODES="2"
export NPROC_PER_NODE="1"
export NCPUS="32"

# Keep active writes local to each compute server.
export ZIPA_EXP_ROOT="/server-local/zipa_exp"
export LOG_DIR="/server-local/zipa_logs"

# Typical shared-data locations. Uncomment and edit when the data is not
# symlinked below ZIPA_ROOT/data.
# export TRAIN_SHAR_DIRS="/path/to/COMMON_DB/data/train_a,/path/to/COMMON_DB/data/train_b"
# export VALID_SHAR_DIRS="/path/to/COMMON_DB/data/dev"
# export INIT_CHECKPOINT="/path/to/COMMON_DB/checkpoints/model.pt"
