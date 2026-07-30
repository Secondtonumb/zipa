# ZipA multi-server synchronization

This repository is the source of truth for code and experiment definitions.
Datasets, checkpoints, logs, caches, and Python environments are deliberately
excluded from Git because the current local copies are several terabytes.

## What to put on common DB

Store one clone of the Git repository plus any data/checkpoints needed by both
servers. Keep the large objects outside the clone:

```text
COMMON_DB/
├── code/zipa/
├── data/ipapack_plus_all/
└── checkpoints/
```

On every server, check out the same commit and either symlink the shared data
into the clone or pass explicit paths through `TRAIN_SHAR_DIRS`,
`VALID_SHAR_DIRS`, and `INIT_CHECKPOINT`.

```bash
git clone <ZIPA_GIT_URL> zipa
cd zipa
git checkout <SYNC_COMMIT>
ln -s /path/to/COMMON_DB/data/ipapack_plus_all data/ipapack_plus_all
```

Do not let two jobs write to the same `EXP_DIR`. Give every server/run a unique
`RUN_ID` and output directory, for example:

```bash
source run_scripts/zipa/server_env.sh
export RUN_ID="server_a_en_spottc_seed42"
export EXP_DIR="/server-local/zipa_exp/${RUN_ID}"
export DATA_SCOPE=english
export LOSS_TYPE=subphonetic_ottc
bash run_scripts/zipa/submit_multinode.sh
```

Use a different `RUN_ID` and `EXP_DIR` on the second server. Copy completed
checkpoints and compact metrics back to common DB after a job finishes; avoid
training directly into one shared experiment directory.

## Per-server environment

Copy the template without committing the machine-specific version:

```bash
cp run_scripts/zipa/server_env.example.sh \
   run_scripts/zipa/server_env.sh
```

Edit `ZIPA_ROOT`, `PYTHON_BIN`, `CONDA_LIB`, queue/group defaults, and the
server-local output root. Source it before a launch:

```bash
source run_scripts/zipa/server_env.sh
```

The Conda `lib` directory must be first in `LD_LIBRARY_PATH`; otherwise `k2`
may load the system `libstdc++` and fail with a missing `GLIBCXX` symbol.

## Verification on each server

```bash
bash -n run_scripts/zipa/*.sh run_scripts/zipa/*.pbs

PYTHONPATH="$ZIPA_ROOT/icefall:$ZIPA_ROOT/zipformer_crctc:$ZIPA_ROOT/scripts" \
"$PYTHON_BIN" -m pytest -q \
  zipformer_crctc/test_ifmdd_losses.py \
  zipformer_crctc/test_intermediate_ottc_probe.py \
  zipformer_crctc/test_ipa_target_tokenizer.py

DRY_RUN=1 DATA_SCOPE=smoke LOSS_TYPE=ctc \
  bash run_scripts/zipa/submit_multinode.sh
```

The dry run prints the exact `qsub` command without submitting a job.
