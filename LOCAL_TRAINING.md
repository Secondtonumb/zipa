# Local ZipA training

ZipA can train directly from local Lhotse SHAR directories. Use the
`sb_k2_cuda` environment and keep its C++ runtime first in `LD_LIBRARY_PATH`:

```bash
export ZIPA_PYTHON=/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python
export LD_LIBRARY_PATH=/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$PWD/icefall:${PYTHONPATH:-}
```

## One-batch smoke test

This uses one local French IPA Pack++ shard and writes `epoch-1.pt`:

```bash
$ZIPA_PYTHON zipformer_crctc/train.py \
  --world-size 1 --num-epochs 1 --max-train-batches 1 \
  --wandb false --use-fp16 false --exp-dir zipformer/exp/smoke_ctc \
  --train-shar-dir data/ipapack_plus_all/ipapack_plus_1/mls_french_shar/train \
  --valid-shar-dir data/ipapack_plus_all/ipapack_plus_1/mls_french_shar/dev \
  --max-shards 1 --max-duration 30 --num-workers 0 \
  --enable-spec-aug false --use-transducer false --use-ctc true \
  --ctc-loss-type ctc
```

Remove `--max-train-batches` and `--max-shards` for a full run. Multiple SHAR
directories can be supplied as a comma-separated list.

## Loss variants

Select the objective with `--ctc-loss-type`:

- `ctc`: standard PyTorch CTC.
- `ctc_label_prior`: k2 CTC with cross-epoch EMA acoustic label priors.
- `ottc`: IF-MDD ordered optimal-transport CTC with a learned frame-mass head.
- `crctc`: ZipA CTC plus consistency regularization over two augmented views.
- `crottc`: IF-MDD OTTC plus consistency regularization over two augmented views.

Label-prior controls are `--label-prior-scale` and
`--label-prior-momentum`. CR controls remain `--cr-loss-scale`,
`--cr-loss-masked-scale`, and `--time-mask-ratio`. For `crctc` and `crottc`,
keep `--enable-spec-aug false`; their two independent augmentations are applied
inside the model.

## Launch scripts

The scripts under `run_scripts/zipa/` default to a safe one-batch, one-shard
run. Select any migrated objective with `LOSS_TYPE`.

Single GPU smoke test:

```bash
LOSS_TYPE=crottc GPUS=1 bash run_scripts/zipa/train_single_node.sh
```

Single-node multi-GPU training on all completed local train/dev SHARs:

```bash
LOSS_TYPE=crottc MODEL_SIZE=large DATA_SCOPE=all \
MAX_TRAIN_BATCHES=0 MAX_SHARDS=0 GPUS=4 USE_FP16=true \
bash run_scripts/zipa/train_single_node.sh
```

Two-node PBS smoke test, one GPU process per node:

```bash
LOSS_TYPE=crottc NNODES=2 DATA_SCOPE=smoke \
bash run_scripts/zipa/submit_multinode.sh
```

Full two-node training:

```bash
LOSS_TYPE=crottc MODEL_SIZE=large NNODES=2 NPROC_PER_NODE=1 \
DATA_SCOPE=all MAX_TRAIN_BATCHES=0 MAX_SHARDS=0 USE_FP16=true \
WALLTIME=24:00:00 JOB_NAME=zipa_crottc_large_2n \
bash run_scripts/zipa/submit_multinode.sh
```

Submit all five objectives as separate multi-node jobs:

```bash
NNODES=2 DATA_SCOPE=all MODEL_SIZE=large MAX_TRAIN_BATCHES=0 MAX_SHARDS=0 \
WALLTIME=24:00:00 bash run_scripts/zipa/submit_loss_sweep.sh
```

Resume an experiment whose folder already contains `epoch-10.pt`:

```bash
LOSS_TYPE=crottc START_EPOCH=11 \
EXP_DIR=/work/gm64/m64000/zipa/zipformer/exp/crottc_large_JOB_ID \
GPUS=4 DATA_SCOPE=all MAX_TRAIN_BATCHES=0 MAX_SHARDS=0 \
bash run_scripts/zipa/train_single_node.sh
```

For PBS resume, pass the same `START_EPOCH` and `EXP_DIR` variables to
`submit_multinode.sh`.

On this cluster the normal allocation uses one GPU process per `regular-g`
node. Increase `NPROC_PER_NODE` only if each allocated node exposes multiple
GPUs. Per-rank `--max-duration` is controlled by `MAX_DURATION`; reduce it if
the model runs out of GPU memory.
