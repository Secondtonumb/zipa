#!/usr/bin/env python3
# Copyright    2021-2023  Xiaomi Corp.        (authors: Fangjun Kuang,
#                                                       Wei Kang,
#                                                       Mingshuang Luo,
#                                                       Zengwei Yao,
#                                                       Daniel Povey)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Usage:

export CUDA_VISIBLE_DEVICES="0,1,2,3"

# For non-streaming model training:
./zipformer/train.py \
  --world-size 4 \
  --num-epochs 30 \
  --start-epoch 1 \
  --use-fp16 1 \
  --exp-dir zipformer/exp \
  --full-libri 1 \
  --max-duration 1000

# For streaming model training:
./zipformer/train.py \
  --world-size 4 \
  --num-epochs 30 \
  --start-epoch 1 \
  --use-fp16 1 \
  --exp-dir zipformer/exp \
  --causal 1 \
  --full-libri 1 \
  --max-duration 1000

It supports training with:
  - transducer loss (default), with `--use-transducer True --use-ctc False`
  - ctc loss (not recommended), with `--use-transducer False --use-ctc True`
  - transducer loss & ctc loss, with `--use-transducer True --use-ctc True`
  - ctc loss & attention decoder loss, no transducer loss,
    with `--use-transducer False --use-ctc True --use-attention-decoder True`
"""

import re
import argparse
import copy
import json
import logging
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from shutil import copyfile
from typing import Any, Dict, Optional, Tuple, Union

# Older Zipformer helpers still use torch.cuda.amp decorators.  Filter their
# deprecation warning before importing those modules so interactive logs start
# with the actual training configuration.
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"`torch\.cuda\.amp\.custom_(fwd|bwd).*",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"`torch\.cuda\.amp\.autocast.*",
)

import wandb

import k2
import optim
import sentencepiece as spm
import torch
import torch.multiprocessing as mp
import torch.nn as nn
from asr_datamodule import MultilingualAsrDataModule
from attention_decoder import AttentionDecoderModel
from decoder import Decoder
from joiner import Joiner
from lhotse.cut import Cut
from spec_augment import SpecAugment
from lhotse.dataset.sampling.base import CutSampler
from lhotse.utils import fix_random_seed
from model import AsrModel
from optim import Eden, ScaledAdam
from scaling import ScheduledFloat
from subsampling import Conv2dSubsampling
from torch import Tensor
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm
from zipformer import Zipformer2

from icefall import diagnostics
from icefall.checkpoint import load_checkpoint, remove_checkpoints
from icefall.checkpoint import save_checkpoint as save_checkpoint_impl
from icefall.checkpoint import (
    save_checkpoint_with_global_batch_idx,
    update_averaged_model,
)
from icefall.dist import cleanup_dist, setup_dist
from icefall.decode import ctc_greedy_search
from ifmdd_losses import (
    s3t2_greedy_complete,
    s3t2_star_star_greedy_complete,
)
from ipa_target_tokenizer import IpaTargetTokenizer
from icefall.env import get_env_info
from icefall.err import raise_grad_scale_is_too_small_error
from icefall.hooks import register_inf_check_hooks
from icefall.utils import (
    AttributeDict,
    MetricsTracker,
    get_parameter_groups_with_lrs,
    setup_logger,
    str2bool,
)

LRSchedulerType = Union[torch.optim.lr_scheduler._LRScheduler, optim.LRScheduler]


class _ZipformerLogFilter(logging.Filter):
    def __init__(self, show_internals: bool):
        super().__init__()
        self.show_internals = show_internals

    def filter(self, record: logging.LogRecord) -> bool:
        if self.show_internals or record.levelno > logging.INFO:
            return True
        return Path(record.pathname).name != "scaling.py"

def get_adjusted_batch_count(params: AttributeDict) -> float:
    # returns the number of batches we would have used so far if we had used the reference
    # duration.  This is for purposes of set_batch_count().
    return (
        params.batch_idx_train
        * (params.max_duration * params.world_size)
        / params.ref_duration
    )


def set_batch_count(model: Union[nn.Module, DDP], batch_count: float) -> None:
    if isinstance(model, DDP):
        # get underlying nn.Module
        model = model.module
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = batch_count
        if hasattr(module, "name"):
            module.name = name


def add_model_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--num-encoder-layers",
        type=str,
        default="2,2,3,4,3,2",
        help="Number of zipformer encoder layers per stack, comma separated.",
    )

    parser.add_argument(
        "--downsampling-factor",
        type=str,
        default="1,2,4,8,4,2",
        help="Downsampling factor for each stack of encoder layers.",
    )

    parser.add_argument(
        "--feedforward-dim",
        type=str,
        default="512,768,1024,1536,1024,768",
        help="Feedforward dimension of the zipformer encoder layers, per stack, comma separated.",
    )

    parser.add_argument(
        "--num-heads",
        type=str,
        default="4,4,4,8,4,4",
        help="Number of attention heads in the zipformer encoder layers: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--encoder-dim",
        type=str,
        default="192,256,384,512,384,256",
        help="Embedding dimension in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--query-head-dim",
        type=str,
        default="32",
        help="Query/key dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--value-head-dim",
        type=str,
        default="12",
        help="Value dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--pos-head-dim",
        type=str,
        default="4",
        help="Positional-encoding dimension per head in encoder stacks: a single int or comma-separated list.",
    )

    parser.add_argument(
        "--pos-dim",
        type=int,
        default="48",
        help="Positional-encoding embedding dimension",
    )

    parser.add_argument(
        "--encoder-unmasked-dim",
        type=str,
        default="192,192,256,256,256,192",
        help="Unmasked dimensions in the encoders, relates to augmentation during training.  "
        "A single int or comma-separated list.  Must be <= each corresponding encoder_dim.",
    )

    parser.add_argument(
        "--cnn-module-kernel",
        type=str,
        default="31,31,15,15,15,31",
        help="Sizes of convolutional kernels in convolution modules in each encoder stack: "
        "a single int or comma-separated list.",
    )

    parser.add_argument(
        "--decoder-dim",
        type=int,
        default=512,
        help="Embedding dimension in the decoder model.",
    )

    parser.add_argument(
        "--joiner-dim",
        type=int,
        default=512,
        help="""Dimension used in the joiner model.
        Outputs from the encoder and decoder model are projected
        to this dimension before adding.
        """,
    )

    parser.add_argument(
        "--attention-decoder-dim",
        type=int,
        default=512,
        help="""Dimension used in the attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-num-layers",
        type=int,
        default=6,
        help="""Number of transformer layers used in attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-attention-dim",
        type=int,
        default=512,
        help="""Attention dimension used in attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-num-heads",
        type=int,
        default=8,
        help="""Number of attention heads used in attention decoder""",
    )

    parser.add_argument(
        "--attention-decoder-feedforward-dim",
        type=int,
        default=2048,
        help="""Feedforward dimension used in attention decoder""",
    )

    parser.add_argument(
        "--causal",
        type=str2bool,
        default=False,
        help="If True, use causal version of model.",
    )

    parser.add_argument(
        "--chunk-size",
        type=str,
        default="16,32,64,-1",
        help="Chunk sizes (at 50Hz frame rate) will be chosen randomly from this list during training. "
        " Must be just -1 if --causal=False",
    )

    parser.add_argument(
        "--left-context-frames",
        type=str,
        default="64,128,256,-1",
        help="Maximum left-contexts for causal training, measured in frames which will "
        "be converted to a number of chunks.  If splitting into chunks, "
        "chunk left-context frames will be chosen randomly from this list; else not relevant.",
    )

    parser.add_argument(
        "--use-transducer",
        type=str2bool,
        default=True,
        help="If True, use Transducer head.",
    )

    parser.add_argument(
        "--use-ctc",
        type=str2bool,
        default=False,
        help="If True, use CTC head.",
    )

    parser.add_argument(
        "--use-attention-decoder",
        type=str2bool,
        default=False,
        help="If True, use attention-decoder head.",
    )
    
    parser.add_argument(
        "--use-cr-ctc",
        type=str2bool,
        default=False,
        help="If True, use consistency-regularized CTC.",
    )

    parser.add_argument(
        "--use-unsup-cr-ctc",
        type=str2bool,
        default=False,
        help="If True, use consistency-regularized CTC.",
    )
    
    parser.add_argument(
        "--use-mask-threshold",
        type=float,
        default=0.8,
        help="If True, use consistency-regularized CTC.",
    )
    
    parser.add_argument(
        "--remove-diacritics",
        type=str2bool,
        default=False,
        help="If True, use consistency-regularized CTC.",
    )
    
def get_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--world-size",
        type=int,
        default=1,
        help="Number of GPUs for DDP training.",
    )

    parser.add_argument(
        "--master-port",
        type=int,
        default=12354,
        help="Master port to use for DDP training.",
    )

    parser.add_argument(
        "--wandb",
        type=str2bool,
        default=True,
        help="Should various information be logged in wandb.",
    )
    
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="transducer",
    )
    
    parser.add_argument(
        "--wandb_run",
        type=str,
        default="zipformer-transducer",
    )

    parser.add_argument(
        "--num-epochs",
        type=int,
        default=30,
        help="Number of epochs to train.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
        help="Stop each epoch after this many batches; 0 runs the full epoch.",
    )
    parser.add_argument(
        "--valid-interval",
        type=int,
        default=3000,
        help="Run validation after this many global training batches.",
    )
    parser.add_argument(
        "--valid-every-epochs",
        type=int,
        default=0,
        help=(
            "Validate at the end of every N epochs; 0 uses "
            "--valid-interval during training batches."
        ),
    )
    parser.add_argument(
        "--show-progress",
        type=str2bool,
        default=False,
        help="Show tqdm progress bars for training and validation.",
    )
    parser.add_argument(
        "--verbose",
        type=str2bool,
        default=False,
        help="Log every training batch instead of using --log-interval.",
    )
    parser.add_argument(
        "--epoch-batches-hint",
        type=int,
        default=0,
        help="Optional tqdm total for one epoch; 0 uses an indeterminate bar.",
    )
    parser.add_argument(
        "--valid-decode",
        type=str2bool,
        default=True,
        help="Greedy-decode validation batches and report phone error rate.",
    )
    parser.add_argument(
        "--valid-only",
        type=str2bool,
        default=False,
        help=(
            "Load the requested checkpoint, run validation once, write the "
            "usual validation artifacts, and exit without creating a train "
            "DataLoader or updating model parameters."
        ),
    )
    parser.add_argument(
        "--log-zipformer-internals",
        type=str2bool,
        default=False,
        help="Keep verbose ScheduledFloat/Whitening INFO messages.",
    )

    parser.add_argument(
        "--start-epoch",
        type=int,
        default=1,
        help="""Resume training from this epoch. It should be positive.
        If larger than 1, it will load checkpoint from
        exp-dir/epoch-{start_epoch-1}.pt
        """,
    )

    parser.add_argument(
        "--start-batch",
        type=int,
        default=0,
        help="""If positive, --start-epoch is ignored and
        it loads the checkpoint from exp-dir/checkpoint-{start_batch}.pt
        """,
    )
    parser.add_argument(
        "--resume-sampler",
        type=str2bool,
        default=True,
        help=(
            "Restore the checkpoint's sampler position when resuming from a "
            "batch checkpoint. Disable this when changing dynamic-batching "
            "parameters such as max-duration or num-buckets."
        ),
    )

    parser.add_argument(
        "--exp-dir",
        type=str,
        default="zipformer/exp",
        help="""The experiment dir.
        It specifies the directory where all training related
        files, e.g., checkpoints, log, etc, are saved
        """,
    )

    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default="",
        help=(
            "Initialize matching model parameters from a checkpoint before "
            "starting epoch 1. Supports both a bare state_dict and an "
            "Icefall checkpoint containing a 'model' state_dict."
        ),
    )
    parser.add_argument(
        "--init-modules",
        type=str,
        default="",
        help=(
            "Optional comma-separated parameter prefixes to initialize; "
            "empty loads every compatible parameter."
        ),
    )
    parser.add_argument(
        "--init-strict",
        type=str2bool,
        default=False,
        help="Fail if initialized and current model state_dicts do not match exactly.",
    )

    parser.add_argument(
        "--bpe-model",
        type=str,
        default="ipa_simplified/unigram_127.model",
        help="Path to the BPE model",
    )
    parser.add_argument(
        "--target-mode",
        choices=[
            "unicode",
            "unicode_reduced",
            "unicode_no_modifiers",
            "panphon",
            "panphon_reduced",
            "panphon_base_diacritic_multilabel",
        ],
        default="unicode",
        help="Encoder target tokenization for the English diacritic ablation.",
    )
    parser.add_argument(
        "--target-vocab",
        type=str,
        default="",
        help="JSON vocabulary built by scripts/build_english_ipa_target_vocabs.py.",
    )
    parser.add_argument(
        "--diacritic-loss-scale",
        type=float,
        default=0.25,
        help="Auxiliary ordered multilabel BCE weight.",
    )

    parser.add_argument(
        "--base-lr", type=float, default=0.045, help="The base learning rate."
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Log training metrics and data/compute timing every N batches.",
    )
    parser.add_argument(
        "--lr-batches",
        type=float,
        default=7500,
        help="""Number of steps that affects how rapidly the learning rate
        decreases. We suggest not to change this.""",
    )

    parser.add_argument(
        "--grad-accumulation",
        type=float,
        default=1.0,
        help="""Number of steps for gradient accumulation.""",
    )

    parser.add_argument(
        "--lr-epochs",
        type=float,
        default=3.5,
        help="""Number of epochs that affects how rapidly the learning rate decreases.
        """,
    )

    parser.add_argument(
        "--ref-duration",
        type=float,
        default=600,
        help="Reference batch duration for purposes of adjusting batch counts for setting various "
        "schedules inside the model",
    )

    parser.add_argument(
        "--context-size",
        type=int,
        default=2,
        help="The context size in the decoder. 1 means bigram; 2 means tri-gram",
    )

    parser.add_argument(
        "--prune-range",
        type=int,
        default=5,
        help="The prune range for rnnt loss, it means how many symbols(context)"
        "we are using to compute the loss",
    )

    parser.add_argument(
        "--lm-scale",
        type=float,
        default=0.25,
        help="The scale to smooth the loss with lm "
        "(output of prediction network) part.",
    )

    parser.add_argument(
        "--am-scale",
        type=float,
        default=0.10,
        help="The scale to smooth the loss with am (output of encoder network) part.",
    )

    parser.add_argument(
        "--simple-loss-scale",
        type=float,
        default=0.5,
        help="To get pruning ranges, we will calculate a simple version"
        "loss(joiner is just addition), this simple loss also uses for"
        "training (as a regularization item). We will scale the simple loss"
        "with this parameter before adding to the final loss.",
    )

    parser.add_argument(
        "--ctc-loss-scale",
        type=float,
        default=0.2,
        help="Scale for CTC loss.",
    )
    parser.add_argument(
        "--ctc-loss-type",
        type=str,
        choices=[
            "auto",
            "ctc",
            "ctc_label_prior",
            "ottc",
            "crctc",
            "crottc",
            "subphonetic_ottc",
        ],
        default="auto",
        help="CTC-family objective. 'auto' preserves --use-cr-ctc behavior.",
    )
    parser.add_argument(
        "--subphonetic-topology",
        type=str,
        choices=["s3_t2", "s3_t2_star_star"],
        default="s3_t2_star_star",
        help="Topology used by subphonetic_ottc checkpoints.",
    )
    parser.add_argument(
        "--subphonetic-decode",
        type=str,
        choices=["s3t2_greedy_complete", "s3t2_star_star_greedy_complete"],
        default="s3t2_star_star_greedy_complete",
        help="Phone collapse used for subphonetic validation/decode.",
    )
    parser.add_argument(
        "--topology-forward-scale",
        type=float,
        default=1.0,
        help=(
            "Weight of the exact S3T2 topology forward-sum term added to "
            "subphonetic OTTC."
        ),
    )
    parser.add_argument(
        "--intermediate-ottc-position",
        type=str,
        choices=["none", "quarter", "middle", "three-quarter"],
        default="none",
        help=(
            "Attach an auxiliary OTTC head after 1/4, 1/2, or 3/4 of all "
            "internal Zipformer layers. The hidden state is captured before "
            "the selected stack's upsampling/residual combiner."
        ),
    )
    parser.add_argument(
        "--intermediate-ottc-loss-scale",
        type=float,
        default=0.5,
        help="Scale for the intermediate OTTC auxiliary loss.",
    )
    parser.add_argument(
        "--normalize-ctc-ottc-losses",
        type=str2bool,
        default=False,
        help=(
            "Normalize summed CTC by encoder frames and summed intermediate "
            "OTTC by utterances before applying their loss scales. This makes "
            "a 0.5/0.5 multitask setting numerically meaningful. Disabled by "
            "default to preserve existing recipes."
        ),
    )
    parser.add_argument(
        "--valid-save-predictions",
        type=str2bool,
        default=False,
        help=(
            "Save per-example final-CTC and intermediate-OTTC ref/hyp JSONL "
            "and TSV files for every decoded validation epoch."
        ),
    )
    parser.add_argument(
        "--label-prior-scale",
        type=float,
        default=0.3,
        help="Acoustic label-prior subtraction scale for ctc_label_prior.",
    )
    parser.add_argument(
        "--label-prior-momentum",
        type=float,
        default=0.9,
        help="Cross-epoch EMA momentum for acoustic label priors.",
    )

    parser.add_argument(
        "--attention-decoder-loss-scale",
        type=float,
        default=0.8,
        help="Scale for attention-decoder loss.",
    )

    parser.add_argument(
        "--cr-loss-scale",
        type=float,
        default=0.15,
        help="Scale for consistency-regularization loss.",
    )

    parser.add_argument(
        "--unsup-cr-ctc-loss-scale",
        type=float,
        default=0.5,
        help="Scale for consistency-regularization loss.",
    )


    parser.add_argument(
        "--time-mask-ratio",
        type=float,
        default=2.0,
        help="When using cr-ctc, we increase the amount of time-masking in SpecAugment.",
    )
    
    parser.add_argument(
        "--cr-loss-masked-scale",
        type=float,
        default=1.0,
        help="The value used to scale up the cr_loss at masked positions",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="The seed for random generators intended for reproducibility",
    )

    parser.add_argument(
        "--print-diagnostics",
        type=str2bool,
        default=False,
        help="Accumulate stats on activations, print them and exit.",
    )

    parser.add_argument(
        "--inf-check",
        type=str2bool,
        default=False,
        help="Add hooks to check for infinite module outputs and gradients.",
    )

    parser.add_argument(
        "--save-every-n",
        type=int,
        default=4000,
        help="""Save checkpoint after processing this number of batches"
        periodically. We save checkpoint to exp-dir/ whenever
        params.batch_idx_train % save_every_n == 0. The checkpoint filename
        has the form: f'exp-dir/checkpoint-{params.batch_idx_train}.pt'
        Note: It also saves checkpoint to `exp-dir/epoch-xxx.pt` at the
        end of each epoch where `xxx` is the epoch number counting from 1.
        """,
    )

    parser.add_argument(
        "--keep-last-k",
        type=int,
        default=100,
        help="""Only keep this number of checkpoints on disk.
        For instance, if it is 3, there are only 3 checkpoints
        in the exp-dir with filenames `checkpoint-xxx.pt`.
        It does not affect checkpoints with name `epoch-xxx.pt`.
        """,
    )

    parser.add_argument(
        "--average-period",
        type=int,
        default=200,
        help="""Update the averaged model, namely `model_avg`, after processing
        this number of batches. `model_avg` is a separate version of model,
        in which each floating-point parameter is the average of all the
        parameters from the start of training. Each time we take the average,
        we do: `model_avg = model * (average_period / batch_idx_train) +
            model_avg * ((batch_idx_train - average_period) / batch_idx_train)`.
        """,
    )

    parser.add_argument(
        "--use-fp16",
        type=str2bool,
        default=False,
        help="Whether to use half precision training.",
    )

    add_model_arguments(parser)

    return parser


def get_params() -> AttributeDict:
    """Return a dict containing training parameters.

    All training related parameters that are not passed from the commandline
    are saved in the variable `params`.

    Commandline options are merged into `params` after they are parsed, so
    you can also access them via `params`.

    Explanation of options saved in `params`:

        - best_train_loss: Best training loss so far. It is used to select
                           the model that has the lowest training loss. It is
                           updated during the training.

        - best_valid_loss: Best validation loss so far. It is used to select
                           the model that has the lowest validation loss. It is
                           updated during the training.

        - best_train_epoch: It is the epoch that has the best training loss.

        - best_valid_epoch: It is the epoch that has the best validation loss.

        - batch_idx_train: Used to writing statistics to wandb. It
                           contains number of batches trained so far across
                           epochs.

        - log_interval:  Print training loss if batch_idx % log_interval` is 0

        - reset_interval: Reset statistics if batch_idx % reset_interval is 0

        - valid_interval:  Run validation if batch_idx % valid_interval is 0

        - feature_dim: The model input dim. It has to match the one used
                       in computing features.

        - subsampling_factor:  The subsampling factor for the model.

        - warm_step: The warmup period that dictates the decay of the
              scale on "simple" (un-pruned) loss.
    """
    params = AttributeDict(
        {
            "best_train_loss": float("inf"),
            "best_valid_loss": float("inf"),
            "best_valid_ter": float("inf"),
            "best_valid_probe_per": float("inf"),
            "best_train_epoch": -1,
            "best_valid_epoch": -1,
            "best_valid_ter_epoch": -1,
            "best_valid_probe_per_epoch": -1,
            "batch_idx_train": 0,
            "log_interval": 50,
            "reset_interval": 200,
            "valid_interval": 3000,  # For the 100h subset, use 800
            # parameters for zipformer
            "feature_dim": 80,
            "subsampling_factor": 4,  # not passed in, this is fixed.
            # parameters for attention-decoder
            "ignore_id": -1,
            "label_smoothing": 0.1,
            "warm_step": 2000,
            "env_info": None,#get_env_info(),
            "base_lr": 5e-4
        }
    )

    return params


def _to_int_tuple(s: str):
    return tuple(map(int, s.split(",")))


def get_encoder_embed(params: AttributeDict) -> nn.Module:
    # encoder_embed converts the input of shape (N, T, num_features)
    # to the shape (N, (T - 7) // 2, encoder_dims).
    # That is, it does two things simultaneously:
    #   (1) subsampling: T -> (T - 7) // 2
    #   (2) embedding: num_features -> encoder_dims
    # In the normal configuration, we will downsample once more at the end
    # by a factor of 2, and most of the encoder stacks will run at a lower
    # sampling rate.
    encoder_embed = Conv2dSubsampling(
        in_channels=params.feature_dim,
        out_channels=_to_int_tuple(params.encoder_dim)[0],
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
    )
    return encoder_embed

def get_spec_augment(params: AttributeDict) -> SpecAugment:
    num_frame_masks = int(10 * params.time_mask_ratio)
    max_frames_mask_fraction = 0.15 * params.time_mask_ratio
    logging.info(
        f"num_frame_masks: {num_frame_masks}, "
        f"max_frames_mask_fraction: {max_frames_mask_fraction}"
    )
    spec_augment = SpecAugment(
        time_warp_factor=0,  # Do time warping in model.py
        num_frame_masks=num_frame_masks,  # default: 10
        features_mask_size=27,
        num_feature_masks=2,
        frames_mask_size=100,
        max_frames_mask_fraction=max_frames_mask_fraction,  # default: 0.15
    )
    return spec_augment

def get_encoder_model(params: AttributeDict) -> nn.Module:
    encoder = Zipformer2(
        output_downsampling_factor=1,
        downsampling_factor=_to_int_tuple(params.downsampling_factor),
        num_encoder_layers=_to_int_tuple(params.num_encoder_layers),
        encoder_dim=_to_int_tuple(params.encoder_dim),
        encoder_unmasked_dim=_to_int_tuple(params.encoder_unmasked_dim),
        query_head_dim=_to_int_tuple(params.query_head_dim),
        pos_head_dim=_to_int_tuple(params.pos_head_dim),
        value_head_dim=_to_int_tuple(params.value_head_dim),
        pos_dim=params.pos_dim,
        num_heads=_to_int_tuple(params.num_heads),
        feedforward_dim=_to_int_tuple(params.feedforward_dim),
        cnn_module_kernel=_to_int_tuple(params.cnn_module_kernel),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=params.causal,
        chunk_size=_to_int_tuple(params.chunk_size),
        left_context_frames=_to_int_tuple(params.left_context_frames),
    )
    return encoder


def get_decoder_model(params: AttributeDict) -> nn.Module:
    decoder = Decoder(
        vocab_size=params.vocab_size,
        decoder_dim=params.decoder_dim,
        blank_id=params.blank_id,
        context_size=params.context_size,
    )
    return decoder


def get_joiner_model(params: AttributeDict) -> nn.Module:
    joiner = Joiner(
        encoder_dim=max(_to_int_tuple(params.encoder_dim)),
        decoder_dim=params.decoder_dim,
        joiner_dim=params.joiner_dim,
        vocab_size=params.vocab_size,
    )
    return joiner


def get_attention_decoder_model(params: AttributeDict) -> nn.Module:
    decoder = AttentionDecoderModel(
        vocab_size=params.vocab_size,
        decoder_dim=params.attention_decoder_dim,
        num_decoder_layers=params.attention_decoder_num_layers,
        attention_dim=params.attention_decoder_attention_dim,
        num_heads=params.attention_decoder_num_heads,
        feedforward_dim=params.attention_decoder_feedforward_dim,
        memory_dim=max(_to_int_tuple(params.encoder_dim)),
        sos_id=params.sos_id,
        eos_id=params.eos_id,
        ignore_id=params.ignore_id,
        label_smoothing=params.label_smoothing,
    )
    return decoder


def get_model(params: AttributeDict) -> nn.Module:
    assert params.use_transducer or params.use_ctc, (
        f"At least one of them should be True, "
        f"but got params.use_transducer={params.use_transducer}, "
        f"params.use_ctc={params.use_ctc}"
    )

    encoder_embed = get_encoder_embed(params)
    encoder = get_encoder_model(params)

    if params.use_transducer:
        decoder = get_decoder_model(params)
        joiner = get_joiner_model(params)
    else:
        decoder = None
        joiner = None

    if params.use_attention_decoder:
        attention_decoder = get_attention_decoder_model(params)
    else:
        attention_decoder = None

    model = AsrModel(
        encoder_embed=encoder_embed,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        attention_decoder=attention_decoder,
        encoder_dim=max(_to_int_tuple(params.encoder_dim)),
        decoder_dim=params.decoder_dim,
        vocab_size=params.vocab_size,
        use_transducer=params.use_transducer,
        use_ctc=params.use_ctc,
        use_attention_decoder=params.use_attention_decoder,
        ctc_loss_type=getattr(params, "ctc_loss_type", "ctc"),
        label_prior_scale=getattr(params, "label_prior_scale", 0.3),
        label_prior_momentum=getattr(params, "label_prior_momentum", 0.9),
        intermediate_ottc_position=getattr(
            params, "intermediate_ottc_position", "none"
        ),
        subphonetic_topology=getattr(
            params, "subphonetic_topology", "s3_t2_star_star"
        ),
        topology_forward_scale=getattr(params, "topology_forward_scale", 1.0),
        diacritic_head_num_labels=getattr(
            params, "diacritic_head_num_labels", 0
        ),
    )
    return model


def load_checkpoint_if_available(
    params: AttributeDict,
    model: nn.Module,
    model_avg: nn.Module = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRSchedulerType] = None,
) -> Optional[Dict[str, Any]]:
    """Load checkpoint from file.

    If params.start_batch is positive, it will load the checkpoint from
    `params.exp_dir/checkpoint-{params.start_batch}.pt`. Otherwise, if
    params.start_epoch is larger than 1, it will load the checkpoint from
    `params.start_epoch - 1`.

    Apart from loading state dict for `model` and `optimizer` it also updates
    `best_train_epoch`, `best_train_loss`, `best_valid_epoch`,
    and `best_valid_loss` in `params`.

    Args:
      params:
        The return value of :func:`get_params`.
      model:
        The training model.
      model_avg:
        The stored model averaged from the start of training.
      optimizer:
        The optimizer that we are using.
      scheduler:
        The scheduler that we are using.
    Returns:
      Return a dict containing previously saved training info.
    """
    if params.start_batch > 0:
        filename = params.exp_dir / f"checkpoint-{params.start_batch}.pt"
    elif params.start_epoch > 1:
        filename = params.exp_dir / f"epoch-{params.start_epoch-1}.pt"
    else:
        return None

    assert filename.is_file(), f"{filename} does not exist!"

    saved_params = load_checkpoint(
        filename,
        model=model,
        model_avg=model_avg,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    keys = [
        "best_train_epoch",
        "best_valid_epoch",
        "best_valid_ter_epoch",
        "best_valid_probe_per_epoch",
        "batch_idx_train",
        "best_train_loss",
        "best_valid_loss",
        "best_valid_ter",
        "best_valid_probe_per",
    ]
    for k in keys:
        params[k] = saved_params.get(k, params[k])

    if "best_valid_ter" not in saved_params:
        metrics_path = Path(params.exp_dir) / "valid_metrics.jsonl"
        if metrics_path.is_file():
            history = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            history = [row for row in history if "token_error_rate" in row]
            if history:
                best = min(history, key=lambda row: row["token_error_rate"])
                params.best_valid_ter = best["token_error_rate"]
                params.best_valid_ter_epoch = best["epoch"]
    if "best_valid_probe_per" not in saved_params:
        metrics_path = Path(params.exp_dir) / "valid_metrics.jsonl"
        if metrics_path.is_file():
            history = [
                json.loads(line) for line in metrics_path.read_text().splitlines()
            ]
            history = [row for row in history if "probe_phone_error_rate" in row]
            if history:
                best = min(
                    history, key=lambda row: row["probe_phone_error_rate"]
                )
                params.best_valid_probe_per = best["probe_phone_error_rate"]
                params.best_valid_probe_per_epoch = best["epoch"]

    if params.start_batch > 0:
        if "cur_epoch" in saved_params:
            params["start_epoch"] = saved_params["cur_epoch"]

    return saved_params


def load_init_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    module_prefixes: str = "",
    strict: bool = False,
) -> None:
    """Load compatible parameters without optimizer or scheduler state."""
    logging.info("Initializing model from %s", checkpoint_path)
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    source = checkpoint.get("model", checkpoint)
    if not isinstance(source, dict):
        raise TypeError(f"Unsupported initialization checkpoint: {type(source)}")
    if source and next(iter(source)).startswith("module."):
        source = {key.removeprefix("module."): value for key, value in source.items()}

    # A subphonetic S3 head has three rows for every non-blank phone/token.
    # When initializing it from a phone-level checkpoint, replicate each
    # source row into S0/S1/S2 while keeping blank at ID 0.
    target = model.state_dict()
    for key in ("ctc_output.1.weight", "ctc_output.1.bias"):
        if key not in source or key not in target:
            continue
        source_tensor = source[key]
        target_tensor = target[key]
        if (
            source_tensor.shape[0] > 1
            and target_tensor.shape[0] == 1 + 3 * (source_tensor.shape[0] - 1)
            and source_tensor.shape[1:] == target_tensor.shape[1:]
        ):
            expanded = target_tensor.new_empty(target_tensor.shape)
            expanded[0] = source_tensor[0]
            expanded[1:] = source_tensor[1:].repeat_interleave(3, dim=0)
            source[key] = expanded
            logging.info(
                "Expanded %s from %s phone rows to %s S0/S1/S2 rows",
                key,
                source_tensor.shape[0],
                target_tensor.shape[0],
            )

    prefixes = tuple(
        prefix.strip() for prefix in module_prefixes.split(",") if prefix.strip()
    )
    selected = {
        key: value
        for key, value in source.items()
        if not prefixes or key.startswith(prefixes)
    }
    compatible = {
        key: value
        for key, value in selected.items()
        if key in target and target[key].shape == value.shape
    }
    unexpected = sorted(set(selected) - set(target))
    mismatched = sorted(
        key
        for key in selected.keys() & target.keys()
        if selected[key].shape != target[key].shape
    )
    expected = {
        key for key in target if not prefixes or key.startswith(prefixes)
    }
    missing = sorted(expected - set(compatible))
    if strict and (unexpected or mismatched or missing):
        raise RuntimeError(
            "Strict initialization failed: "
            f"missing={missing}, unexpected={unexpected}, mismatched={mismatched}"
        )
    if not compatible:
        raise RuntimeError("Initialization checkpoint has no compatible parameters")

    model.load_state_dict(compatible, strict=False)
    logging.info(
        "Initialized %s/%s selected tensors; missing=%s unexpected=%s "
        "shape_mismatch=%s",
        len(compatible),
        len(selected),
        missing,
        unexpected,
        mismatched,
    )


def save_checkpoint(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    model_avg: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRSchedulerType] = None,
    sampler: Optional[CutSampler] = None,
    scaler: Optional[GradScaler] = None,
    rank: int = 0,
) -> None:
    """Save model, optimizer, scheduler and training stats to file.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The training model.
      model_avg:
        The stored model averaged from the start of training.
      optimizer:
        The optimizer used in the training.
      sampler:
       The sampler for the training dataset.
      scaler:
        The scaler used for mix precision training.
    """
    if rank != 0:
        return
    filename = params.exp_dir / f"epoch-{params.cur_epoch}.pt"
    save_checkpoint_impl(
        filename=filename,
        model=model,
        model_avg=model_avg,
        params=params,
        optimizer=optimizer,
        scheduler=scheduler,
        sampler=None,
        scaler=scaler,
        rank=rank,
    )

    if params.best_train_epoch == params.cur_epoch:
        best_train_filename = params.exp_dir / "best-train-loss.pt"
        copyfile(src=filename, dst=best_train_filename)

    if params.best_valid_epoch == params.cur_epoch:
        best_valid_filename = params.exp_dir / "best-valid-loss.pt"
        copyfile(src=filename, dst=best_valid_filename)
    if params.best_valid_ter_epoch == params.cur_epoch:
        best_ter_filename = params.exp_dir / "best-valid-ter.pt"
        copyfile(src=filename, dst=best_ter_filename)
    if params.best_valid_probe_per_epoch == params.cur_epoch:
        best_probe_filename = params.exp_dir / "best-valid-probe-per.pt"
        copyfile(src=filename, dst=best_probe_filename)


diacritic_pattern = re.compile(r'[ʰʲʷʼː˞ˠˤ̥̃̚	̴̩̪	̺]')

def remove_diacritics(ipa_transcription):
    cleaned_transcription = re.sub(diacritic_pattern, '', ipa_transcription)
    return cleaned_transcription

def compute_loss(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    sp: spm.SentencePieceProcessor,
    batch: dict,
    is_training: bool,
    spec_augment: Optional[SpecAugment] = None,
    unsupervised: bool = False
) -> Tuple[Tensor, MetricsTracker]:
    """
    Compute loss given the model and its inputs.

    Args:
      params:
        Parameters for training. See :func:`get_params`.
      model:
        The model for training. It is an instance of Zipformer in our case.
      batch:
        A batch of data. See `lhotse.dataset.K2SpeechRecognitionDataset()`
        for the content in it.
      is_training:
        True for training. False for validation. When it is True, this
        function enables autograd during computation; when it is False, it
        disables autograd.
      warmup: a floating point value which increases throughout training;
        values >= 1.0 are fully warmed up and have all modules present.
    """
    device = model.device if isinstance(model, DDP) else next(model.parameters()).device
    feature = batch["inputs"]
    # at entry, feature is (N, T, C)
    assert feature.ndim == 3
    feature = feature.to(device)

    supervisions = batch["supervisions"]
    feature_lens = supervisions["num_frames"].to(device)

    batch_idx_train = params.batch_idx_train
    warm_step = params.warm_step

    texts = batch["supervisions"]["text"]
    if params.remove_diacritics:
        texts = [remove_diacritics(t) for t in texts]
    if params.target_mode == "panphon_base_diacritic_multilabel":
        encoded, diacritic_rows = sp.encode_with_diacritics(texts)
        y = k2.RaggedTensor(encoded)
        diacritic_targets = nn.utils.rnn.pad_sequence(
            [
                torch.tensor(row, dtype=torch.float32)
                for row in diacritic_rows
            ],
            batch_first=True,
            padding_value=0.0,
        )
    else:
        y = k2.RaggedTensor(sp.encode(texts, out_type=int))
        diacritic_targets = None

    use_ctc = params.use_ctc
    use_cr_ctc = params.use_cr_ctc
    use_spec_aug = use_cr_ctc and is_training
    if use_spec_aug:
        supervision_intervals = batch["supervisions"]
        supervision_segments = torch.stack(
            [
                supervision_intervals["sequence_idx"],
                supervision_intervals["start_frame"],
                supervision_intervals["num_frames"],
            ],
            dim=1,
        )  # shape: (S, 3)
    else:
        supervision_segments = None

        
    with torch.set_grad_enabled(is_training):
        (
            simple_loss,
            pruned_loss,
            ctc_loss,
            attention_decoder_loss,
            cr_loss,
            intermediate_ottc_loss,
            diacritic_loss,
        ) = model(
            x=feature,
            x_lens=feature_lens,
            y=y,
            prune_range=params.prune_range,
            am_scale=params.am_scale,
            lm_scale=params.lm_scale,
            use_cr_ctc=use_cr_ctc,
            use_spec_aug=use_spec_aug,
            spec_augment=spec_augment,
            supervision_segments=supervision_segments,
            time_warp_factor=params.spec_aug_time_warp_factor,
            diacritic_targets=diacritic_targets,
        )

        loss = 0.0
        objective_frames = (
            feature_lens // params.subsampling_factor
        ).sum().clamp_min(1)
        objective_utterances = max(feature.size(0), 1)
        normalize_ctc_ottc = getattr(
            params, "normalize_ctc_ottc_losses", False
        )
        ctc_objective = (
            ctc_loss / objective_frames if normalize_ctc_ottc else ctc_loss
        )
        intermediate_ottc_objective = (
            intermediate_ottc_loss / objective_utterances
            if normalize_ctc_ottc
            else intermediate_ottc_loss
        )
        diacritic_objective = (
            diacritic_loss / objective_utterances
            if normalize_ctc_ottc and diacritic_targets is not None
            else diacritic_loss
        )
        cr_objective = (
            cr_loss / objective_frames
            if use_cr_ctc and normalize_ctc_ottc
            else cr_loss
        )

        if params.use_transducer:
            s = params.simple_loss_scale
            # take down the scale on the simple loss from 1.0 at the start
            # to params.simple_loss scale by warm_step.
            simple_loss_scale = (
                s
                if batch_idx_train >= warm_step
                else 1.0 - (batch_idx_train / warm_step) * (1.0 - s)
            )
            pruned_loss_scale = (
                1.0
                if batch_idx_train >= warm_step
                else 0.1 + 0.9 * (batch_idx_train / warm_step)
            )
            loss += simple_loss_scale * simple_loss + pruned_loss_scale * pruned_loss

        if use_ctc:
            loss += params.ctc_loss_scale * ctc_objective
            if use_cr_ctc:
                loss += params.cr_loss_scale * cr_objective
        if params.intermediate_ottc_position != "none":
            loss += (
                params.intermediate_ottc_loss_scale
                * intermediate_ottc_objective
            )
        if diacritic_targets is not None:
            loss += params.diacritic_loss_scale * diacritic_objective

        if params.use_attention_decoder:
            loss += params.attention_decoder_loss_scale * attention_decoder_loss

        if unsupervised:
            loss = params.unsup_cr_ctc_loss_scale*loss

    assert loss.requires_grad == is_training

    info = MetricsTracker()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info["frames"] = (feature_lens // params.subsampling_factor).sum().item()

    # MetricsTracker reports values divided by "frames". In normalized mode,
    # store objective-valued metrics times frames so that its display remains
    # the scalar objective that was actually optimized.
    metric_scale = info["frames"] if normalize_ctc_ottc else 1.0
    info["loss"] = loss.detach().cpu().item() * metric_scale
    info["utterances"] = feature.size(0)
    if params.use_transducer:
        info["simple_loss"] = simple_loss.detach().cpu().item()
        info["pruned_loss"] = pruned_loss.detach().cpu().item()
    
    if unsupervised:
        if use_ctc:
            info["unsup_ctc_loss"] = ctc_loss.detach().cpu().item()
            if use_cr_ctc:
                info["unsup_cr_loss"] = cr_loss.detach().cpu().item()
    else:
        if use_ctc:
            ctc_loss_value = ctc_loss.detach().cpu().item()
            ctc_objective_value = ctc_objective.detach().cpu().item()
            info["ctc_loss"] = ctc_loss_value
            info["ctc_objective"] = ctc_objective_value * metric_scale
            info["weighted_ctc_loss"] = (
                params.ctc_loss_scale * ctc_objective_value * metric_scale
            )
            if params.ctc_loss_type == "subphonetic_ottc":
                raw_model = model.module if isinstance(model, DDP) else model
                if hasattr(raw_model, "last_subphonetic_ottc_loss"):
                    info["sp_ottc_loss"] = (
                        raw_model.last_subphonetic_ottc_loss.cpu().item()
                    )
                if hasattr(raw_model, "last_topology_forward_loss"):
                    topology_value = (
                        raw_model.last_topology_forward_loss.cpu().item()
                    )
                    info["topology_forward_loss"] = topology_value
                    info["weighted_topology_forward_loss"] = (
                        params.topology_forward_scale * topology_value
                    )
            if use_cr_ctc:
                cr_loss_value = cr_loss.detach().cpu().item()
                cr_objective_value = cr_objective.detach().cpu().item()
                info["cr_loss"] = cr_loss_value
                info["cr_objective"] = cr_objective_value * metric_scale
                info["weighted_cr_loss"] = (
                    params.cr_loss_scale * cr_objective_value * metric_scale
                )
        if params.intermediate_ottc_position != "none":
            probe_loss_value = intermediate_ottc_loss.detach().cpu().item()
            probe_objective_value = (
                intermediate_ottc_objective.detach().cpu().item()
            )
            info["probe_ottc_loss"] = probe_loss_value
            info["probe_ottc_objective"] = (
                probe_objective_value * metric_scale
            )
            info["weighted_probe_ottc_loss"] = (
                params.intermediate_ottc_loss_scale
                * probe_objective_value
                * metric_scale
            )
        if diacritic_targets is not None:
            diacritic_loss_value = diacritic_loss.detach().cpu().item()
            diacritic_objective_value = (
                diacritic_objective.detach().cpu().item()
            )
            info["diacritic_loss"] = diacritic_loss_value
            info["diacritic_objective"] = (
                diacritic_objective_value * metric_scale
            )
            info["weighted_diacritic_loss"] = (
                params.diacritic_loss_scale
                * diacritic_objective_value
                * metric_scale
            )
                
    if params.use_attention_decoder:
        info["attn_decoder_loss"] = attention_decoder_loss.detach().cpu().item()

    return loss, info


def _edit_counts(ref, hyp) -> Counter:
    rows, cols = len(ref) + 1, len(hyp) + 1
    dp = [[0] * cols for _ in range(rows)]
    back = [[None] * cols for _ in range(rows)]
    for i in range(1, rows):
        dp[i][0], back[i][0] = i, "D"
    for j in range(1, cols):
        dp[0][j], back[0][j] = j, "I"
    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j], back[i][j] = dp[i - 1][j - 1], "C"
                continue
            choices = (
                (dp[i - 1][j - 1] + 1, "S"),
                (dp[i - 1][j] + 1, "D"),
                (dp[i][j - 1] + 1, "I"),
            )
            dp[i][j], back[i][j] = min(choices, key=lambda item: item[0])
    counts = Counter()
    i, j = len(ref), len(hyp)
    while i or j:
        op = back[i][j]
        counts[op] += 1
        if op in ("C", "S"):
            i -= 1
            j -= 1
        elif op == "D":
            i -= 1
        else:
            j -= 1
    return counts


def compute_validation_loss(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    sp: spm.SentencePieceProcessor,
    valid_dl: torch.utils.data.DataLoader,
    world_size: int = 1,
) -> Tuple[MetricsTracker, Dict[str, float]]:
    """Run the validation process."""
    model.eval()

    tot_loss = MetricsTracker()
    token_errors = 0
    ref_tokens = 0
    exact_utterances = 0
    utterances = 0
    substitutions = 0
    deletions = 0
    insertions = 0
    hyp_tokens = 0
    blank_frames = 0
    decoded_frames = 0
    pfer_cost = 0.0
    pfer_ref_segments = 0
    pfer_utterances = 0
    pfer_skipped = 0
    probe_enabled = params.intermediate_ottc_position != "none"
    probe_token_errors = 0
    probe_ref_tokens = 0
    probe_exact_utterances = 0
    probe_utterances = 0
    probe_substitutions = 0
    probe_deletions = 0
    probe_insertions = 0
    probe_hyp_tokens = 0
    probe_blank_frames = 0
    probe_decoded_frames = 0

    prediction_stream = None
    prediction_rank_path = None
    if params.valid_decode and params.valid_save_predictions:
        prediction_dir = Path(params.exp_dir) / "valid_predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        prediction_rank_path = prediction_dir / (
            f"epoch-{params.cur_epoch:04d}.rank-{params.rank}.jsonl"
        )
        prediction_stream = prediction_rank_path.open("w", encoding="utf-8")

    panphon_distance = None
    panphon_feature_table = None
    if params.valid_decode:
        panphon_site = os.environ.get("PANPHON_SITE_PACKAGES", "")
        if panphon_site and panphon_site not in sys.path:
            sys.path.append(panphon_site)
        try:
            import panphon
            import panphon.distance

            panphon_distance = panphon.distance.Distance()
            panphon_feature_table = panphon.FeatureTable()
        except ImportError as exc:
            raise RuntimeError(
                "Validation PFER requires PanPhon. Set PANPHON_SITE_PACKAGES "
                "to a site-packages directory containing panphon."
            ) from exc

    valid_iter = tqdm(
        valid_dl,
        desc=f"Epoch {params.cur_epoch}/{params.num_epochs} valid",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
        disable=not params.show_progress or params.rank != 0,
    )
    for batch_idx, batch in enumerate(valid_iter):
        with torch.autocast(
            enabled=params.use_fp16,
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            loss, loss_info = compute_loss(
                params=params,
                model=model,
                sp=sp,
                batch=batch,
                is_training=False,
            )
        assert loss.requires_grad is False
        tot_loss = tot_loss + loss_info
        if params.valid_decode:
            raw_model = model.module if isinstance(model, DDP) else model
            feature = batch["inputs"].to(next(raw_model.parameters()).device)
            feature_lens = batch["supervisions"]["num_frames"].to(feature.device)
            with torch.autocast(
                enabled=params.use_fp16,
                device_type="cuda",
                dtype=torch.bfloat16,
            ):
                if probe_enabled:
                    (
                        encoder_out,
                        encoder_out_lens,
                        intermediate,
                        intermediate_lens,
                    ) = raw_model.forward_encoder_with_intermediate(
                        feature, feature_lens
                    )
                    probe_output = raw_model.intermediate_ottc_log_probs(
                        intermediate
                    )
                    probe_hypotheses = ctc_greedy_search(
                        probe_output,
                        intermediate_lens,
                        blank_id=params.blank_id,
                    )
                    probe_best_tokens = probe_output.argmax(dim=-1)
                    for token_row, length in zip(
                        probe_best_tokens, intermediate_lens
                    ):
                        valid_tokens = token_row[: int(length)]
                        probe_blank_frames += (
                            valid_tokens == params.blank_id
                        ).sum().item()
                        probe_decoded_frames += int(length)
                else:
                    encoder_out, encoder_out_lens = raw_model.forward_encoder(
                        feature, feature_lens
                    )
                    probe_hypotheses = [None] * feature.size(0)
                ctc_output = raw_model.ctc_output(encoder_out)
            best_tokens = ctc_output.argmax(dim=-1)
            if params.ctc_loss_type == "subphonetic_ottc":
                decode_fn = (
                    s3t2_star_star_greedy_complete
                    if params.subphonetic_decode
                    == "s3t2_star_star_greedy_complete"
                    else s3t2_greedy_complete
                )
                hypotheses = decode_fn(
                    best_tokens, encoder_out_lens, num_states=3,
                    blank_id=params.blank_id
                )
            else:
                hypotheses = ctc_greedy_search(
                    ctc_output, encoder_out_lens, blank_id=params.blank_id
                )
            for token_row, length in zip(best_tokens, encoder_out_lens):
                valid_tokens = token_row[: int(length)]
                blank_frames += (valid_tokens == params.blank_id).sum().item()
                decoded_frames += int(length)
            references = sp.encode(
                batch["supervisions"]["text"], out_type=int
            )
            cuts = batch["supervisions"].get("cut", [])
            cut_ids = [
                getattr(cut, "id", f"batch{batch_idx}-utt{i}")
                for i, cut in enumerate(cuts)
            ]
            if not cut_ids:
                cut_ids = [
                    f"batch{batch_idx}-utt{i}" for i in range(len(references))
                ]
            for cut_id, reference, hypothesis, probe_hypothesis in zip(
                cut_ids, references, hypotheses, probe_hypotheses
            ):
                counts = _edit_counts(reference, hypothesis)
                errors = counts["S"] + counts["D"] + counts["I"]
                token_errors += errors
                ref_tokens += len(reference)
                hyp_tokens += len(hypothesis)
                substitutions += counts["S"]
                deletions += counts["D"]
                insertions += counts["I"]
                exact_utterances += int(errors == 0)
                utterances += 1
                if probe_hypothesis is not None:
                    probe_counts = _edit_counts(reference, probe_hypothesis)
                    probe_errors = (
                        probe_counts["S"]
                        + probe_counts["D"]
                        + probe_counts["I"]
                    )
                    probe_token_errors += probe_errors
                    probe_ref_tokens += len(reference)
                    probe_hyp_tokens += len(probe_hypothesis)
                    probe_substitutions += probe_counts["S"]
                    probe_deletions += probe_counts["D"]
                    probe_insertions += probe_counts["I"]
                    probe_exact_utterances += int(probe_errors == 0)
                    probe_utterances += 1
                try:
                    ref_ipa = sp.decode(reference)
                    hyp_ipa = sp.decode(hypothesis)
                    ref_segments = panphon_feature_table.ipa_segs(ref_ipa)
                    if ref_segments:
                        pfer_cost += float(
                            panphon_distance.feature_edit_distance(
                                hyp_ipa, ref_ipa
                            )
                        )
                        pfer_ref_segments += len(ref_segments)
                        pfer_utterances += 1
                    else:
                        pfer_skipped += 1
                except Exception as exc:
                    pfer_skipped += 1
                    if pfer_skipped <= 3:
                        logging.warning(
                            "Skipping PFER for one validation utterance: %s",
                            exc,
                        )
                if prediction_stream is not None:
                    row = {
                        "cut_id": cut_id,
                        "reference_ids": list(reference),
                        "reference": sp.decode(reference),
                        "final_ctc": {
                            "hypothesis_ids": list(hypothesis),
                            "hypothesis": sp.decode(hypothesis),
                            "substitutions": counts["S"],
                            "deletions": counts["D"],
                            "insertions": counts["I"],
                        },
                    }
                    if probe_hypothesis is not None:
                        row["probe_ottc"] = {
                            "position": params.intermediate_ottc_position,
                            "hypothesis_ids": list(probe_hypothesis),
                            "hypothesis": sp.decode(probe_hypothesis),
                            "substitutions": probe_counts["S"],
                            "deletions": probe_counts["D"],
                            "insertions": probe_counts["I"],
                        }
                    prediction_stream.write(json.dumps(row) + "\n")
        valid_iter.set_postfix(
            loss=f'{tot_loss["loss"] / max(tot_loss["frames"], 1):.5f}',
            ter=(
                f'{100.0 * token_errors / max(ref_tokens, 1):.2f}%'
                if params.valid_decode
                else "off"
            ),
            blank=(
                f'{100.0 * blank_frames / max(decoded_frames, 1):.1f}%'
                if params.valid_decode
                else "off"
            ),
        )

    if prediction_stream is not None:
        prediction_stream.close()

    if world_size > 1:
        tot_loss.reduce(loss.device)
        decode_counts = torch.tensor(
            [token_errors, ref_tokens, exact_utterances, utterances,
             substitutions, deletions, insertions, hyp_tokens,
             blank_frames, decoded_frames],
            dtype=torch.long,
            device=loss.device,
        )
        torch.distributed.all_reduce(decode_counts)
        (token_errors, ref_tokens, exact_utterances, utterances,
         substitutions, deletions, insertions, hyp_tokens,
         blank_frames, decoded_frames) = decode_counts.tolist()
        pfer_stats = torch.tensor(
            [pfer_cost, pfer_ref_segments, pfer_utterances, pfer_skipped],
            dtype=torch.float64,
            device=loss.device,
        )
        torch.distributed.all_reduce(pfer_stats)
        (
            pfer_cost,
            pfer_ref_segments,
            pfer_utterances,
            pfer_skipped,
        ) = pfer_stats.tolist()
        probe_counts_tensor = torch.tensor(
            [
                probe_token_errors,
                probe_ref_tokens,
                probe_exact_utterances,
                probe_utterances,
                probe_substitutions,
                probe_deletions,
                probe_insertions,
                probe_hyp_tokens,
                probe_blank_frames,
                probe_decoded_frames,
            ],
            dtype=torch.long,
            device=loss.device,
        )
        torch.distributed.all_reduce(probe_counts_tensor)
        (
            probe_token_errors,
            probe_ref_tokens,
            probe_exact_utterances,
            probe_utterances,
            probe_substitutions,
            probe_deletions,
            probe_insertions,
            probe_hyp_tokens,
            probe_blank_frames,
            probe_decoded_frames,
        ) = probe_counts_tensor.tolist()

    if params.valid_decode and params.valid_save_predictions:
        if world_size > 1:
            torch.distributed.barrier()
        if params.rank == 0:
            prediction_dir = Path(params.exp_dir) / "valid_predictions"
            merged_path = prediction_dir / f"epoch-{params.cur_epoch:04d}.jsonl"
            tsv_path = prediction_dir / f"epoch-{params.cur_epoch:04d}.tsv"
            with merged_path.open("w", encoding="utf-8") as merged, tsv_path.open(
                "w", encoding="utf-8"
            ) as tsv:
                tsv.write(
                    "cut_id\treference\tfinal_ctc_hyp\tprobe_ottc_hyp\n"
                )
                for rank_idx in range(world_size):
                    rank_path = prediction_dir / (
                        f"epoch-{params.cur_epoch:04d}.rank-{rank_idx}.jsonl"
                    )
                    if not rank_path.is_file():
                        raise FileNotFoundError(rank_path)
                    with rank_path.open(encoding="utf-8") as rank_stream:
                        for line in rank_stream:
                            merged.write(line)
                            row = json.loads(line)
                            probe_hyp = row.get("probe_ottc", {}).get(
                                "hypothesis", ""
                            )
                            values = (
                                str(row["cut_id"]),
                                str(row["reference"]),
                                str(row["final_ctc"]["hypothesis"]),
                                str(probe_hyp),
                            )
                            tsv.write(
                                "\t".join(
                                    value.replace("\t", " ").replace("\n", " ")
                                    for value in values
                                )
                                + "\n"
                            )
        if world_size > 1:
            torch.distributed.barrier()

    loss_value = tot_loss["loss"] / tot_loss["frames"]
    if loss_value < params.best_valid_loss:
        params.best_valid_epoch = params.cur_epoch
        params.best_valid_loss = loss_value

    decode_metrics = {
        "phone_error_rate": 100.0 * token_errors / max(ref_tokens, 1),
        "token_error_rate": 100.0 * token_errors / max(ref_tokens, 1),
        "exact_match_rate": 100.0 * exact_utterances / max(utterances, 1),
        "token_errors": token_errors,
        "ref_tokens": ref_tokens,
        "utterances": utterances,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "hyp_tokens": hyp_tokens,
        "substitution_rate": 100.0 * substitutions / max(ref_tokens, 1),
        "deletion_rate": 100.0 * deletions / max(ref_tokens, 1),
        "insertion_rate": 100.0 * insertions / max(ref_tokens, 1),
        "hyp_ref_length_ratio": hyp_tokens / max(ref_tokens, 1),
        "blank_frame_rate": 100.0 * blank_frames / max(decoded_frames, 1),
        "phone_correct_rate": 100.0
        * (ref_tokens - substitutions - deletions)
        / max(ref_tokens, 1),
        "phone_accuracy": 100.0
        * (ref_tokens - substitutions - deletions - insertions)
        / max(ref_tokens, 1),
        "pfer": 100.0 * pfer_cost / max(pfer_ref_segments, 1),
        "pfer_cost": pfer_cost,
        "pfer_ref_segments": int(pfer_ref_segments),
        "pfer_utterances": int(pfer_utterances),
        "pfer_skipped": int(pfer_skipped),
    }
    if probe_enabled:
        decode_metrics.update(
            {
                "probe_phone_error_rate": 100.0
                * probe_token_errors
                / max(probe_ref_tokens, 1),
                "probe_phone_correct_rate": 100.0
                * (
                    probe_ref_tokens
                    - probe_substitutions
                    - probe_deletions
                )
                / max(probe_ref_tokens, 1),
                "probe_phone_accuracy": 100.0
                * (
                    probe_ref_tokens
                    - probe_substitutions
                    - probe_deletions
                    - probe_insertions
                )
                / max(probe_ref_tokens, 1),
                "probe_exact_match_rate": 100.0
                * probe_exact_utterances
                / max(probe_utterances, 1),
                "probe_token_errors": probe_token_errors,
                "probe_ref_tokens": probe_ref_tokens,
                "probe_utterances": probe_utterances,
                "probe_substitutions": probe_substitutions,
                "probe_deletions": probe_deletions,
                "probe_insertions": probe_insertions,
                "probe_hyp_tokens": probe_hyp_tokens,
                "probe_substitution_rate": 100.0
                * probe_substitutions
                / max(probe_ref_tokens, 1),
                "probe_deletion_rate": 100.0
                * probe_deletions
                / max(probe_ref_tokens, 1),
                "probe_insertion_rate": 100.0
                * probe_insertions
                / max(probe_ref_tokens, 1),
                "probe_hyp_ref_length_ratio": probe_hyp_tokens
                / max(probe_ref_tokens, 1),
                "probe_blank_frame_rate": 100.0
                * probe_blank_frames
                / max(probe_decoded_frames, 1),
            }
        )
    if params.valid_decode and decode_metrics["token_error_rate"] < params.best_valid_ter:
        params.best_valid_ter = decode_metrics["token_error_rate"]
        params.best_valid_ter_epoch = params.cur_epoch
    if (
        params.valid_decode
        and probe_enabled
        and decode_metrics["probe_phone_error_rate"]
        < params.best_valid_probe_per
    ):
        params.best_valid_probe_per = decode_metrics["probe_phone_error_rate"]
        params.best_valid_probe_per_epoch = params.cur_epoch
    if params.rank == 0:
        history_metrics = decode_metrics if params.valid_decode else {}
        history_row = {
            "epoch": params.cur_epoch,
            "global_batch": params.batch_idx_train,
            "target_mode": params.target_mode,
            "target_vocab_size": params.vocab_size,
            "valid_loss": loss_value,
            "valid_ctc_loss_per_utterance": (
                tot_loss["ctc_loss"] / max(tot_loss["utterances"], 1)
            ),
            "valid_ctc_objective": (
                tot_loss["ctc_objective"] / max(tot_loss["frames"], 1)
            ),
            "valid_probe_ottc_loss_per_utterance": (
                tot_loss["probe_ottc_loss"]
                / max(tot_loss["utterances"], 1)
                if probe_enabled
                else None
            ),
            "valid_probe_ottc_objective": (
                tot_loss["probe_ottc_objective"]
                / max(tot_loss["frames"], 1)
                if probe_enabled
                else None
            ),
            "valid_diacritic_loss_per_utterance": (
                tot_loss["diacritic_loss"]
                / max(tot_loss["utterances"], 1)
                if params.diacritic_head_num_labels > 0
                else None
            ),
            "valid_diacritic_objective": (
                tot_loss["diacritic_objective"]
                / max(tot_loss["frames"], 1)
                if params.diacritic_head_num_labels > 0
                else None
            ),
            **history_metrics,
        }
        with (Path(params.exp_dir) / "valid_metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(history_row) + "\n")
        if params.valid_decode:
            with (Path(params.exp_dir) / "per.txt").open("a") as stream:
                stream.write(
                    f"epoch {params.cur_epoch:04d} "
                    f"%PER {decode_metrics['phone_error_rate']:.2f} "
                    f"[ {decode_metrics['token_errors']} / "
                    f"{decode_metrics['ref_tokens']}, "
                    f"{decode_metrics['insertions']} ins, "
                    f"{decode_metrics['deletions']} del, "
                    f"{decode_metrics['substitutions']} sub ] "
                    f"%PFER {decode_metrics['pfer']:.2f} "
                    f"[ {decode_metrics['pfer_cost']:.2f} / "
                    f"{decode_metrics['pfer_ref_segments']} segments ] "
                    f"loss {loss_value:.6f} "
                    f"exact {decode_metrics['exact_match_rate']:.2f}%\n"
                )
                if probe_enabled:
                    stream.write(
                        f"epoch {params.cur_epoch:04d} PROBE "
                        f"position={params.intermediate_ottc_position} "
                        f"%PER {decode_metrics['probe_phone_error_rate']:.2f} "
                        f"%Corr {decode_metrics['probe_phone_correct_rate']:.2f} "
                        f"%Acc {decode_metrics['probe_phone_accuracy']:.2f} "
                        f"[ {decode_metrics['probe_token_errors']} / "
                        f"{decode_metrics['probe_ref_tokens']}, "
                        f"{decode_metrics['probe_insertions']} ins, "
                        f"{decode_metrics['probe_deletions']} del, "
                        f"{decode_metrics['probe_substitutions']} sub ] "
                        f"len_ratio "
                        f"{decode_metrics['probe_hyp_ref_length_ratio']:.3f}\n"
                    )
    return tot_loss, decode_metrics


def train_one_epoch(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    optimizer: torch.optim.Optimizer,
    scheduler: LRSchedulerType,
    sp: spm.SentencePieceProcessor,
    train_dl: torch.utils.data.DataLoader,
    valid_dl: torch.utils.data.DataLoader,
    scaler: GradScaler,
    spec_augment: Optional[SpecAugment] = None,
    model_avg: Optional[nn.Module] = None,
    world_size: int = 1,
    rank: int = 0,
) -> None:
    """Train the model for one epoch.

    The training loss from the mean of all frames is saved in
    `params.train_loss`. It runs the validation process every
    `params.valid_interval` batches.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The model for training.
      optimizer:
        The optimizer we are using.
      scheduler:
        The learning rate scheduler, we call step() every step.
      train_dl:
        Dataloader for the training dataset.
      valid_dl:
        Dataloader for the validation dataset.
      scaler:
        The scaler used for mix precision training.
      model_avg:
        The stored model averaged from the start of training.
      world_size:
        Number of nodes in DDP training. If it is 1, DDP is disabled.
      rank:
        The rank of the node in DDP training. If no DDP is used, it should
        be set to 0.
    """
    model.train()

    tot_loss = MetricsTracker()

    saved_bad_model = False

    def save_bad_model(suffix: str = ""):
        save_checkpoint_impl(
            filename=params.exp_dir / f"bad-model{suffix}-{rank}.pt",
            model=model,
            model_avg=model_avg,
            params=params,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=None,
            scaler=scaler,
            rank=0,
        )

    def synchronized_train_batches():
        """Stop every DDP rank when the first rank exhausts its SHAR stream."""
        iterator = iter(train_dl)
        while True:
            try:
                batch = next(iterator)
                has_batch = 1
            except StopIteration:
                batch = None
                has_batch = 0

            if world_size > 1:
                availability = torch.tensor(
                    has_batch,
                    dtype=torch.int32,
                    device=next(model.parameters()).device,
                )
                torch.distributed.all_reduce(
                    availability, op=torch.distributed.ReduceOp.MIN
                )
                if availability.item() == 0:
                    if has_batch:
                        logging.info(
                            "Dropping the local tail batch so all DDP ranks end "
                            "epoch %s together.",
                            params.cur_epoch,
                        )
                    break
            elif not has_batch:
                break

            yield batch

    train_iter = tqdm(
        synchronized_train_batches(),
        total=params.epoch_batches_hint or None,
        desc=f"Epoch {params.cur_epoch}/{params.num_epochs} train",
        unit="batch",
        dynamic_ncols=True,
        disable=not params.show_progress or rank != 0,
    )
    previous_step_end = time.perf_counter()
    for batch_idx, batch in enumerate(train_iter):
        step_start = time.perf_counter()
        data_wait_s = step_start - previous_step_end
        if params.max_train_batches > 0 and batch_idx >= params.max_train_batches:
            break
        if batch_idx % 10 == 0:
            set_batch_count(model, get_adjusted_batch_count(params))

        params.batch_idx_train += 1
        batch_size = len(batch["supervisions"]["text"])
        seq_len = max(batch["supervisions"]["num_frames"])

        try:
            with torch.autocast(enabled=params.use_fp16,device_type="cuda",dtype=torch.bfloat16):
                loss, loss_info = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                    spec_augment=spec_augment,
                )
            local_loss_finite = torch.isfinite(loss)
            global_loss_finite = local_loss_finite.to(dtype=torch.int32)
            if world_size > 1:
                # Every rank must make the same control-flow decision before
                # backward. Otherwise ranks with a finite local loss enter the
                # DDP gradient all-reduce while a rank with an infinite loss
                # skips it, and the whole job deadlocks.
                torch.distributed.all_reduce(
                    global_loss_finite, op=torch.distributed.ReduceOp.MIN
                )
            if global_loss_finite.item() == 0:
                if local_loss_finite.item():
                    logging.warning(
                        "Skipping training step at epoch=%s batch=%s because "
                        "another DDP rank reported a non-finite loss.",
                        params.cur_epoch,
                        batch_idx,
                    )
                else:
                    logging.warning(
                        "Skipping non-finite training loss at epoch=%s batch=%s: %s",
                        params.cur_epoch,
                        batch_idx,
                        loss_info,
                    )
                optimizer.zero_grad()
                continue
            # summary stats
            tot_loss = (tot_loss * (1 - 1 / params.reset_interval)) + loss_info
            memory_gb = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if torch.cuda.is_available()
                else 0.0
            )
            train_iter.set_postfix(
                loss=f'{loss_info["loss"] / max(loss_info["frames"], 1):.5f}',
                avg=f'{tot_loss["loss"] / max(tot_loss["frames"], 1):.5f}',
                bs=batch_size,
                lr=f'{max(scheduler.get_last_lr()):.2e}',
                peak_gb=f'{memory_gb:.1f}',
            )

            # NOTE: We use reduction==sum and loss is computed over utterances
            # in the batch and there is no normalization to it so far.
            loss = loss / params.grad_accumulation
            loss.backward()
            grad_finite_flags = [
                (name, torch.isfinite(parameter.grad).all())
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            ]
            all_grads_finite = torch.stack(
                [flag for _, flag in grad_finite_flags]
            ).all()
            global_grads_finite = all_grads_finite.to(dtype=torch.int32)
            if world_size > 1:
                # Keep optimizer/scheduler state identical on every rank even
                # if a non-finite gradient is observed only locally.
                torch.distributed.all_reduce(
                    global_grads_finite, op=torch.distributed.ReduceOp.MIN
                )
            if global_grads_finite.item() == 0:
                nonfinite_grads = [
                    name for name, flag in grad_finite_flags if not flag
                ]
                if nonfinite_grads:
                    logging.warning(
                        "Skipping optimizer step with non-finite gradients at "
                        "epoch=%s batch=%s; affected=%d first=%s",
                        params.cur_epoch,
                        batch_idx,
                        len(nonfinite_grads),
                        nonfinite_grads[:8],
                    )
                else:
                    logging.warning(
                        "Skipping optimizer step at epoch=%s batch=%s because "
                        "another DDP rank reported non-finite gradients.",
                        params.cur_epoch,
                        batch_idx,
                    )
                optimizer.zero_grad()
                continue
            scheduler.step_batch(params.batch_idx_train)

            #scaler.step(optimizer)
            #scaler.update()
            if params.batch_idx_train % params.grad_accumulation == 0:
                optimizer.step()
                optimizer.zero_grad()
            
        except Exception:
            logging.exception("Caught exception while training a batch")
            display_and_save_batch(batch, params=params, sp=sp)
            try:
                save_bad_model()
            except Exception as checkpoint_error:
                logging.error(
                    "Could not save bad-model checkpoint after training failure: %s",
                    checkpoint_error,
                )
            raise

        if params.print_diagnostics and batch_idx == 5:
            return

        if (
            rank == 0
            and params.batch_idx_train > 0
            and params.batch_idx_train % params.average_period == 0
        ):
            update_averaged_model(
                params=params,
                model_cur=model,
                model_avg=model_avg,
            )

        if (
            params.batch_idx_train > 0
            and params.batch_idx_train % params.save_every_n == 0
        ):
            save_checkpoint_with_global_batch_idx(
                out_dir=params.exp_dir,
                global_batch_idx=params.batch_idx_train,
                model=model,
                model_avg=model_avg,
                params=params,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=None,
                scaler=scaler,
                rank=rank,
            )
            remove_checkpoints(
                out_dir=params.exp_dir,
                topk=params.keep_last_k,
                rank=rank,
            )
        if batch_idx % 100 == 0:
            logging.info("Cleaning cache to release memory.")
            torch.cuda.empty_cache()
        if batch_idx % 100 == 0 and params.use_fp16:
            # If the grad scale was less than 1, try increasing it.    The _growth_interval
            # of the grad scaler is configurable, but we can't configure it to have different
            # behavior depending on the current grad scale.
            cur_grad_scale = 40#scaler._scale.item()

            if cur_grad_scale < 8.0 or (cur_grad_scale < 32.0 and batch_idx % 400 == 0):
                scaler.update(cur_grad_scale * 2.0)
            if cur_grad_scale < 0.01:
                if not saved_bad_model:
                    save_bad_model(suffix="-first-warning")
                    saved_bad_model = True
                logging.warning(f"Grad scale is small: {cur_grad_scale}")
            if cur_grad_scale < 1.0e-05:
                save_bad_model()
                raise_grad_scale_is_too_small_error(cur_grad_scale)

        if batch_idx % params.log_interval == 0:
            step_s = time.perf_counter() - step_start
            cur_lr = max(scheduler.get_last_lr())
            cur_grad_scale = 40 #scaler._scale.item() if params.use_fp16 else 1.0
            objective_summary = ""
            if params.use_ctc:
                num_frames = max(loss_info["frames"], 1)
                objective_summary = (
                    f"ctc_objective="
                    f"{loss_info['ctc_objective'] / num_frames:.6f}, "
                )
            if params.intermediate_ottc_position != "none":
                num_utts = max(loss_info["utterances"], 1)
                objective_summary += (
                    f"ctc_raw_per_utt="
                    f"{loss_info['ctc_loss'] / num_utts:.6f}, "
                    f"probe_ottc_loss_per_utt="
                    f"{loss_info['probe_ottc_loss'] / num_utts:.6f}, "
                    f"probe_ottc_objective="
                    f"{loss_info['probe_ottc_objective'] / num_frames:.6f}, "
                )

            logging.info(
                f"Epoch {params.cur_epoch}, "
                f"batch {batch_idx}, loss[{loss_info}], "
                f"tot_loss[{tot_loss}], batch size: {batch_size}, "
                f"{objective_summary}"
                f"lr: {cur_lr:.2e}, "
                f"data_wait_s: {data_wait_s:.3f}, "
                f"step_s: {step_s:.3f}, "
            )

            if params.wandb and rank == 0:
                wandb_metrics = {
                    "train/learning_rate": cur_lr,
                    "train/batch_size": batch_size,
                    "train/data_wait_s": data_wait_s,
                    "train/step_s": step_s,
                    "train/peak_gpu_memory_gb": memory_gb,
                    "train/epoch": params.cur_epoch,
                }
                wandb_metrics.update(
                    {
                        f"train/current_{k}": v
                        for k, v in loss_info.norm_items()
                    }
                )
                wandb_metrics.update(
                    {
                        f"train_tot/{k}": v
                        for k, v in tot_loss.norm_items()
                    }
                )
                current_metrics = dict(loss_info.norm_items())
                smoothed_metrics = dict(tot_loss.norm_items())
                for source_name, dashboard_name in (
                    ("loss", "total_objective"),
                    ("ctc_objective", "ctc_objective"),
                    ("probe_ottc_objective", "ottc_objective"),
                    ("cr_objective", "cr_objective"),
                    ("weighted_ctc_loss", "weighted_ctc_objective"),
                    ("weighted_probe_ottc_loss", "weighted_ottc_objective"),
                    ("weighted_cr_loss", "weighted_cr_objective"),
                ):
                    if source_name in current_metrics:
                        wandb_metrics[
                            f"loss/current_{dashboard_name}"
                        ] = current_metrics[source_name]
                    if source_name in smoothed_metrics:
                        wandb_metrics[
                            f"loss/smoothed_{dashboard_name}"
                        ] = smoothed_metrics[source_name]
                if params.use_fp16:
                    wandb_metrics["train/grad_scale"] = cur_grad_scale
                wandb.log(wandb_metrics, step=params.batch_idx_train)
        previous_step_end = time.perf_counter()

        if (
            params.valid_every_epochs == 0
            and params.batch_idx_train % params.valid_interval == 0
            and not params.print_diagnostics
        ):
            logging.info("Computing validation loss")
            valid_info, valid_decode = compute_validation_loss(
                params=params,
                model=model.module if isinstance(model, DDP) else model,
                sp=sp,
                valid_dl=valid_dl,
                world_size=world_size,
            )
            model.train()
            logging.info(f"Epoch {params.cur_epoch}, validation: {valid_info}")
            if params.valid_decode:
                logging.info(
                    "EPOCH_SUMMARY epoch=%s dev_PER=%.2f%% PFER=%.2f%% S=%.2f%% D=%.2f%% "
                    "I=%.2f%% blank=%.2f%% len_ratio=%.3f exact=%.2f%% "
                    "best_PER=%.2f%%@epoch%s edits=%s ref_tokens=%s utts=%s",
                    params.cur_epoch,
                    valid_decode["token_error_rate"],
                    valid_decode["pfer"],
                    valid_decode["substitution_rate"],
                    valid_decode["deletion_rate"],
                    valid_decode["insertion_rate"],
                    valid_decode["blank_frame_rate"],
                    valid_decode["hyp_ref_length_ratio"],
                    valid_decode["exact_match_rate"],
                    params.best_valid_ter,
                    params.best_valid_ter_epoch,
                    valid_decode["token_errors"],
                    valid_decode["ref_tokens"],
                    valid_decode["utterances"],
                )
                if params.intermediate_ottc_position != "none":
                    logging.info(
                        "PROBE_SUMMARY epoch=%s position=%s probe_loss_per_utt=%.6f "
                        "PER=%.2f%% Corr=%.2f%% Acc=%.2f%% S=%.2f%% D=%.2f%% "
                        "I=%.2f%% blank=%.2f%% len_ratio=%.3f best_PER=%.2f%%@epoch%s",
                        params.cur_epoch,
                        params.intermediate_ottc_position,
                        valid_info["probe_ottc_loss"]
                        / max(valid_info["utterances"], 1),
                        valid_decode["probe_phone_error_rate"],
                        valid_decode["probe_phone_correct_rate"],
                        valid_decode["probe_phone_accuracy"],
                        valid_decode["probe_substitution_rate"],
                        valid_decode["probe_deletion_rate"],
                        valid_decode["probe_insertion_rate"],
                        valid_decode["probe_blank_frame_rate"],
                        valid_decode["probe_hyp_ref_length_ratio"],
                        params.best_valid_probe_per,
                        params.best_valid_probe_per_epoch,
                    )
            logging.info(
                f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
            )
            
            if params.wandb and rank == 0:
                for k,v in valid_info.norm_items():
                    wandb.log({f"valid/{k}":v}, params.batch_idx_train)
                if params.valid_decode:
                    wandb.log(
                        {
                            "valid/phone_error_rate": valid_decode["phone_error_rate"],
                            "valid/token_error_rate": valid_decode["token_error_rate"],
                            "valid/exact_match_rate": valid_decode["exact_match_rate"],
                            "valid/substitution_rate": valid_decode["substitution_rate"],
                            "valid/deletion_rate": valid_decode["deletion_rate"],
                            "valid/insertion_rate": valid_decode["insertion_rate"],
                            "valid/blank_frame_rate": valid_decode["blank_frame_rate"],
                            "valid/hyp_ref_length_ratio": valid_decode["hyp_ref_length_ratio"],
                        },
                        params.batch_idx_train,
                    )
                
            

    loss_value = tot_loss["loss"] / (tot_loss["frames"]+1)
    params.train_loss = loss_value
    if params.train_loss < params.best_train_loss:
        params.best_train_epoch = params.cur_epoch
        params.best_train_loss = params.train_loss

def train_one_epoch_mixed(
    params: AttributeDict,
    model: Union[nn.Module, DDP],
    optimizer: torch.optim.Optimizer,
    scheduler: LRSchedulerType,
    sp: spm.SentencePieceProcessor,
    train_dl: torch.utils.data.DataLoader,
    train_unsup_dl: torch.utils.data.DataLoader,
    valid_dl: torch.utils.data.DataLoader,
    scaler: GradScaler,
    spec_augment: Optional[SpecAugment] = None,
    model_avg: Optional[nn.Module] = None,
    world_size: int = 1,
    rank: int = 0,
) -> None:
    """Train the model for one epoch.

    The training loss from the mean of all frames is saved in
    `params.train_loss`. It runs the validation process every
    `params.valid_interval` batches.

    Args:
      params:
        It is returned by :func:`get_params`.
      model:
        The model for training.
      optimizer:
        The optimizer we are using.
      scheduler:
        The learning rate scheduler, we call step() every step.
      train_dl:
        Dataloader for the training dataset.
      valid_dl:
        Dataloader for the validation dataset.
      scaler:
        The scaler used for mix precision training.
      model_avg:
        The stored model averaged from the start of training.
      world_size:
        Number of nodes in DDP training. If it is 1, DDP is disabled.
      rank:
        The rank of the node in DDP training. If no DDP is used, it should
        be set to 0.
    """
    model.train()

    tot_loss = MetricsTracker()

    saved_bad_model = False

    def save_bad_model(suffix: str = ""):
        save_checkpoint_impl(
            filename=params.exp_dir / f"bad-model{suffix}-{rank}.pt",
            model=model,
            model_avg=model_avg,
            params=params,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=None,
            scaler=scaler,
            rank=0,
        )

    for batch_idx, (batch, unsup_batch) in enumerate(zip(train_dl,train_unsup_dl)):
        if params.max_train_batches > 0 and batch_idx >= params.max_train_batches:
            break
        if batch_idx % 10 == 0:
            set_batch_count(model, get_adjusted_batch_count(params))

        params.batch_idx_train += 1
        batch_size = len(batch["supervisions"]["text"])
        seq_len = max(batch["supervisions"]["num_frames"])

        try:
            with torch.autocast(enabled=params.use_fp16,device_type="cuda",dtype=torch.bfloat16):
                loss, loss_info = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                    spec_augment=spec_augment,
                )
            # summary stats
            tot_loss = (tot_loss * (1 - 1 / params.reset_interval)) + loss_info

            # NOTE: We use reduction==sum and loss is computed over utterances
            # in the batch and there is no normalization to it so far.
            loss = loss / params.grad_accumulation
            loss.backward()

            with torch.autocast(enabled=params.use_fp16,device_type="cuda",dtype=torch.bfloat16):
                unsup_loss, unsup_loss_info = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=unsup_batch,
                    is_training=True,
                    spec_augment=spec_augment,
                    unsupervised=True
                )

            unsup_loss = unsup_loss / params.grad_accumulation
            unsup_loss.backward()
            scheduler.step_batch(params.batch_idx_train)

            #scaler.step(optimizer)
            #scaler.update()
            if params.batch_idx_train % params.grad_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
                optimizer.step()
                optimizer.zero_grad()
            
        except Exception as e:
            logging.info(
                f"Caught exception: {e}."
            )
            save_bad_model()
            display_and_save_batch(batch, params=params, sp=sp)
            raise

        if params.print_diagnostics and batch_idx == 5:
            return

        if (
            rank == 0
            and params.batch_idx_train > 0
            and params.batch_idx_train % params.average_period == 0
        ):
            update_averaged_model(
                params=params,
                model_cur=model,
                model_avg=model_avg,
            )

        if (
            params.batch_idx_train > 0
            and params.batch_idx_train % params.save_every_n == 0
        ):
            save_checkpoint_with_global_batch_idx(
                out_dir=params.exp_dir,
                global_batch_idx=params.batch_idx_train,
                model=model,
                model_avg=model_avg,
                params=params,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=None,
                scaler=scaler,
                rank=rank,
            )
            remove_checkpoints(
                out_dir=params.exp_dir,
                topk=params.keep_last_k,
                rank=rank,
            )
        if batch_idx % 100 == 0:
            logging.info("Cleaning cache to release memory.")
            torch.cuda.empty_cache()
        if batch_idx % 100 == 0 and params.use_fp16:
            # If the grad scale was less than 1, try increasing it.    The _growth_interval
            # of the grad scaler is configurable, but we can't configure it to have different
            # behavior depending on the current grad scale.
            cur_grad_scale = 40#scaler._scale.item()

            if cur_grad_scale < 8.0 or (cur_grad_scale < 32.0 and batch_idx % 400 == 0):
                scaler.update(cur_grad_scale * 2.0)
            if cur_grad_scale < 0.01:
                if not saved_bad_model:
                    save_bad_model(suffix="-first-warning")
                    saved_bad_model = True
                logging.warning(f"Grad scale is small: {cur_grad_scale}")
            if cur_grad_scale < 1.0e-05:
                save_bad_model()
                raise_grad_scale_is_too_small_error(cur_grad_scale)
        
        if batch_idx % params.log_interval == 0:
            cur_lr = max(scheduler.get_last_lr())
            cur_grad_scale = 40 #scaler._scale.item() if params.use_fp16 else 1.0

            logging.info(
                f"Epoch {params.cur_epoch}, "
                f"batch {batch_idx}, loss[{loss_info}], un_suploss[{unsup_loss_info}] "
                f"tot_loss[{tot_loss}], batch size: {batch_size}, "
                f"lr: {cur_lr:.2e}, "
                 ""
            )

            if params.wandb and rank==0:
                wandb.log(
                    {"train/learning_rate":cur_lr}, params.batch_idx_train
                )
                
                for k,v in loss_info.norm_items():
                    wandb.log({f"train/current_{k}":v}, params.batch_idx_train)
                
                for k,v in tot_loss.norm_items():
                    wandb.log({f"train_tot/{k}":v}, params.batch_idx_train)
                    
                
                if params.use_fp16:
                    wandb.log(
                        {"train/grad_scale":cur_grad_scale}, params.batch_idx_train
                    )

        if (
            params.valid_every_epochs == 0
            and params.batch_idx_train % params.valid_interval == 0
            and not params.print_diagnostics
        ):
            logging.info("Computing validation loss")
            valid_info, valid_decode = compute_validation_loss(
                params=params,
                model=model.module if isinstance(model, DDP) else model,
                sp=sp,
                valid_dl=valid_dl,
                world_size=world_size,
            )
            model.train()
            logging.info(f"Epoch {params.cur_epoch}, validation: {valid_info}")
            if params.valid_decode:
                logging.info(
                    "Epoch %s, dev_PER=%.2f%%, dev_exact=%.2f%%",
                    params.cur_epoch,
                    valid_decode["token_error_rate"],
                    valid_decode["exact_match_rate"],
                )
            logging.info(
                f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
            )
            
            if params.wandb and rank == 0:
                for k,v in valid_info.norm_items():
                    wandb.log({f"valid/{k}":v}, params.batch_idx_train)
                
            

    loss_value = tot_loss["loss"] / (tot_loss["frames"]+1)
    params.train_loss = loss_value
    if params.train_loss < params.best_train_loss:
        params.best_train_epoch = params.cur_epoch
        params.best_train_loss = params.train_loss

def run(rank, world_size, args):
    """
    Args:
      rank:
        It is a value between 0 and `world_size-1`, which is
        passed automatically by `mp.spawn()` in :func:`main`.
        The node with rank 0 is responsible for saving checkpoint.
      world_size:
        Number of GPUs for DDP training.
      args:
        The return value of get_parser().parse_args()
    """
    params = get_params()
    params.update(vars(args))
    params.rank = rank
    if params.verbose:
        params.log_interval = 1
    if params.ctc_loss_type == "auto":
        params.ctc_loss_type = "crctc" if params.use_cr_ctc else "ctc"
    else:
        params.use_cr_ctc = params.ctc_loss_type in ("crctc", "crottc")
    if params.ctc_loss_type == "subphonetic_ottc":
        expected_decode = {
            "s3_t2": "s3t2_greedy_complete",
            "s3_t2_star_star": "s3t2_star_star_greedy_complete",
        }[params.subphonetic_topology]
        if params.subphonetic_decode != expected_decode:
            raise ValueError(
                f"{params.subphonetic_topology} requires {expected_decode}"
            )
    if params.ctc_loss_type != "ctc" and (
        not params.use_ctc or params.use_transducer
    ):
        raise ValueError(
            f"{params.ctc_loss_type} requires --use-ctc true and "
            "--use-transducer false"
        )
    if params.intermediate_ottc_position != "none":
        if (
            params.ctc_loss_type not in ("ctc", "crctc")
            or not params.use_ctc
            or params.use_transducer
            or (
                params.ctc_loss_type == "ctc"
                and params.use_cr_ctc
            )
            or (
                params.ctc_loss_type == "crctc"
                and not params.use_cr_ctc
            )
        ):
            raise ValueError(
                "Intermediate OTTC requires a final CTC or CR-CTC objective: "
                "--ctc-loss-type {ctc,crctc} --use-ctc true "
                "--use-transducer false, with --use-cr-ctc matching "
                "--ctc-loss-type"
            )
        if params.use_attention_decoder:
            raise ValueError(
                "Intermediate OTTC probing does not support the attention decoder"
            )
        if abs(
            params.ctc_loss_scale
            + params.intermediate_ottc_loss_scale
            - 1.0
        ) > 1e-6:
            raise ValueError(
                "--ctc-loss-scale and --intermediate-ottc-loss-scale "
                "must sum to 1"
            )
    params.print_diagnostics = False
    params.total_flops = 0.0

    fix_random_seed(params.seed)
    torchrun_mode = world_size > 1 and "RANK" in os.environ
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if world_size > 1:
        setup_dist(
            rank,
            world_size,
            params.master_port,
            use_ddp_launch=torchrun_mode,
        )

    setup_logger(f"{params.exp_dir}/log/log-train")
    log_filter = _ZipformerLogFilter(params.log_zipformer_internals)
    for handler in logging.getLogger("").handlers:
        handler.addFilter(log_filter)
    logging.info("Training started")
    
    if params.wandb and rank == 0:
        wandb_run_id = os.environ.get("WANDB_RUN_ID")
        try:
            wandb_dir = os.environ.get("WANDB_DIR")
            if wandb_dir:
                Path(wandb_dir).mkdir(parents=True, exist_ok=True)
            wandb.init(
                project=params.wandb_project,
                name=params.wandb_run,
                id=wandb_run_id,
                resume="allow" if wandb_run_id else None,
                config=dict(vars(args)),
            )
        except Exception:
            logging.exception(
                "W&B initialization failed; continuing training without W&B"
            )
            params.wandb = False

    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    logging.info(f"Device: {device}")

    sentencepiece = spm.SentencePieceProcessor()
    sentencepiece.load(params.bpe_model)
    sp = IpaTargetTokenizer(
        mode=params.target_mode,
        sentencepiece=sentencepiece,
        vocab_path=params.target_vocab or None,
    )

    # <blk> is defined in local/train_bpe_model.py
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()
    params.diacritic_head_num_labels = len(sp.diacritic_labels)
    if params.target_mode == "panphon_base_diacritic_multilabel":
        if params.ctc_loss_type != "ottc":
            raise ValueError(
                "panphon_base_diacritic_multilabel requires --ctc-loss-type ottc"
            )
        if params.remove_diacritics:
            raise ValueError(
                "--remove-diacritics conflicts with the diacritic multilabel head"
            )
    logging.info(
        "Target tokenizer mode=%s vocab_size=%s diacritic_labels=%s",
        params.target_mode,
        params.vocab_size,
        list(sp.diacritic_labels),
    )

    if not params.use_transducer:
        if (
            not params.use_attention_decoder
            and params.intermediate_ottc_position == "none"
        ):
            params.ctc_loss_scale = 1.0
        elif params.intermediate_ottc_position != "none":
            assert abs(
                params.ctc_loss_scale
                + params.intermediate_ottc_loss_scale
                - 1.0
            ) < 1e-6
        else:
            assert params.ctc_loss_scale + params.attention_decoder_loss_scale == 1.0, (
                params.ctc_loss_scale, params.attention_decoder_loss_scale
            )

    logging.info(params)

    logging.info("About to create model")
    model = get_model(params)

    if params.init_checkpoint:
        if params.start_epoch != 1 or params.start_batch != 0:
            raise ValueError(
                "--init-checkpoint cannot be combined with checkpoint resume"
            )
        load_init_checkpoint(
            checkpoint_path=params.init_checkpoint,
            model=model,
            module_prefixes=params.init_modules,
            strict=params.init_strict,
        )

    num_param = sum([p.numel() for p in model.parameters()])
    logging.info(f"Number of model parameters: {num_param}")
    
    if params.use_cr_ctc:
        assert params.use_ctc
        assert not params.enable_spec_aug  # we will do spec_augment in model.py
        spec_augment = get_spec_augment(params)
    else:
        spec_augment = None

    assert params.save_every_n >= params.average_period
    model_avg: Optional[nn.Module] = None
    if rank == 0:
        # model_avg is only used with rank 0
        model_avg = copy.deepcopy(model).to(torch.float64)

    assert params.start_epoch > 0, params.start_epoch
    checkpoints = load_checkpoint_if_available(
        params=params, model=model, model_avg=model_avg
    )

    model.to(device)
    if world_size > 1:
        logging.info("Using DDP")
        # Label-prior statistics are accumulated per rank and all-reduced at
        # epoch end; broadcasting buffers every forward would overwrite them.
        model = DDP(
            model,
            device_ids=[local_rank],
            find_unused_parameters=True,
            broadcast_buffers=False,
        )

    optimizer = ScaledAdam(
        get_parameter_groups_with_lrs(model, lr=params.base_lr, include_names=True),
        lr=params.base_lr,  # should have no effect
        clipping_scale=2.0,
    )

    scheduler = Eden(optimizer, params.lr_batches, params.lr_epochs)

    if checkpoints and "optimizer" in checkpoints:
        logging.info("Loading optimizer state dict")
        optimizer.load_state_dict(checkpoints["optimizer"])

    if (
        checkpoints
        and "scheduler" in checkpoints
        and checkpoints["scheduler"] is not None
    ):
        logging.info("Loading scheduler state dict")
        scheduler.load_state_dict(checkpoints["scheduler"])

    if params.print_diagnostics:
        opts = diagnostics.TensorDiagnosticOptions(
            512
        )  # allow 4 megabytes per sub-module
        diagnostic = diagnostics.attach_diagnostics(model, opts)

    if params.inf_check:
        register_inf_check_hooks(model)

    librispeech = MultilingualAsrDataModule(args)

    if params.valid_only:
        # The normal training loop sets this at the beginning of each epoch.
        # A validation-only run returns before entering that loop, so derive it
        # from the checkpoint-adjusted start_epoch instead.
        params.cur_epoch = params.start_epoch
        if params.valid_shar_dir:
            valid_cuts = librispeech.cuts_from_shar_dirs(
                params.valid_shar_dir,
                shuffle=False,
                split_for_dataloading=False,
            )
        else:
            valid_cuts = librispeech.dev_clean_cuts()
            valid_cuts += librispeech.dev_other_cuts()
        valid_dl = librispeech.valid_dataloaders(valid_cuts)
        logging.info(
            "Running validation-only evaluation for global_batch=%s",
            params.batch_idx_train,
        )
        valid_info, valid_decode = compute_validation_loss(
            params=params,
            model=model.module if isinstance(model, DDP) else model,
            sp=sp,
            valid_dl=valid_dl,
            world_size=world_size,
        )
        if rank == 0:
            logging.info("Validation-only loss: %s", valid_info)
            if params.valid_decode:
                logging.info(
                    "VALIDATION_ONLY_SUMMARY checkpoint=%s epoch=%s "
                    "dev_PER=%.2f%% PFER=%.2f%% S=%.2f%% D=%.2f%% "
                    "I=%.2f%% exact=%.2f%% edits=%s ref_tokens=%s utts=%s",
                    params.start_batch,
                    params.cur_epoch,
                    valid_decode["token_error_rate"],
                    valid_decode["pfer"],
                    valid_decode["substitution_rate"],
                    valid_decode["deletion_rate"],
                    valid_decode["insertion_rate"],
                    valid_decode["exact_match_rate"],
                    valid_decode["token_errors"],
                    valid_decode["ref_tokens"],
                    valid_decode["utterances"],
                )
        if world_size > 1:
            torch.distributed.barrier()
            cleanup_dist()
        return

    if params.train_shar_dir:
        train_cuts = librispeech.cuts_from_shar_dirs(
            params.train_shar_dir, shuffle=True
        )
    elif params.full_libri:
        train_cuts = librispeech.train_all_shuf_cuts()

        # previously we used the following code to load all training cuts,
        # strictly speaking, shuffled training cuts should be used instead,
        # but we leave the code here to demonstrate that there is an option
        # like this to combine multiple cutsets

        # train_cuts = librispeech.train_clean_100_cuts()
        # train_cuts += librispeech.train_clean_360_cuts()
        # train_cuts += librispeech.train_other_500_cuts()
    elif params.subset == 25:
        train_cuts = librispeech.train_all_shuf_cuts_25()
    elif params.subset == 50:
        train_cuts = librispeech.train_all_shuf_cuts_50()
    elif params.subset == 75:
        train_cuts = librispeech.train_all_shuf_cuts_75()
    else:
        train_cuts = librispeech.train_clean_100_cuts()

    if (
        params.start_batch > 0
        and params.resume_sampler
        and checkpoints
        and "sampler" in checkpoints
    ):
        # We only load the sampler's state dict when it loads a checkpoint
        # saved in the middle of an epoch
        sampler_state_dict = checkpoints["sampler"]
    else:
        if params.start_batch > 0 and not params.resume_sampler:
            logging.info(
                "Not restoring sampler state because --resume-sampler=false; "
                "the configured dynamic-batching parameters will take effect."
            )
        sampler_state_dict = None

    train_dl = librispeech.train_dataloaders(
        train_cuts, sampler_state_dict=sampler_state_dict
    )
    if params.use_unsup_cr_ctc:
        if params.unsup_shar_dir:
            train_unsup_cuts = librispeech.cuts_from_shar_dirs(
                params.unsup_shar_dir, shuffle=True
            )
        else:
            train_unsup_cuts = librispeech.train_all_unsup_cuts()
        train_unsup_dl = librispeech.train_dataloaders(
            train_unsup_cuts, sampler_state_dict=sampler_state_dict
        )

    if params.valid_shar_dir:
        valid_cuts = librispeech.cuts_from_shar_dirs(
            params.valid_shar_dir,
            shuffle=False,
            split_for_dataloading=False,
        )
    else:
        valid_cuts = librispeech.dev_clean_cuts()
        valid_cuts += librispeech.dev_other_cuts()
    valid_dl = librispeech.valid_dataloaders(valid_cuts)

    '''
    if not params.print_diagnostics:
        scan_pessimistic_batches_for_oom(
            model=model,
            train_dl=train_dl,
            optimizer=optimizer,
            sp=sp,
            params=params,
        )
    '''

    scaler = GradScaler(enabled=params.use_fp16, init_scale=1.0)
    if checkpoints and "grad_scaler" in checkpoints:
        logging.info("Loading grad scaler state dict")
        scaler.load_state_dict(checkpoints["grad_scaler"])

    for epoch in range(params.start_epoch, params.num_epochs + 1):
        scheduler.step_epoch(epoch - 1)
        fix_random_seed(params.seed + epoch - 1)
        if hasattr(train_dl.dataset, "set_epoch"):
            train_dl.dataset.set_epoch(epoch - 1)

        if params.wandb and rank==0:
            wandb.log({"train/epoch":epoch}, params.batch_idx_train)

        params.cur_epoch = epoch

        if not params.use_unsup_cr_ctc:
            train_one_epoch(
                params=params,
                model=model,
                model_avg=model_avg,
                optimizer=optimizer,
                scheduler=scheduler,
                sp=sp,
                train_dl=train_dl,
                valid_dl=valid_dl,
                scaler=scaler,
                spec_augment=spec_augment,
                world_size=world_size,
                rank=rank,
            )

        else:
            logging.info("Starting mixed training")
            train_one_epoch_mixed(
                params=params,
                model=model,
                model_avg=model_avg,
                optimizer=optimizer,
                scheduler=scheduler,
                sp=sp,
                train_dl=train_dl,
                train_unsup_dl=train_unsup_dl,
                valid_dl=valid_dl,
                scaler=scaler,
                spec_augment=spec_augment,
                world_size=world_size,
                rank=rank,
            )
        
        if params.print_diagnostics:
            #diagnostic.print_diagnostics()
            break

        if (
            params.valid_every_epochs > 0
            and epoch % params.valid_every_epochs == 0
        ):
            logging.info("Computing end-of-epoch validation")
            valid_info, valid_decode = compute_validation_loss(
                params=params,
                model=model.module if isinstance(model, DDP) else model,
                sp=sp,
                valid_dl=valid_dl,
                world_size=world_size,
            )
            model.train()
            logging.info("Epoch %s, validation: %s", epoch, valid_info)
            if params.valid_decode:
                logging.info(
                    "EPOCH_SUMMARY epoch=%s dev_PER=%.2f%% PFER=%.2f%% S=%.2f%% D=%.2f%% "
                    "I=%.2f%% blank=%.2f%% len_ratio=%.3f exact=%.2f%% "
                    "best_PER=%.2f%%@epoch%s edits=%s ref_tokens=%s utts=%s",
                    epoch,
                    valid_decode["token_error_rate"],
                    valid_decode["pfer"],
                    valid_decode["substitution_rate"],
                    valid_decode["deletion_rate"],
                    valid_decode["insertion_rate"],
                    valid_decode["blank_frame_rate"],
                    valid_decode["hyp_ref_length_ratio"],
                    valid_decode["exact_match_rate"],
                    params.best_valid_ter,
                    params.best_valid_ter_epoch,
                    valid_decode["token_errors"],
                    valid_decode["ref_tokens"],
                    valid_decode["utterances"],
                )
                if params.intermediate_ottc_position != "none":
                    logging.info(
                        "PROBE_SUMMARY epoch=%s position=%s probe_loss_per_utt=%.6f "
                        "PER=%.2f%% Corr=%.2f%% Acc=%.2f%% S=%.2f%% D=%.2f%% "
                        "I=%.2f%% blank=%.2f%% len_ratio=%.3f best_PER=%.2f%%@epoch%s",
                        epoch,
                        params.intermediate_ottc_position,
                        valid_info["probe_ottc_loss"]
                        / max(valid_info["utterances"], 1),
                        valid_decode["probe_phone_error_rate"],
                        valid_decode["probe_phone_correct_rate"],
                        valid_decode["probe_phone_accuracy"],
                        valid_decode["probe_substitution_rate"],
                        valid_decode["probe_deletion_rate"],
                        valid_decode["probe_insertion_rate"],
                        valid_decode["probe_blank_frame_rate"],
                        valid_decode["probe_hyp_ref_length_ratio"],
                        params.best_valid_probe_per,
                        params.best_valid_probe_per_epoch,
                    )
            logging.info(
                "Maximum memory allocated so far is %sMB",
                torch.cuda.max_memory_allocated() // 1000000,
            )

        raw_model = model.module if isinstance(model, DDP) else model
        if raw_model.finalize_label_priors():
            logging.info("Updated EMA label priors after epoch %s", epoch)

        save_checkpoint(
            params=params,
            model=model,
            model_avg=model_avg,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler=None,
            scaler=scaler,
            rank=rank,
        )

    logging.info("Done!")

    if params.wandb and rank == 0:
        wandb.finish()

    if world_size > 1:
        torch.distributed.barrier()
        cleanup_dist()


def display_and_save_batch(
    batch: dict,
    params: AttributeDict,
    sp: spm.SentencePieceProcessor,
) -> None:
    """Display the batch statistics and save the batch into disk.

    Args:
      batch:
        A batch of data. See `lhotse.dataset.K2SpeechRecognitionDataset()`
        for the content in it.
      params:
        Parameters for training. See :func:`get_params`.
      sp:
        The BPE model.
    """
    from lhotse.utils import uuid4

    filename = f"{params.exp_dir}/batch-{uuid4()}.pt"
    logging.info(f"Saving batch to {filename}")
    torch.save(batch, filename)

    supervisions = batch["supervisions"]
    features = batch["inputs"]

    logging.info(f"features shape: {features.shape}")

    y = sp.encode(supervisions["text"], out_type=int)
    num_tokens = sum(len(i) for i in y)
    logging.info(f"num tokens: {num_tokens}")


def scan_pessimistic_batches_for_oom(
    model: Union[nn.Module, DDP],
    train_dl: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    sp: spm.SentencePieceProcessor,
    params: AttributeDict,
):
    from lhotse.dataset import find_pessimistic_batches

    logging.info(
        "Sanity check -- see if any of the batches in epoch 1 would cause OOM."
    )
    batches, crit_values = find_pessimistic_batches(train_dl.sampler)
    for criterion, cuts in batches.items():
        batch = train_dl.dataset[cuts]
        try:
            with torch.cuda.amp.autocast(enabled=params.use_fp16):
                loss, _ = compute_loss(
                    params=params,
                    model=model,
                    sp=sp,
                    batch=batch,
                    is_training=True,
                )
            loss.backward()
            optimizer.zero_grad()
        except Exception as e:
            if "CUDA out of memory" in str(e):
                logging.error(
                    "Your GPU ran out of memory with the current "
                    "max_duration setting. We recommend decreasing "
                    "max_duration and trying again.\n"
                    f"Failing criterion: {criterion} "
                    f"(={crit_values[criterion]}) ..."
                )
            display_and_save_batch(batch, params=params, sp=sp)
            raise
        logging.info(
            f"Maximum memory allocated so far is {torch.cuda.max_memory_allocated()//1000000}MB"
        )


def main():
    parser = get_parser()
    MultilingualAsrDataModule.add_arguments(parser)
    args = parser.parse_args()
    args.exp_dir = Path(args.exp_dir)
    
    
    torchrun_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if torchrun_world_size > 1:
        world_size = torchrun_world_size
        rank = int(os.environ["RANK"])
        run(rank=rank, world_size=world_size, args=args)
        return

    world_size = args.world_size
    assert world_size >= 1
    if world_size > 1:
        mp.spawn(run, args=(world_size, args), nprocs=world_size, join=True)
    else:
        run(rank=0, world_size=1, args=args)


try:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

if __name__ == "__main__":
    main()
