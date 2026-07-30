# Copyright      2021  Piotr Żelasko
# Copyright      2022  Xiaomi Corporation     (Author: Mingshuang Luo)
#                2023  John Hopkins University  (author: Dongji Gao)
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

import os
import argparse
import inspect
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from glob import glob

import torch
from lhotse import CutSet, load_manifest, load_manifest_lazy, Fbank
from lhotse.dataset import (  # noqa F401 for PrecomputedFeatures
    CutConcatenate,
    CutMix,
    DynamicBucketingSampler,
    K2SpeechRecognitionDataset,
    PrecomputedFeatures,
    SimpleCutSampler,
    SpecAugment,
    OnTheFlyFeatures,
    PerturbVolume,
    PerturbSpeed
)
from lhotse.dataset.iterable_dataset import IterableDatasetWrapper
from lhotse.dataset.input_strategies import AudioSamples  # noqa F401 For AudioSamples
from lhotse.utils import fix_random_seed
from torch.utils.data import DataLoader
from lhotse.shar.readers import LazySharIterator

from icefall.utils import str2bool


class _SeedWorkers:
    def __call__(self, worker_id: int):
        # DataLoader assigns a fresh, deterministic initial seed whenever its
        # workers are recreated.  Use it instead of a seed captured once when
        # the DataLoader was constructed; the latter repeated augmentation
        # RNG streams at every epoch when persistent_workers=False.
        del worker_id
        fix_random_seed(torch.initial_seed() % (2**32))


def _downmix_to_mono(audio: torch.Tensor) -> torch.Tensor:
    """Make mixed mono/stereo SHAR recordings safe for batched Fbank."""
    if audio.ndim == 2 and audio.shape[0] > 1:
        return audio.mean(dim=0, keepdim=True)
    return audio


def _padded_duration_cost(
    num_cuts: int,
    longest_duration: float,
    quadratic_duration: Optional[float],
) -> float:
    """Approximate padded transformer cost for a batch, in seconds."""
    effective = longest_duration
    if quadratic_duration:
        effective += longest_duration**2 / quadratic_duration
    return num_cuts * effective


def _split_cutset_by_padded_duration(
    cuts: CutSet,
    max_padded_duration: float,
    quadratic_duration: Optional[float],
) -> List[CutSet]:
    """Split a batch without dropping cuts when padded compute is excessive."""
    if max_padded_duration <= 0:
        return [cuts]

    bins: List[List[Any]] = []
    for cut in sorted(cuts, key=lambda item: item.duration, reverse=True):
        placed = False
        for batch_cuts in bins:
            longest = max(batch_cuts[0].duration, cut.duration)
            if _padded_duration_cost(
                len(batch_cuts) + 1, longest, quadratic_duration
            ) <= max_padded_duration:
                batch_cuts.append(cut)
                placed = True
                break
        if not placed:
            bins.append([cut])
    return [CutSet.from_cuts(batch_cuts) for batch_cuts in bins]


def _set_shar_epoch(obj: Any, epoch: int, visited: Optional[set] = None) -> None:
    """Propagate an epoch through lazy CutSet/filter wrappers to SHAR."""
    if visited is None:
        visited = set()
    if obj is None or id(obj) in visited:
        return
    visited.add(id(obj))

    if isinstance(obj, LazySharIterator):
        obj.epoch = epoch
        return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _set_shar_epoch(item, epoch, visited)
        return
    for attribute in ("data", "iterator"):
        if hasattr(obj, attribute):
            _set_shar_epoch(getattr(obj, attribute), epoch, visited)


class EpochAwareIterableDatasetWrapper(IterableDatasetWrapper):
    """IterableDatasetWrapper that also advances filtered SHAR iterators."""

    def __init__(
        self,
        dataset,
        sampler,
        resume_epoch_batches: int = 0,
        resumed_max_duration: Optional[float] = None,
    ) -> None:
        super().__init__(dataset=dataset, sampler=sampler)
        self.resume_epoch_batches = resume_epoch_batches
        self.resumed_max_duration = resumed_max_duration
        self._resume_applied = False

    def set_epoch(self, epoch: int) -> None:
        super().set_epoch(epoch)
        # Lhotse's wrapper only propagates to cs.data.set_epoch().  A
        # min-duration CutSet.filter() inserts LazyFilter, which has no
        # set_epoch(), so workers otherwise restart LazySharIterator at epoch
        # zero on every DataLoader iteration.
        _set_shar_epoch(getattr(self.sampler, "cuts", None), epoch)

    def __iter__(self):
        super().__iter__()
        if self.resume_epoch_batches > 0 and not self._resume_applied:
            worker = torch.utils.data.get_worker_info()
            num_workers = worker.num_workers if worker is not None else 1
            worker_id = worker.id if worker is not None else 0
            skip_batches = self.resume_epoch_batches // num_workers
            if worker_id < self.resume_epoch_batches % num_workers:
                skip_batches += 1
            for _ in range(skip_batches):
                next(self._sampler_iter)

            if (
                self.resumed_max_duration is not None
                and isinstance(self.sampler, DynamicBucketingSampler)
                and self.sampler.max_duration != self.resumed_max_duration
            ):
                old_max_duration = self.sampler.max_duration
                self.sampler.max_duration = self.resumed_max_duration
                bucketer = self.sampler.cuts_iter.gi_frame.f_locals["self"]
                bucketer.max_duration = self.resumed_max_duration
                bucketer.constraint.max_duration = self.resumed_max_duration
                logging.info(
                    "Worker %s skipped %s resumed batches, then changed "
                    "max_duration from %.1f to %.1f",
                    worker_id,
                    skip_batches,
                    old_max_duration,
                    self.resumed_max_duration,
                )
            self._resume_applied = True
        return self


class PaddedDurationIterableDatasetWrapper(EpochAwareIterableDatasetWrapper):
    """IterableDatasetWrapper that splits pathological padded batches."""

    def __init__(
        self,
        dataset,
        sampler,
        max_padded_duration: float,
        quadratic_duration: Optional[float],
        resume_epoch_batches: int = 0,
        resumed_max_duration: Optional[float] = None,
    ) -> None:
        super().__init__(
            dataset=dataset,
            sampler=sampler,
            resume_epoch_batches=resume_epoch_batches,
            resumed_max_duration=resumed_max_duration,
        )
        self.max_padded_duration = max_padded_duration
        self.quadratic_duration = quadratic_duration
        self._pending_batches = []
        self._num_split_batches = 0

    def set_epoch(self, epoch: int) -> None:
        self._pending_batches.clear()
        super().set_epoch(epoch)

    def __next__(self) -> dict:
        if self._pending_batches:
            sampled = self._pending_batches.pop(0)
        else:
            sampled = next(self._sampler_iter)
            split_batches = _split_cutset_by_padded_duration(
                sampled,
                max_padded_duration=self.max_padded_duration,
                quadratic_duration=self.quadratic_duration,
            )
            sampled = split_batches[0]
            self._pending_batches.extend(split_batches[1:])
            if len(split_batches) > 1:
                self._num_split_batches += 1
                if self._num_split_batches <= 3 or self._num_split_batches % 100 == 0:
                    logging.info(
                        "Split padded batch #%s: cuts=%s longest=%.2fs into %s "
                        "micro-batches (budget=%.1f, quadratic=%.1f)",
                        self._num_split_batches,
                        sum(len(item) for item in split_batches),
                        max(
                            cut.duration
                            for batch in split_batches
                            for cut in batch
                        ),
                        len(split_batches),
                        self.max_padded_duration,
                        self.quadratic_duration or 0.0,
                    )
        self._update_dataloading_info(sampled)
        return self.dataset[sampled]


class MultilingualAsrDataModule:
    """
    DataModule for k2 ASR experiments.
    It assumes there is always one train and valid dataloader,
    but there can be multiple test dataloaders (e.g. LibriSpeech test-clean
    and test-other).

    It contains all the common data pipeline modules used in ASR
    experiments, e.g.:
    - dynamic batch size,
    - bucketing samplers,
    - cut concatenation,
    - augmentation,
    - on-the-fly feature extraction

    This class should be derived for specific corpora used in ASR tasks.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser):
        group = parser.add_argument_group(
            title="ASR data related options",
            description="These options are used for the preparation of "
            "PyTorch DataLoaders from Lhotse CutSet's -- they control the "
            "effective batch sizes, sampling strategies, applied data "
            "augmentations, etc.",
        )
        group.add_argument(
            "--full-libri",
            type=str2bool,
            default=False,
        )
        group.add_argument(
            "--subset",
            type=int,
            default=25,
        )
        group.add_argument(
            "--max-duration",
            type=int,
            default=600.0,
            help="Maximum pooled recordings duration (seconds) in a "
            "single batch. You can reduce it if it causes CUDA OOM.",
        )
        group.add_argument(
            "--resume-epoch-batches",
            type=int,
            default=0,
            help=(
                "Number of already-trained batches to skip at the start of "
                "the resumed epoch when the checkpoint lacks sampler state."
            ),
        )
        group.add_argument(
            "--resume-sampler-max-duration",
            type=float,
            default=0.0,
            help=(
                "Original max-duration used while reconstructing a missing "
                "sampler position. Zero reuses --max-duration."
            ),
        )
        group.add_argument(
            "--max-padded-duration",
            type=float,
            default=0.0,
            help=(
                "Split batches whose padded transformer cost exceeds this "
                "budget. Zero disables the post-sampler guard."
            ),
        )
        group.add_argument(
            "--padded-quadratic-duration",
            type=float,
            default=40.0,
            help="Quadratic term Q in padded cost N*(T+T^2/Q).",
        )
        group.add_argument(
            "--min-duration",
            type=float,
            default=0.1,
            help=(
                "Discard cuts shorter than this many seconds so that "
                "subsampling always produces at least one encoder frame."
            ),
        )
        group.add_argument(
            "--valid-max-duration",
            type=int,
            default=0,
            help=(
                "Validation batch duration in seconds. A value of 0 reuses "
                "--max-duration; set it lower when large training batches "
                "produce excessive validation padding."
            ),
        )
        group.add_argument(
            "--bucketing-sampler",
            type=str2bool,
            default=True,
            help="When enabled, the batches will come from buckets of "
            "similar duration (saves padding frames).",
        )
        group.add_argument(
            "--num-buckets",
            type=int,
            default=10,
            help="The number of buckets for the DynamicBucketingSampler"
            "(you might want to increase it for larger datasets).",
        )
        group.add_argument(
            "--concatenate-cuts",
            type=str2bool,
            default=False,
            help="When enabled, utterances (cuts) will be concatenated "
            "to minimize the amount of padding.",
        )
        group.add_argument(
            "--duration-factor",
            type=float,
            default=1.0,
            help="Determines the maximum duration of a concatenated cut "
            "relative to the duration of the longest cut in a batch.",
        )
        group.add_argument(
            "--gap",
            type=float,
            default=3.0,
            help="The amount of padding (in seconds) inserted between "
            "concatenated cuts. This padding is filled with noise when "
            "noise augmentation is used.",
        )
        group.add_argument(
            "--shuffle",
            type=str2bool,
            default=True,
            help="When enabled (=default), the examples will be "
            "shuffled for each epoch.",
        )
        group.add_argument(
            "--drop-last",
            type=str2bool,
            default=True,
            help="Whether to drop last batch. Used by sampler.",
        )
        group.add_argument(
            "--return-cuts",
            type=str2bool,
            default=True,
            help="When enabled, each batch will have the "
            "field: batch['supervisions']['cut'] with the cuts that "
            "were used to construct it.",
        )

        group.add_argument(
            "--num-workers",
            type=int,
            default=4,
            help="The number of training dataloader workers that "
            "collect the batches.",
        )
        group.add_argument(
            "--valid-num-workers",
            type=int,
            default=1,
            help="Number of DataLoader workers used for validation.",
        )
        group.add_argument(
            "--prefetch-factor",
            type=int,
            default=2,
            help="Number of batches prefetched by each training worker.",
        )
        group.add_argument(
            "--pin-memory",
            type=str2bool,
            default=True,
            help="Pin CPU feature tensors before asynchronous GPU transfer.",
        )
        
        group.add_argument(
            "--enable-spec-aug",
            type=str2bool,
            default=True,
            help="When enabled, use SpecAugment for training dataset.",
        )

        group.add_argument(
            "--spec-aug-time-warp-factor",
            type=int,
            default=80,
            help="Used only when --enable-spec-aug is True. "
            "It specifies the factor for time warping in SpecAugment. "
            "Larger values mean more warping. "
            "A value less than 1 means to disable time warp.",
        )
        group.add_argument(
            "--spec-aug-num-frame-masks",
            type=int,
            default=10,
            help="Number of SpecAugment frame masks.",
        )
        group.add_argument(
            "--spec-aug-max-mask-fraction",
            type=float,
            default=0.15,
            help="Maximum fraction of frames masked by SpecAugment.",
        )

        group.add_argument(
            "--input-strategy",
            type=str,
            default="Fbank",
            help="Fbank, AudioSamples, or PrecomputedFeatures",
        )

        group.add_argument(
            "--train-manifest",
            type=str,
            default="librispeech_cuts_train-clean-100.jsonl.gz",
            help="Train manifest file.",
        )
        group.add_argument(
            "--train-shar-dir",
            type=str,
            default=None,
            help="Comma-separated local SHAR directories used for training.",
        )
        group.add_argument(
            "--valid-shar-dir",
            type=str,
            default=None,
            help="Comma-separated local SHAR directories used for validation.",
        )
        group.add_argument(
            "--unsup-shar-dir",
            type=str,
            default=None,
            help="Comma-separated local pseudo-label SHAR directories.",
        )
        group.add_argument(
            "--max-shards",
            type=int,
            default=0,
            help="Limit each configured SHAR split to this many shards; 0 uses all.",
        )
        group.add_argument(
            "--quadratic-duration",
            type=float,
            default=None,
            help=(
                "Optional transformer-aware duration correction for dynamic "
                "batching. Lhotse recommends values between 15 and 40."
            ),
        )

    def cuts_from_shar_dirs(
        self,
        value: str,
        *,
        shuffle: bool,
        split_for_dataloading: bool = True,
    ) -> CutSet:
        """Load one or more local SHAR directories with paired shard validation."""
        cuts, recordings = self._find_shar_pairs(value, self.args.max_shards)
        logging.info(
            "Loading %s paired SHAR shards from %s", len(cuts), value
        )
        cut_set = CutSet.from_shar(
            fields={"cuts": cuts, "recording": recordings},
            split_for_dataloading=split_for_dataloading,
            shuffle_shards=shuffle,
            stateful_shuffle=shuffle,
        )
        if self.args.min_duration > 0:
            min_duration = self.args.min_duration
            logging.info(
                "Filtering cuts shorter than %.3f seconds", min_duration
            )
            cut_set = cut_set.filter(
                lambda cut: cut.duration >= min_duration
            )
        return cut_set

    @staticmethod
    def _find_shar_pairs(value: str, max_shards: int = 0) -> Tuple[List[str], List[str]]:
        directories = [
            Path(item.strip()).expanduser() for item in value.split(",") if item.strip()
        ]
        if not directories:
            raise ValueError("At least one SHAR directory is required")

        pairs = []
        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(f"SHAR directory does not exist: {directory}")
            for cuts_path in sorted(directory.glob("cuts.*.jsonl.gz")):
                shard = cuts_path.name[len("cuts.") : -len(".jsonl.gz")]
                recording_path = directory / f"recording.{shard}.tar"
                if not recording_path.is_file():
                    raise FileNotFoundError(
                        f"Missing recording shard paired with {cuts_path}: {recording_path}"
                    )
                pairs.append((str(cuts_path), str(recording_path)))

        if not pairs:
            raise FileNotFoundError(f"No paired SHAR shards found in: {value}")
        if max_shards > 0:
            pairs = pairs[:max_shards]
        return [pair[0] for pair in pairs], [pair[1] for pair in pairs]

    def train_dataloaders(
        self,
        cuts_train: CutSet,
        sampler_state_dict: Optional[Dict[str, Any]] = None,
    ) -> DataLoader:
        """
        Args:
          cuts_train:
            CutSet for training.
          sampler_state_dict:
            The state dict for the training sampler.
        """
        transforms = [PerturbVolume(scale_low=0.125, scale_high=2.0, p=0.5),]
                      #PerturbSpeed(factors=[0.9, 1.1], p=2 / 3)]
        
        if self.args.concatenate_cuts:
            logging.info(
                f"Using cut concatenation with duration factor "
                f"{self.args.duration_factor} and gap {self.args.gap}."
            )
            # Cut concatenation should be the first transform in the list,
            # so that if we e.g. mix noise in, it will fill the gaps between
            # different utterances.
            transforms = [
                CutConcatenate(
                    duration_factor=self.args.duration_factor, gap=self.args.gap
                )
            ] + transforms
        
        input_strategy = self._input_strategy()
        input_transforms = []
        if self.args.enable_spec_aug:
            if isinstance(input_strategy, AudioSamples):
                raise ValueError(
                    "SpecAugment operates on features and cannot be used with "
                    "--input-strategy AudioSamples"
                )
            logging.info("Enable SpecAugment")
            logging.info(f"Time warp factor: {self.args.spec_aug_time_warp_factor}")
            num_frame_masks = self.args.spec_aug_num_frame_masks
            logging.info(f"Num frame mask: {num_frame_masks}")
            input_transforms.append(
                SpecAugment(
                    time_warp_factor=self.args.spec_aug_time_warp_factor,
                    num_frame_masks=num_frame_masks,
                    features_mask_size=27,
                    num_feature_masks=2,
                    frames_mask_size=100,
                    max_frames_mask_fraction=self.args.spec_aug_max_mask_fraction,
                )
            )
        else:
            logging.info("Disable SpecAugment")

        logging.info("About to create train dataset")
        train = K2SpeechRecognitionDataset(
            input_strategy=input_strategy,
            cut_transforms=transforms,
            input_transforms=input_transforms,
            return_cuts=self.args.return_cuts,
        )

        if self.args.bucketing_sampler:
            logging.info("Using DynamicBucketingSampler.")
            sampler_max_duration = self.args.max_duration
            if (
                sampler_state_dict is None
                and self.args.resume_epoch_batches > 0
                and self.args.resume_sampler_max_duration > 0
            ):
                sampler_max_duration = self.args.resume_sampler_max_duration
            train_sampler = DynamicBucketingSampler(
                cuts_train,
                max_duration=sampler_max_duration,
                shuffle=self.args.shuffle,
                num_buckets=self.args.num_buckets,
                buffer_size=self.args.num_buckets * 50,
                shuffle_buffer_size=self.args.num_buckets * 100,
                drop_last=self.args.drop_last,
                quadratic_duration=getattr(
                    self.args, "quadratic_duration", None
                ),
                world_size=1,
                rank=0,
            )
        else:
            logging.info("Using SimpleCutSampler.")
            train_sampler = SimpleCutSampler(
                cuts_train,
                max_duration=self.args.max_duration,
                shuffle=self.args.shuffle,
                world_size=1,
                rank=0,
            )
        logging.info("About to create train dataloader")

        if sampler_state_dict is not None:
            requested_max_duration = self.args.max_duration
            logging.info("Loading sampler state dict")
            train_sampler.load_state_dict(sampler_state_dict)
            if (
                isinstance(train_sampler, DynamicBucketingSampler)
                and train_sampler.max_duration != requested_max_duration
            ):
                restored_max_duration = train_sampler.max_duration
                # load_state_dict() first fast-forwards with the checkpoint's
                # original constraint, preserving the exact cut position. Only
                # then change the constraint used to form subsequent batches.
                train_sampler.max_duration = requested_max_duration
                bucketer = train_sampler.cuts_iter.gi_frame.f_locals["self"]
                bucketer.max_duration = requested_max_duration
                bucketer.constraint.max_duration = requested_max_duration
                logging.info(
                    "Changed resumed sampler max_duration from %.1f to %.1f "
                    "after restoring its exact position",
                    restored_max_duration,
                    requested_max_duration,
                )

        worker_init_fn = _SeedWorkers()

        if self.args.max_padded_duration > 0:
            logging.info(
                "Enable padded batch guard: budget=%.1f quadratic=%.1f",
                self.args.max_padded_duration,
                self.args.padded_quadratic_duration,
            )
            train_iter_dataset = PaddedDurationIterableDatasetWrapper(
                dataset=train,
                sampler=train_sampler,
                max_padded_duration=self.args.max_padded_duration,
                quadratic_duration=self.args.padded_quadratic_duration,
                resume_epoch_batches=self.args.resume_epoch_batches,
                resumed_max_duration=self.args.max_duration,
            )
        else:
            train_iter_dataset = EpochAwareIterableDatasetWrapper(
                dataset=train,
                sampler=train_sampler,
                resume_epoch_batches=self.args.resume_epoch_batches,
                resumed_max_duration=self.args.max_duration,
            )

        loader_kwargs = {}
        if self.args.num_workers > 0:
            loader_kwargs["prefetch_factor"] = self.args.prefetch_factor

        train_dl = DataLoader(
            train_iter_dataset,
            batch_size=None,
            num_workers=self.args.num_workers,
            persistent_workers=False,
            pin_memory=self.args.pin_memory,
            worker_init_fn=worker_init_fn,
            **loader_kwargs,
        )

        return train_dl

    def valid_dataloaders(self, cuts_valid: CutSet) -> DataLoader:
        transforms = []
        if self.args.concatenate_cuts:
            transforms = [
                CutConcatenate(
                    duration_factor=self.args.duration_factor, gap=self.args.gap
                )
            ] + transforms

        logging.info("About to create dev dataset")

        validate = K2SpeechRecognitionDataset(
            cut_transforms=transforms,
            input_strategy=self._input_strategy(),
            return_cuts=self.args.return_cuts,
        )

        valid_sampler = DynamicBucketingSampler(
            cuts_valid,
            max_duration=self.args.valid_max_duration or self.args.max_duration,
            shuffle=False,
            quadratic_duration=getattr(self.args, "quadratic_duration", None),
            world_size=1,
            rank=0,
        )

        valid_iter_dataset = IterableDatasetWrapper(
                                dataset=validate,
                                sampler=valid_sampler,
                             )

        logging.info("About to create dev dataloader")
        valid_dl = DataLoader(
            valid_iter_dataset,
            batch_size=None,
            num_workers=self.args.valid_num_workers,
            persistent_workers=False,
            pin_memory=self.args.pin_memory,
        )

        return valid_dl

    def test_dataloaders(self, cuts: CutSet) -> DataLoader:
        logging.debug("About to create test dataset")
        test = K2SpeechRecognitionDataset(
            input_strategy=self._input_strategy(),
            return_cuts=self.args.return_cuts,
        )

        sampler = DynamicBucketingSampler(
            cuts,
            max_duration=self.args.max_duration,
            shuffle=False,
            quadratic_duration=getattr(self.args, "quadratic_duration", None),
            world_size=1,
            rank=0,
        )

        test_iter_dataset = IterableDatasetWrapper(
                                dataset=test,
                                sampler=sampler,
                             )

        logging.debug("About to create test dataloader")
        test_dl = DataLoader(
            test_iter_dataset,
            batch_size=None,
            num_workers=self.args.num_workers,
        )
        return test_dl

    def _input_strategy(self):
        """Construct the requested Lhotse input adapter.

        Zipformer training historically hard-coded Fbank even though the CLI
        exposed ``AudioSamples``.  WavLM needs the raw waveform path, while the
        existing Zipformer recipes must keep their effective Fbank default.
        """
        name = str(self.args.input_strategy).strip().lower()
        if name in {"fbank", "ontheflyfeatures", "on_the_fly_features"}:
            return OnTheFlyFeatures(
                Fbank(),
                wave_transforms=[_downmix_to_mono],
            )
        if name in {"audiosamples", "audio", "waveform", "raw"}:
            return AudioSamples(mono_downmix=True)
        if name in {"precomputedfeatures", "precomputed", "features"}:
            return PrecomputedFeatures()
        raise ValueError(
            f"Unsupported --input-strategy={self.args.input_strategy!r}; "
            "expected Fbank, AudioSamples, or PrecomputedFeatures"
        )


    '''
    @lru_cache()
    def train_all_shuf_cuts(self) -> CutSet:
        logging.info(
            "About to get the shuffled train cuts"
        )
        
        return CutSet.from_shar(
            fields={
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/cuts.000000.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/cuts.000001.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/cuts.000002.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/cuts.000003.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/cuts.000004.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/cuts.000005.jsonl.gz",],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/recording.000000.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/recording.000001.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/recording.000002.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/recording.000003.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/recording.000004.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/librispeech/shar_clean/train_all/recording.000005.tar",]
            },
            split_for_dataloading=True,
            shuffle_shards=True,
            stateful_shuffle=True
        )
    '''
    @lru_cache()
    def train_all_shuf_cuts(self) -> CutSet:
        logging.info(
            "About to get the shuffled train cuts of all languages"
        )
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/train_datasets'
        cuts = sorted(glob(os.path.join(data_path,'cuts*')))
        recordings =  sorted(glob(os.path.join(data_path,'recording*')))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            },
            split_for_dataloading=True,
            shuffle_shards=True,
            stateful_shuffle=True,
            ).repeat()

    @lru_cache()
    def train_all_unsup_cuts(self) -> CutSet:
        logging.info(
            "About to get the unsupervised train cuts of all languages"
        )
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/unsup_train_filtered'
        cuts = sorted(glob(os.path.join(data_path,'cuts*')))
        recordings =  sorted(glob(os.path.join(data_path,'recording*')))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            },
            split_for_dataloading=True,
            shuffle_shards=True,
            stateful_shuffle=True,
            ).repeat()
    
    @lru_cache()
    def train_all_shuf_cuts_25(self) -> CutSet:
        logging.info(
            "About to get the shuffled 25% train cuts of all languages"
        )
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/train_datasets_25'
        cuts = sorted(glob(os.path.join(data_path,'cuts*')))
        recordings =  sorted(glob(os.path.join(data_path,'recording*')))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            },
            split_for_dataloading=True,
            shuffle_shards=True,
            stateful_shuffle=True,
            ).repeat()

    @lru_cache()
    def train_all_shuf_cuts_50(self) -> CutSet:
        logging.info(
            "About to get the shuffled 50% train cuts of all languages"
        )
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/train_datasets_50'
        cuts = sorted(glob(os.path.join(data_path,'cuts*')))
        recordings =  sorted(glob(os.path.join(data_path,'recording*')))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            },
            split_for_dataloading=True,
            shuffle_shards=True,
            stateful_shuffle=True,
            ).repeat()

    @lru_cache()
    def train_all_shuf_cuts_75(self) -> CutSet:
        logging.info(
            "About to get the shuffled 75% train cuts of all languages"
        )
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/train_datasets_75'
        cuts = sorted(glob(os.path.join(data_path,'cuts*')))
        recordings =  sorted(glob(os.path.join(data_path,'recording*')))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            },
            split_for_dataloading=True,
            shuffle_shards=True,
            stateful_shuffle=True,
            ).repeat()
    
    @lru_cache()
    def train_clean_100_cuts(self) -> CutSet:
        logging.info("About to get val cuts")

        return CutSet.from_shar(
            {
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/train-clean-100/cuts.000000.jsonl.gz"],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/train-clean-100/recording.000000.tar"]
            }
        )
    '''
    @lru_cache()
    def train_clean_100_cuts(self) -> CutSet:
        logging.info("About to get val cuts")

        return CutSet.from_shar(
            {
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/cuts.000000.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/cuts.000001.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/cuts.000002.jsonl.gz","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/cuts.000003.jsonl.gz"],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/recording.000000.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/recording.000001.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/recording.000002.tar","/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/fleurs_merged/recording.000003.tar"]
            }
        )
    '''
    @lru_cache()
    def dev_clean_cuts(self) -> CutSet:
        logging.info("About to get val cuts")

        return CutSet.from_shar(
            {
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/dev-clean/cuts.000000.jsonl.gz"],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/dev-clean/recording.000000.tar"]
            }
        )

    @lru_cache()
    def dev_other_cuts(self) -> CutSet:
        logging.info("About to get val cuts")

        return CutSet.from_shar(
            {
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/dev-other/cuts.000000.jsonl.gz"],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/dev-other/recording.000000.tar"]
            }
        )

    @lru_cache()
    def test_clean_cuts(self) -> CutSet:
        logging.info("About to get test cuts")
        return CutSet.from_shar(
            {
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/test-clean/cuts.000000.jsonl.gz"],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/test-clean/recording.000000.tar"]
            }
        )

    @lru_cache()
    def test_ucla_cuts(self) -> CutSet:
        logging.info("About to get UCLA test cuts")
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/vox_angeles'
        cuts = sorted(glob(os.path.join(data_path,"**",'cuts*'),recursive=True))
        recordings =  sorted(glob(os.path.join(data_path,"**",'recording*'),recursive=True))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            }
        )

    @lru_cache()
    def test_other_cuts(self) -> CutSet:
        logging.info("About to get test cuts")
        return CutSet.from_shar(
            {
                "cuts": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/test-other/cuts.000000.jsonl.gz"],
                "recording": ["/scratch/lingjzhu_root/lingjzhu1/lingjzhu/datasets/clean/librispeech_shar/test-other/recording.000000.tar"]
            }
        )
    
    @lru_cache()
    def test_doreco_cuts(self) -> CutSet:
        logging.info("About to get doreco test cuts")
        data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/doreco_shar'
        cuts = sorted(glob(os.path.join(data_path,"**",'cuts*'),recursive=True))
        recordings =  sorted(glob(os.path.join(data_path,"**",'recording*'),recursive=True))
        
        return CutSet.from_shar(
            fields={
                "cuts": cuts,
                "recording": recordings
            }
        )

    @lru_cache()
    def test_aishell_cuts(self) -> CutSet:
        logging.info("About to get aishell test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/aishell_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/aishell_shar/test/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_mls_german_cuts(self) -> CutSet:
        logging.info("About to get mls german test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_german_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_german_shar/test/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_mls_italian_cuts(self) -> CutSet:
        logging.info("About to get mls italian test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_italian_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_italian_shar/test/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_mls_french_cuts(self) -> CutSet:
        logging.info("About to get mls french test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_french_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_french_shar/test/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_mls_spanish_cuts(self) -> CutSet:
        logging.info("About to get mls spanish test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_spanish_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_spanish_shar/test/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_mls_portuguese_cuts(self) -> CutSet:
        logging.info("About to get mls portuguese test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_portuguese_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_portuguese_shar/test/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_mls_dutch_cuts(self) -> CutSet:
        logging.info("About to get mls dutch test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_dutch_shar/test/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/compressed_datasets/mls_dutch_shar/test/recording.000000.tar']
            }
        )
    
    
    @lru_cache()
    def test_buckeye_cuts(self) -> CutSet:
        logging.info("About to get buckeye test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/multilingual/buckeye_shar/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/multilingual/buckeye_shar/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_l2_arctic_cuts(self) -> CutSet:
        logging.info("About to get l2_arctic test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/l2arctic_shar/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/l2arctic_shar/recording.000000.tar']
            }
        )
    
    
    @lru_cache()
    def test_l2_arctic_preceived_cuts(self) -> CutSet:
        logging.info("About to get l2_arctic_perceived test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/l2arctic_perceived_shar/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/l2arctic_perceived_shar/recording.000000.tar']
            }
        )

    @lru_cache()
    def test_azerbaijani_cuts(self) -> CutSet:
        logging.info("About to get azerbaijani test cuts")
         
        return CutSet.from_shar(
            fields={
                "cuts": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/Q138-aze-shar/cuts.000000.jsonl.gz'],
                "recording": ['/scratch/lingjzhu_root/lingjzhu1/lingjzhu/Q138-aze-shar/recording.000000.tar']
            }
        )
    
if __name__ == "__main__":

    logging.info(
        "About to get the shuffled train cuts of all languages")

    data_path = '/scratch/lingjzhu_root/lingjzhu1/lingjzhu/clean_train_datasets'
    cuts = sorted(glob(os.path.join(data_path,'cuts*')))
    recordings =  sorted(glob(os.path.join(data_path,'recording*')))

    cutset = CutSet.from_shar(
        fields={
            "cuts": cuts,
            "recording": recordings
        },
        split_for_dataloading=True,
        shuffle_shards=True,
        stateful_shuffle=True,
    )
        
    cutset.describe()
