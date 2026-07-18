# OTTC implementation adapted from IF-MDD's MIT-licensed ot_loss.py.
# SPDX-FileCopyrightText: 2024 Idiap Research Institute <contact@idiap.ch>
# SPDX-License-Identifier: MIT
"""Loss functions adapted from IF-MDD for ZipA CTC training."""

import math
from typing import Tuple

import k2
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


def batched_ottc_loss_bucketized(
    logits: Tensor,
    targets: Tensor,
    frame_weights: Tensor,
    target_weights: Tensor,
    frame_mask: Tensor,
    target_mask: Tensor,
) -> Tensor:
    """Compute IF-MDD's ordered 1-D optimal-transport cross-entropy loss."""
    device = logits.device
    frame_cdf = torch.cumsum(frame_weights, dim=1)
    target_cdf = torch.cumsum(target_weights, dim=1)
    merged_cdf = torch.sort(torch.cat([frame_cdf, target_cdf], dim=1), dim=1).values

    frame_bins = frame_mask.sum(dim=1, keepdim=True).to(torch.int64)
    target_bins = target_mask.sum(dim=1, keepdim=True).to(torch.int64)
    frame_indices = torch.vmap(torch.bucketize)(merged_cdf, frame_cdf)
    target_indices = torch.vmap(torch.bucketize)(merged_cdf, target_cdf)
    frame_indices = torch.minimum(frame_indices, frame_bins - 1)
    target_indices = torch.minimum(target_indices, target_bins - 1)

    batch_offsets = torch.arange(logits.size(0), device=device).unsqueeze(1)
    flat_frame_indices = (frame_indices + batch_offsets * logits.size(1)).flatten()
    flat_target_indices = (target_indices + batch_offsets * targets.size(1)).flatten()
    transport_weights = torch.diff(
        F.pad(merged_cdf, (1, 0), value=0.0), dim=1
    ).flatten()
    positive = transport_weights > 0

    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1, targets.size(-1))
    costs = F.cross_entropy(
        flat_logits[flat_frame_indices[positive]],
        flat_targets[flat_target_indices[positive]].float(),
        reduction="none",
    )
    return (transport_weights[positive] * costs).sum()


def make_ottc_inputs(
    logits: Tensor,
    input_lengths: Tensor,
    targets: Tensor,
    target_lengths: Tensor,
    weight_logits: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build normalized frame/label measures for ordered transport."""
    device = logits.device
    frame_steps = torch.arange(logits.size(1), device=device).unsqueeze(0)
    frame_mask = frame_steps < input_lengths.to(device).unsqueeze(1)
    frame_weights = F.softmax(
        weight_logits.masked_fill(~frame_mask, -torch.inf), dim=1
    )

    target_steps = torch.arange(targets.size(1), device=device).unsqueeze(0)
    target_mask = target_steps < target_lengths.to(device).unsqueeze(1)
    target_weights = target_mask / target_mask.sum(dim=1, keepdim=True).clamp_min(1)
    one_hot_targets = F.one_hot(
        targets.to(device).long(), num_classes=logits.size(-1)
    )
    return frame_weights, target_weights, frame_mask, one_hot_targets


def pad_flat_targets(targets: Tensor, target_lengths: Tensor) -> Tensor:
    """Convert concatenated CTC targets to a zero-padded batch."""
    sequences = []
    offset = 0
    for length in target_lengths.tolist():
        sequences.append(targets[offset : offset + length])
        offset += length
    return nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)


class CTCLossWithLabelPriors(nn.Module):
    """k2 CTC with IF-MDD-style EMA acoustic label priors."""

    def __init__(
        self,
        vocab_size: int,
        blank: int = 0,
        prior_scaling_factor: float = 0.3,
        prior_momentum: float = 0.9,
        output_beam: float = 10.0,
    ) -> None:
        super().__init__()
        self.blank = blank
        self.prior_scaling_factor = prior_scaling_factor
        self.prior_momentum = prior_momentum
        self.output_beam = output_beam
        self.register_buffer("log_priors", torch.zeros(1, vocab_size), persistent=True)
        self.register_buffer("ema_log_priors", torch.zeros(1, vocab_size), persistent=True)
        self.register_buffer("prior_initialized", torch.tensor(False), persistent=True)
        self.register_buffer("log_priors_sum", torch.empty(0), persistent=False)
        self.register_buffer("num_prior_frames", torch.zeros((), dtype=torch.long), persistent=False)

    def forward(
        self,
        log_probs: Tensor,
        targets: Tensor,
        input_lengths: Tensor,
        target_lengths: Tensor,
        collect_priors: bool,
    ) -> Tensor:
        """Accept `(N,T,C)` log probabilities and concatenated CTC targets."""
        if collect_priors:
            valid = [
                utterance[: int(length)]
                for utterance, length in zip(log_probs, input_lengths.tolist())
            ]
            flattened = torch.cat(valid, dim=0)
            batch_sum = torch.logsumexp(flattened, dim=0, keepdim=True).detach()
            if self.log_priors_sum.numel() == 0:
                self.log_priors_sum = batch_sum
            else:
                self.log_priors_sum = torch.logsumexp(
                    torch.stack([self.log_priors_sum, batch_sum], dim=-1), dim=-1
                )
            self.num_prior_frames += flattened.size(0)

        adjusted = log_probs
        if self.prior_initialized.item() and self.prior_scaling_factor > 0:
            adjusted = adjusted - self.prior_scaling_factor * self.log_priors

        padded_targets = pad_flat_targets(targets, target_lengths)
        supervision_segments, token_ids = self._encode_supervisions(
            padded_targets, target_lengths, input_lengths
        )
        graph = k2.ctc_graph(token_ids, modified=False, device=log_probs.device)
        dense_fsa = k2.DenseFsaVec(adjusted, supervision_segments)
        return k2.ctc_loss(
            decoding_graph=graph,
            dense_fsa_vec=dense_fsa,
            output_beam=self.output_beam,
            reduction="sum",
            use_double_scores=True,
        )

    @staticmethod
    def _encode_supervisions(targets, target_lengths, input_lengths):
        batch_size = targets.size(0)
        segments = torch.stack(
            [
                torch.arange(batch_size),
                torch.zeros(batch_size),
                input_lengths.cpu(),
            ],
            dim=1,
        ).to(torch.int32)
        indices = torch.argsort(segments[:, 2], descending=True)
        segments = segments[indices]
        lengths = target_lengths[indices].tolist()
        token_ids = [row[:length] for row, length in zip(targets[indices].tolist(), lengths)]
        return segments, token_ids

    @torch.no_grad()
    def finalize_epoch(self) -> bool:
        """Commit accumulated priors after one training epoch."""
        if self.log_priors_sum.numel() == 0 or self.num_prior_frames.item() == 0:
            return False

        counts = self.log_priors_sum.exp()
        frames = self.num_prior_frames.clone().to(counts.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            dist.all_reduce(frames, op=dist.ReduceOp.SUM)
        new_log_priors = counts.clamp_min(torch.finfo(counts.dtype).tiny).log()
        new_log_priors -= math.log(float(frames.item()))

        if not self.prior_initialized.item():
            self.ema_log_priors = new_log_priors
            self.prior_initialized.fill_(True)
        else:
            self.ema_log_priors = (
                self.prior_momentum * self.ema_log_priors
                + (1.0 - self.prior_momentum) * new_log_priors
            )
        self.log_priors = self.ema_log_priors.clone()
        self.log_priors_sum = torch.empty(0, device=counts.device)
        self.num_prior_frames.zero_()
        return True
