# Copyright    2021-2023  Xiaomi Corp.        (authors: Fangjun Kuang,
#                                                       Wei Kang,
#                                                       Zengwei Yao)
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
import logging
from typing import Optional, Tuple

import k2
import torch
import torch.nn as nn
from encoder_interface import EncoderInterface
from ifmdd_losses import (
    CTCLossWithLabelPriors,
    batched_ordered_multilabel_loss,
    batched_ottc_loss_bucketized,
    expand_subphonetic_targets,
    make_ottc_inputs,
    pad_flat_targets,
    topology_forward_sum_loss,
)
from scaling import ScaledLinear

from icefall.utils import add_sos, make_pad_mask
from spec_augment import SpecAugment, time_warp


class AsrModel(nn.Module):
    def __init__(
        self,
        encoder_embed: nn.Module,
        encoder: EncoderInterface,
        decoder: Optional[nn.Module] = None,
        joiner: Optional[nn.Module] = None,
        attention_decoder: Optional[nn.Module] = None,
        encoder_dim: int = 384,
        decoder_dim: int = 512,
        vocab_size: int = 500,
        use_transducer: bool = True,
        use_ctc: bool = False,
        use_attention_decoder: bool = False,
        use_ctc_hybrid_head: bool = False,
        ctc_loss_type: str = "ctc",
        label_prior_scale: float = 0.3,
        label_prior_momentum: float = 0.9,
        intermediate_ottc_position: str = "none",
        subphonetic_topology: str = "s3_t2_star_star",
        topology_forward_scale: float = 1.0,
        diacritic_head_num_labels: int = 0,
    ):
        """A joint CTC & Transducer ASR model.

        - Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks (http://imagine.enpc.fr/~obozinsg/teaching/mva_gm/papers/ctc.pdf)
        - Sequence Transduction with Recurrent Neural Networks (https://arxiv.org/pdf/1211.3711.pdf)
        - Pruned RNN-T for fast, memory-efficient ASR training (https://arxiv.org/pdf/2206.13236.pdf)

        Args:
          encoder_embed:
            It is a Convolutional 2D subsampling module. It converts
            an input of shape (N, T, idim) to an output of of shape
            (N, T', odim), where T' = (T-3)//2-2 = (T-7)//2.
          encoder:
            It is the transcription network in the paper. Its accepts
            two inputs: `x` of (N, T, encoder_dim) and `x_lens` of shape (N,).
            It returns two tensors: `logits` of shape (N, T, encoder_dim) and
            `logit_lens` of shape (N,).
          decoder:
            It is the prediction network in the paper. Its input shape
            is (N, U) and its output shape is (N, U, decoder_dim).
            It should contain one attribute: `blank_id`.
            It is used when use_transducer is True.
          joiner:
            It has two inputs with shapes: (N, T, encoder_dim) and (N, U, decoder_dim).
            Its output shape is (N, T, U, vocab_size). Note that its output contains
            unnormalized probs, i.e., not processed by log-softmax.
            It is used when use_transducer is True.
          use_transducer:
            Whether use transducer head. Default: True.
          use_ctc:
            Whether use CTC head. Default: False.
          use_attention_decoder:
            Whether use attention-decoder head. Default: False.
        """
        super().__init__()

        assert (
            use_transducer or use_ctc
        ), f"At least one of them should be True, but got use_transducer={use_transducer}, use_ctc={use_ctc}"

        assert isinstance(encoder, EncoderInterface), type(encoder)

        self.encoder_embed = encoder_embed
        self.encoder = encoder
        self.intermediate_ottc_position = intermediate_ottc_position
        self.intermediate_ottc_stack_idx = -1
        self.intermediate_ottc_layer_idx = -1

        self.use_transducer = use_transducer
        if use_transducer:
            # Modules for Transducer head
            assert decoder is not None
            assert hasattr(decoder, "blank_id")
            assert joiner is not None

            self.decoder = decoder
            self.joiner = joiner

            self.simple_am_proj = ScaledLinear(
                encoder_dim, vocab_size, initial_scale=0.25
            )
            self.simple_lm_proj = ScaledLinear(
                decoder_dim, vocab_size, initial_scale=0.25
            )
        else:
            assert decoder is None
            assert joiner is None

        self.use_ctc = use_ctc
        self.ctc_loss_type = ctc_loss_type
        self.subphonetic_topology = subphonetic_topology
        self.topology_forward_scale = float(topology_forward_scale)
        self.diacritic_head_num_labels = int(diacritic_head_num_labels)
        if use_ctc:
            # Modules for CTC head
            ctc_output_size = (
                1 + (vocab_size - 1) * 3
                if ctc_loss_type == "subphonetic_ottc"
                else vocab_size
            )
            self.ctc_output = nn.Sequential(
                nn.Dropout(p=0.1),
                nn.Linear(encoder_dim, ctc_output_size),
                nn.LogSoftmax(dim=-1),
            )
            if ctc_loss_type in ("ottc", "crottc", "subphonetic_ottc"):
                self.ctc_weight_output = nn.Linear(encoder_dim, 1)
            if ctc_loss_type == "ctc_label_prior":
                self.ctc_label_prior_loss = CTCLossWithLabelPriors(
                    vocab_size=vocab_size,
                    blank=0,
                    prior_scaling_factor=label_prior_scale,
                    prior_momentum=label_prior_momentum,
                )
            if self.diacritic_head_num_labels > 0:
                if ctc_loss_type != "ottc":
                    raise ValueError(
                        "The diacritic multilabel head currently requires OTTC"
                    )
                self.diacritic_output = nn.Linear(
                    encoder_dim, self.diacritic_head_num_labels
                )

        if intermediate_ottc_position != "none":
            if not use_ctc or ctc_loss_type not in ("ctc", "crctc"):
                raise ValueError(
                    "Intermediate OTTC requires a final CTC or CR-CTC objective: "
                    "use_ctc=True and ctc_loss_type in {'ctc','crctc'}"
                )
            (
                self.intermediate_ottc_stack_idx,
                self.intermediate_ottc_layer_idx,
                global_layer,
            ) = self._resolve_intermediate_ottc_position(
                encoder, intermediate_ottc_position
            )
            probe_dim = encoder.encoder_dim[self.intermediate_ottc_stack_idx]
            self.intermediate_ottc_output = nn.Sequential(
                nn.Dropout(p=0.1),
                nn.Linear(probe_dim, vocab_size),
            )
            self.intermediate_ottc_weight_output = nn.Linear(probe_dim, 1)
            logging.info(
                "Intermediate OTTC position=%s global_layer=%s stack=%s "
                "layer=%s dim=%s downsampling=%s",
                intermediate_ottc_position,
                global_layer,
                self.intermediate_ottc_stack_idx,
                self.intermediate_ottc_layer_idx,
                probe_dim,
                encoder.downsampling_factor[self.intermediate_ottc_stack_idx],
            )
        self.use_ctc_hybrid_head = use_ctc_hybrid_head
        if use_ctc_hybrid_head:
            logging.info("Initializing CTC hybrid head")
            
            self.ctc_output = nn.Sequential(
                nn.Dropout(p=0.1),
                nn.Linear(encoder_dim, vocab_size-1),
                nn.LogSoftmax(dim=-1),
            )
            
            self.blank_pred = torch.nn.Sequential(
                            torch.nn.Tanh(), 
                            torch.nn.Dropout(p=0.1), 
                            torch.nn.Linear(encoder_dim, 1), 
                            torch.nn.LogSigmoid()
                            )
            

        self.use_attention_decoder = use_attention_decoder
        if use_attention_decoder:
            self.attention_decoder = attention_decoder
        else:
            assert attention_decoder is None

    @staticmethod
    def _resolve_intermediate_ottc_position(
        encoder: EncoderInterface, position: str
    ) -> Tuple[int, int, int]:
        """Map a depth fraction to a zero-based stack/layer location."""
        fractions = {
            "quarter": 0.25,
            "middle": 0.5,
            "three-quarter": 0.75,
        }
        if position not in fractions:
            raise ValueError(
                f"Unsupported intermediate OTTC position: {position}; "
                f"expected one of none,{','.join(fractions)}"
            )
        if not hasattr(encoder, "num_encoder_layers"):
            raise TypeError("Encoder does not expose num_encoder_layers")

        layer_counts = tuple(int(v) for v in encoder.num_encoder_layers)
        total_layers = sum(layer_counts)
        global_layer = int(round(total_layers * fractions[position]))
        global_layer = min(max(global_layer, 1), total_layers)
        layers_before = 0
        for stack_idx, count in enumerate(layer_counts):
            if global_layer <= layers_before + count:
                return stack_idx, global_layer - layers_before - 1, global_layer
            layers_before += count
        raise RuntimeError(
            f"Could not resolve position={position} in layers={layer_counts}"
        )

    def forward_encoder(
        self, x: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute encoder outputs.
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.

        Returns:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
        """
        # logging.info(f"Memory allocated at entry: {torch.cuda.memory_allocated() // 1000000}M")
        x, x_lens = self.encoder_embed(x, x_lens)
        # logging.info(f"Memory allocated after encoder_embed: {torch.cuda.memory_allocated() // 1000000}M")

        src_key_padding_mask = make_pad_mask(x_lens)
        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)

        encoder_out, encoder_out_lens = self.encoder(x, x_lens, src_key_padding_mask)

        encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
        assert torch.all(encoder_out_lens > 0), (x_lens, encoder_out_lens)

        return encoder_out, encoder_out_lens

    def forward_encoder_with_intermediate(
        self, x: torch.Tensor, x_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute final encoder output and the configured internal probe state."""
        if self.intermediate_ottc_position == "none":
            raise RuntimeError("Intermediate OTTC is disabled")
        if not hasattr(self.encoder, "forward_with_intermediate"):
            raise TypeError("Encoder does not support intermediate outputs")

        x, x_lens = self.encoder_embed(x, x_lens)
        src_key_padding_mask = make_pad_mask(x_lens)
        x = x.permute(1, 0, 2)
        (
            encoder_out,
            encoder_out_lens,
            intermediate,
            intermediate_lens,
        ) = self.encoder.forward_with_intermediate(
            x,
            x_lens,
            stack_idx=self.intermediate_ottc_stack_idx,
            layer_idx=self.intermediate_ottc_layer_idx,
            src_key_padding_mask=src_key_padding_mask,
        )
        encoder_out = encoder_out.permute(1, 0, 2)
        intermediate = intermediate.permute(1, 0, 2)
        assert torch.all(encoder_out_lens > 0)
        assert torch.all(intermediate_lens > 0)
        return (
            encoder_out,
            encoder_out_lens,
            intermediate,
            intermediate_lens,
        )

    def intermediate_ottc_log_probs(
        self, intermediate: torch.Tensor
    ) -> torch.Tensor:
        """Return log probabilities used for greedy probe evaluation."""
        if self.intermediate_ottc_position == "none":
            raise RuntimeError("Intermediate OTTC is disabled")
        return nn.functional.log_softmax(
            self.intermediate_ottc_output(intermediate), dim=-1
        )

    def forward_ctc(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          targets:
            Target Tensor of shape (sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
        """
        ctc_logits = self.ctc_output[:2](encoder_out)
        ctc_log_probs = nn.functional.log_softmax(ctc_logits, dim=-1)
        if self.ctc_loss_type in ("ottc", "subphonetic_ottc"):
            return self._forward_ottc(
                encoder_out,
                ctc_logits,
                encoder_out_lens,
                targets,
                target_lengths,
            )
        if self.ctc_loss_type == "ctc_label_prior":
            return self.ctc_label_prior_loss(
                log_probs=ctc_log_probs,
                targets=targets,
                input_lengths=encoder_out_lens,
                target_lengths=target_lengths,
                collect_priors=self.training,
            )
        return self._forward_torch_ctc(
            ctc_log_probs, encoder_out_lens, targets, target_lengths
        )

    @staticmethod
    def _forward_torch_ctc(log_probs, input_lengths, targets, target_lengths):
        return nn.functional.ctc_loss(
            log_probs=log_probs.permute(1, 0, 2),
            targets=targets.cpu(),
            input_lengths=input_lengths.cpu(),
            target_lengths=target_lengths.cpu(),
            reduction="sum",
            zero_infinity=True,
        )

    def _forward_ottc(
        self, encoder_out, logits, input_lengths, targets, target_lengths
    ):
        if self.ctc_loss_type == "subphonetic_ottc":
            phone_targets = targets
            phone_target_lengths = target_lengths
            targets, target_lengths = expand_subphonetic_targets(
                targets, target_lengths, num_states=3
            )
        ottc_loss = self._forward_ottc_with_weight_head(
            encoder_out,
            logits,
            input_lengths,
            targets,
            target_lengths,
            self.ctc_weight_output,
        )
        if self.ctc_loss_type != "subphonetic_ottc":
            return ottc_loss
        if self.topology_forward_scale <= 0.0:
            self.last_subphonetic_ottc_loss = ottc_loss.detach()
            self.last_topology_forward_loss = ottc_loss.detach().new_zeros(())
            return ottc_loss
        topology_loss = topology_forward_sum_loss(
            log_probs=nn.functional.log_softmax(logits, dim=-1),
            input_lengths=input_lengths,
            targets=phone_targets,
            target_lengths=phone_target_lengths,
            topology=self.subphonetic_topology,
            blank_id=0,
        )
        self.last_subphonetic_ottc_loss = ottc_loss.detach()
        self.last_topology_forward_loss = topology_loss.detach()
        return ottc_loss + self.topology_forward_scale * topology_loss

    @staticmethod
    def _forward_ottc_with_weight_head(
        encoder_out,
        logits,
        input_lengths,
        targets,
        target_lengths,
        weight_head,
    ):
        padded_targets = pad_flat_targets(targets, target_lengths)
        weight_logits = weight_head(encoder_out).squeeze(-1)
        frame_weights, target_weights, frame_mask, one_hot_targets = make_ottc_inputs(
            logits,
            input_lengths,
            padded_targets,
            target_lengths,
            weight_logits,
        )
        target_steps = torch.arange(
            padded_targets.size(1), device=logits.device
        ).unsqueeze(0)
        target_mask = target_steps < target_lengths.to(logits.device).unsqueeze(1)
        return batched_ottc_loss_bucketized(
            logits,
            one_hot_targets,
            frame_weights,
            target_weights,
            frame_mask,
            target_mask,
        )

    def forward_diacritic_ottc(
        self,
        encoder_out: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        diacritic_targets: torch.Tensor,
    ) -> torch.Tensor:
        """Predict phone-attached diacritics with OTTC's monotonic plan."""
        if self.diacritic_head_num_labels <= 0:
            return torch.empty(0, device=encoder_out.device)
        if diacritic_targets.ndim != 3:
            raise ValueError(
                f"Expected (N,L,K) diacritic targets, got {diacritic_targets.shape}"
            )

        device = encoder_out.device
        frame_steps = torch.arange(
            encoder_out.size(1), device=device
        ).unsqueeze(0)
        frame_mask = frame_steps < input_lengths.to(device).unsqueeze(1)
        weight_logits = self.ctc_weight_output(encoder_out).squeeze(-1)
        frame_weights = nn.functional.softmax(
            weight_logits.masked_fill(~frame_mask, -torch.inf), dim=1
        )

        target_steps = torch.arange(
            diacritic_targets.size(1), device=device
        ).unsqueeze(0)
        target_mask = target_steps < target_lengths.to(device).unsqueeze(1)
        target_weights = target_mask / target_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        return batched_ordered_multilabel_loss(
            logits=self.diacritic_output(encoder_out),
            targets=diacritic_targets.to(device),
            frame_weights=frame_weights,
            target_weights=target_weights,
            frame_mask=frame_mask,
            target_mask=target_mask,
        )

    def forward_cr_ctc(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        time_mask: Optional[torch.Tensor] = None,
        cr_loss_masked_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute CTC loss with consistency regularization loss.
        Args:
          encoder_out:
            Encoder output, of shape (2 * N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (2 * N,).
          targets:
            Target Tensor of shape (2 * sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
          time_mask:
            Downsampled time masks of shape (2 * N, T, 1).
          cr_loss_masked_scale:
            The loss scale used to scale up the cr_loss at masked positions.
        """
        # Compute the base CTC or OTTC loss on two augmented views.
        ctc_logits = self.ctc_output[:2](encoder_out)
        ctc_output = nn.functional.log_softmax(ctc_logits, dim=-1)
        if self.use_ctc_hybrid_head:
            blank_logprob = self.blank_pred(encoder_out) # (2 * N, T, 1)
            scale_prob = torch.clamp(1 - torch.exp(blank_logprob), min=1e-6)
            ctc_output = torch.log(scale_prob) + ctc_output
            ctc_output = torch.cat((blank_logprob,ctc_output), dim=-1).contiguous()
        
        if self.ctc_loss_type == "crottc":
            ctc_loss = self._forward_ottc(
                encoder_out,
                ctc_logits,
                encoder_out_lens,
                targets,
                target_lengths,
            )
        else:
            ctc_loss = self._forward_torch_ctc(
                ctc_output, encoder_out_lens, targets, target_lengths
            )
        
                
        # Compute consistency regularization loss
        exchanged_targets = ctc_output.detach().chunk(2, dim=0)
        exchanged_targets = torch.cat(
            [exchanged_targets[1], exchanged_targets[0]], dim=0
        )  # exchange: [x1, x2] -> [x2, x1]
        cr_loss = nn.functional.kl_div(
            input=ctc_output,
            target=exchanged_targets,
            reduction="none",
            log_target=True,
        )  # (2 * N, T, C)
        if time_mask is not None:
            assert time_mask.shape[:-1] == ctc_output.shape[:-1], (
                time_mask.shape, ctc_output.shape
            )
            masked_scale = time_mask * (cr_loss_masked_scale - 1) + 1
            # e.g., if cr_loss_masked_scale = 3, scales at masked positions are 3,
            # scales at unmasked positions are 1
            cr_loss = cr_loss * masked_scale  # scaling up masked positions
        length_mask = make_pad_mask(encoder_out_lens).unsqueeze(-1)
        cr_loss = cr_loss.masked_fill(length_mask, 0.0).sum()

        return ctc_loss, cr_loss

    def forward_transducer(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        y: k2.RaggedTensor,
        y_lens: torch.Tensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Transducer loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
        """
        # Now for the decoder, i.e., the prediction network
        blank_id = self.decoder.blank_id
        sos_y = add_sos(y, sos_id=blank_id)

        # sos_y_padded: [B, S + 1], start with SOS.
        sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id)

        # decoder_out: [B, S + 1, decoder_dim]
        decoder_out = self.decoder(sos_y_padded)

        # Note: y does not start with SOS
        # y_padded : [B, S]
        y_padded = y.pad(mode="constant", padding_value=0)

        y_padded = y_padded.to(torch.int64)
        boundary = torch.zeros(
            (encoder_out.size(0), 4),
            dtype=torch.int64,
            device=encoder_out.device,
        )
        boundary[:, 2] = y_lens
        boundary[:, 3] = encoder_out_lens

        lm = self.simple_lm_proj(decoder_out)
        am = self.simple_am_proj(encoder_out)

        # if self.training and random.random() < 0.25:
        #    lm = penalize_abs_values_gt(lm, 100.0, 1.0e-04)
        # if self.training and random.random() < 0.25:
        #    am = penalize_abs_values_gt(am, 30.0, 1.0e-04)

        with torch.cuda.amp.autocast(enabled=False):
            simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
                lm=lm.float(),
                am=am.float(),
                symbols=y_padded,
                termination_symbol=blank_id,
                lm_only_scale=lm_scale,
                am_only_scale=am_scale,
                boundary=boundary,
                reduction="sum",
                return_grad=True,
            )

        # ranges : [B, T, prune_range]
        ranges = k2.get_rnnt_prune_ranges(
            px_grad=px_grad,
            py_grad=py_grad,
            boundary=boundary,
            s_range=prune_range,
        )

        # am_pruned : [B, T, prune_range, encoder_dim]
        # lm_pruned : [B, T, prune_range, decoder_dim]
        am_pruned, lm_pruned = k2.do_rnnt_pruning(
            am=self.joiner.encoder_proj(encoder_out),
            lm=self.joiner.decoder_proj(decoder_out),
            ranges=ranges,
        )

        # logits : [B, T, prune_range, vocab_size]

        # project_input=False since we applied the decoder's input projections
        # prior to do_rnnt_pruning (this is an optimization for speed).
        logits = self.joiner(am_pruned, lm_pruned, project_input=False)

        with torch.cuda.amp.autocast(enabled=False):
            pruned_loss = k2.rnnt_loss_pruned(
                logits=logits.float(),
                symbols=y_padded,
                ranges=ranges,
                termination_symbol=blank_id,
                boundary=boundary,
                reduction="sum",
            )

        return simple_loss, pruned_loss

    def forward(
        self,
        x: torch.Tensor,
        x_lens: torch.Tensor,
        y: k2.RaggedTensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        use_cr_ctc: bool = False,
        use_spec_aug: bool = False,
        spec_augment: Optional[SpecAugment] = None,
        supervision_segments: Optional[torch.Tensor] = None,
        time_warp_factor: Optional[int] = 80,
        cr_loss_masked_scale: float = 1.0,
        diacritic_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
          use_cr_ctc:
            Whether use consistency-regularized CTC.
          use_spec_aug:
            Whether apply spec-augment manually, used only if use_cr_ctc is True.
          spec_augment:
            The SpecAugment instance that returns time masks,
            used only if use_cr_ctc is True.
          supervision_segments:
            An int tensor of shape ``(S, 3)``. ``S`` is the number of
            supervision segments that exist in ``features``.
            Used only if use_cr_ctc is True.
          time_warp_factor:
            Parameter for the time warping; larger values mean more warping.
            Set to ``None``, or less than ``1``, to disable.
            Used only if use_cr_ctc is True.
          cr_loss_masked_scale:
            The loss scale used to scale up the cr_loss at masked positions.

        Returns:
          Return the transducer losses, CTC loss, AED loss,
          consistency-regularization loss, intermediate OTTC loss, and
          diacritic OTTC loss in form
          ``(simple_loss, pruned_loss, ctc_loss, attention_decoder_loss,
          cr_loss, intermediate_ottc_loss, diacritic_loss)``.

        Note:
           Regarding am_scale & lm_scale, it will make the loss-function one of
           the form:
              lm_scale * lm_probs + am_scale * am_probs +
              (1-lm_scale-am_scale) * combined_probs
        """
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert y.num_axes == 2, y.num_axes

        assert x.size(0) == x_lens.size(0) == y.dim0, (x.shape, x_lens.shape, y.dim0)

        device = x.device

        if use_cr_ctc:
            assert self.use_ctc
            if use_spec_aug:
                assert spec_augment is not None and spec_augment.time_warp_factor < 1
                # Apply time warping before input duplicating
                assert supervision_segments is not None
                x = time_warp(
                    x,
                    time_warp_factor=time_warp_factor,
                    supervision_segments=supervision_segments,
                )
                # Independently apply frequency masking and time masking to the two copies
                x, time_mask = spec_augment(x.repeat(2, 1, 1))
                # time_mask: 1 for masked, 0 for unmasked
                time_mask = downsample_time_mask(time_mask, x.dtype)
            else:
                x = x.repeat(2, 1, 1)
                time_mask = None
            x_lens = x_lens.repeat(2)
            y = k2.ragged.cat([y, y], axis=0)

        # Compute encoder outputs
        if self.intermediate_ottc_position == "none":
            encoder_out, encoder_out_lens = self.forward_encoder(x, x_lens)
            intermediate = None
            intermediate_lens = None
        else:
            (
                encoder_out,
                encoder_out_lens,
                intermediate,
                intermediate_lens,
            ) = self.forward_encoder_with_intermediate(x, x_lens)

        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]

        if self.use_transducer:
            # Compute transducer loss
            simple_loss, pruned_loss = self.forward_transducer(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                y=y.to(device),
                y_lens=y_lens,
                prune_range=prune_range,
                am_scale=am_scale,
                lm_scale=lm_scale,
            )
            if use_cr_ctc:
                simple_loss = simple_loss * 0.5
                pruned_loss = pruned_loss * 0.5
        else:
            simple_loss = torch.empty(0)
            pruned_loss = torch.empty(0)

        if self.use_ctc:
            # Compute CTC loss
            targets = y.values
            if not use_cr_ctc:
                ctc_loss = self.forward_ctc(
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                    targets=targets,
                    target_lengths=y_lens,
                )
                cr_loss = torch.empty(0)
            else:
                ctc_loss, cr_loss = self.forward_cr_ctc(
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                    targets=targets,
                    target_lengths=y_lens,
                    time_mask=time_mask,
                    cr_loss_masked_scale=cr_loss_masked_scale,
                )
                ctc_loss = ctc_loss * 0.5
                cr_loss = cr_loss * 0.5
        else:
            ctc_loss = torch.empty(0)
            cr_loss = torch.empty(0)

        if self.diacritic_head_num_labels > 0:
            if use_cr_ctc:
                raise ValueError(
                    "Diacritic multilabel OTTC does not support CR duplication"
                )
            if diacritic_targets is None:
                raise ValueError("Missing diacritic targets for enabled head")
            diacritic_loss = self.forward_diacritic_ottc(
                encoder_out=encoder_out,
                input_lengths=encoder_out_lens,
                target_lengths=y_lens,
                diacritic_targets=diacritic_targets,
            )
        else:
            diacritic_loss = torch.empty(0)

        if self.intermediate_ottc_position != "none":
            assert intermediate is not None
            assert intermediate_lens is not None
            intermediate_logits = self.intermediate_ottc_output(intermediate)
            intermediate_ottc_loss = self._forward_ottc_with_weight_head(
                intermediate,
                intermediate_logits,
                intermediate_lens,
                targets,
                y_lens,
                self.intermediate_ottc_weight_output,
            )
            # CR-CTC duplicates every utterance to create two independently
            # augmented views. Average the auxiliary OTTC sum over those views,
            # matching the final CTC and CR losses above.
            if use_cr_ctc:
                intermediate_ottc_loss = intermediate_ottc_loss * 0.5
        else:
            intermediate_ottc_loss = torch.empty(0)

        if self.use_attention_decoder:
            attention_decoder_loss = self.attention_decoder.calc_att_loss(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                ys=y.to(device),
                ys_lens=y_lens.to(device),
            )
            if use_cr_ctc:
                attention_decoder_loss = attention_decoder_loss * 0.5
        else:
            attention_decoder_loss = torch.empty(0)

        return (
            simple_loss,
            pruned_loss,
            ctc_loss,
            attention_decoder_loss,
            cr_loss,
            intermediate_ottc_loss,
            diacritic_loss,
        )

    def finalize_label_priors(self) -> bool:
        if hasattr(self, "ctc_label_prior_loss"):
            return self.ctc_label_prior_loss.finalize_epoch()
        return False


def downsample_time_mask(time_mask: torch.Tensor, dtype: torch.dtype):
    """Downsample the time masks as in Zipformer.
    Args:
        time_mask: shape of (N, T)
    Returns:
        The downsampled time masks of shape (N, T', 1),
        where T' = ((T - 7) // 2 + 1) // 2
    """
    # Downsample the time masks as in Zipformer
    time_mask = time_mask.to(dtype).unsqueeze(dim=1)
    # as in conv-embed
    time_mask = nn.functional.max_pool1d(
        time_mask, kernel_size=3, stride=1, padding=0
    )  # T - 2
    time_mask = nn.functional.max_pool1d(
        time_mask, kernel_size=3, stride=2, padding=0
    )  # (T - 3) // 2
    time_mask = nn.functional.max_pool1d(
        time_mask, kernel_size=3, stride=1, padding=0
    )  # (T - 7) // 2
    # as in output-downsampling
    #time_mask = nn.functional.max_pool1d(
    #    time_mask, kernel_size=2, stride=1, padding=0, ceil_mode=True
    #)
    time_mask = time_mask.transpose(1, 2)  # (N * 2, T', 1)
    return time_mask
