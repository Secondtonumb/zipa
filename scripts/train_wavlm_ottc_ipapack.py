#!/usr/bin/env python3
"""Fine-tune IF-MDD-style WavLM + OTTC directly on IPA Pack++ SHAR."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


ZIPA_ROOT = Path(__file__).resolve().parents[1]
IFMDD_ROOT = Path("/work/gm64/m64000/IF-MDD")
DEFAULT_INIT = (
    IFMDD_ROOT
    / "exp_l2arctic_ipa_fullft_ottc_clean_20260708"
    / "monophone"
    / "wavlm_large_PhnMonoSSL_l2arctic_ipa_monoottc_fullft_from10ms"
    / "save"
    / "CKPT+060_content_PER_24.1661_MDDF1_0.9599.ckpt"
)

sys.path.insert(0, str(ZIPA_ROOT / "zipformer_crctc"))
sys.path.insert(0, str(ZIPA_ROOT / "icefall"))
sys.path.insert(0, str(IFMDD_ROOT))

from asr_datamodule import MultilingualAsrDataModule  # noqa: E402
from ifmdd_losses import batched_ottc_loss_bucketized, make_ottc_inputs  # noqa: E402
from score_phone_predictions import write_phone_scores  # noqa: E402
from speechbrain.lobes.models.VanillaNN import VanillaNN  # noqa: E402
from speechbrain.nnet.linear import Linear  # noqa: E402
from trainer.AutoSSLoader import AutoSSLLoader  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-shar-dir", required=True)
    parser.add_argument("--valid-shar-dir", required=True)
    parser.add_argument(
        "--bpe-model",
        type=Path,
        default=ZIPA_ROOT / "ipa_simplified/unigram_127.model",
    )
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT)
    parser.add_argument(
        "--wavlm-cache",
        type=Path,
        default=IFMDD_ROOT / "pretrained_models",
    )
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--start-epoch", type=int, default=1)
    parser.add_argument("--max-duration", type=float, default=160.0)
    parser.add_argument("--quadratic-duration", type=float, default=25.0)
    parser.add_argument("--num-buckets", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--valid-num-workers", type=int, default=1)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-valid-batches", type=int, default=0)
    parser.add_argument("--head-lr", type=float, default=1.0e-4)
    parser.add_argument("--wavlm-lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--accum-grad", type=int, default=1)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-every-batches", type=int, default=5000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--freeze-wavlm", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--freeze-feature-extractor",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


class WavLMOTTC(nn.Module):
    """The content branch of IF-MDD PhnMonoSSL with its learned OTTC measure."""

    def __init__(
        self,
        wavlm_cache: Path,
        vocab_size: int,
        freeze_wavlm: bool,
        freeze_feature_extractor: bool,
    ) -> None:
        super().__init__()
        self.perceived_ssl = AutoSSLLoader(
            model_name="wavlm_large",
            freeze=freeze_wavlm,
            freeze_feature_extractor=freeze_feature_extractor,
            save_path=str(wavlm_cache),
            output_all_hiddens=False,
        )
        self.enc = nn.Sequential(
            VanillaNN(
                input_shape=[None, None, 1024],
                activation=nn.LeakyReLU,
                dnn_blocks=2,
                dnn_neurons=384,
            ),
            nn.LayerNorm(384),
        )
        self.ctc_lin = Linear(input_size=384, n_neurons=vocab_size)
        self.lm_weight = Linear(input_size=384, n_neurons=1)

    def forward(
        self, waveforms: torch.Tensor, sample_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.perceived_ssl(waveforms)
        encoded = self.enc(features)
        logits = self.ctc_lin(encoded)
        weight_logits = self.lm_weight(encoded).squeeze(-1)
        output_lengths = torch.floor(
            sample_lengths.to(logits.device).float()
            / waveforms.size(1)
            * logits.size(1)
        ).long()
        output_lengths = output_lengths.clamp(min=1, max=logits.size(1))
        return logits, weight_logits, output_lengths


def _load_component(module: nn.Module, state: dict[str, Any], prefix: str) -> int:
    component = {
        key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)
    }
    incompatible = module.load_state_dict(component, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Initialization mismatch for {prefix}: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    return len(component)


def initialize_from_ipa_checkpoint(
    model: WavLMOTTC,
    checkpoint: Path,
    tokenizer: spm.SentencePieceProcessor,
) -> dict[str, Any]:
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Missing SpeechBrain checkpoint directory: {checkpoint}")
    label_encoder = checkpoint.parent / "label_encoder.txt"
    if not label_encoder.is_file():
        raise FileNotFoundError(f"Missing checkpoint label encoder: {label_encoder}")
    label_map = {}
    for line in label_encoder.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"'(.*)' => ([0-9]+)", line.strip())
        if match:
            label_map[int(match.group(2))] = match.group(1)
    mismatches = [
        (idx, label_map.get(idx), tokenizer.id_to_piece(idx))
        for idx in range(4, tokenizer.get_piece_size())
        if label_map.get(idx) != tokenizer.id_to_piece(idx)
    ]
    if mismatches:
        raise ValueError(
            f"IPA phone order mismatch in {label_encoder}: {mismatches[:5]}"
        )

    ssl_state = torch.load(
        checkpoint / "perceived_ssl.ckpt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    ssl_incompatible = model.perceived_ssl.load_state_dict(ssl_state, strict=True)
    if ssl_incompatible.missing_keys or ssl_incompatible.unexpected_keys:
        raise RuntimeError(f"WavLM initialization mismatch: {ssl_incompatible}")
    del ssl_state

    model_state = torch.load(
        checkpoint / "model.ckpt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    if any(key.startswith("2.") for key in model_state):
        lm_weight_prefix = "2."
    elif any(key.startswith("7.") for key in model_state):
        lm_weight_prefix = "7."
    else:
        raise ValueError("Could not locate the OTTC frame-weight head in model.ckpt")
    report = {
        "checkpoint": str(checkpoint.resolve()),
        "perceived_ssl_tensors": len(model.perceived_ssl.state_dict()),
        "enc_tensors": _load_component(model.enc, model_state, "0."),
        "ctc_lin_tensors": _load_component(model.ctc_lin, model_state, "1."),
        "lm_weight_tensors": _load_component(
            model.lm_weight, model_state, lm_weight_prefix
        ),
        "lm_weight_source_prefix": lm_weight_prefix,
        "label_policy": (
            "IDs 4..126 were verified against the IPA Pack SentencePiece model. "
            f"Checkpoint ID 3 is {label_map.get(3)!r}; IPA Pack ID 3 is "
            f"{tokenizer.id_to_piece(3)!r}."
        ),
    }
    return report


def make_data_module(args: argparse.Namespace) -> MultilingualAsrDataModule:
    data_args = argparse.Namespace(
        max_shards=args.max_shards,
        input_strategy="AudioSamples",
        concatenate_cuts=False,
        duration_factor=1.0,
        gap=3.0,
        enable_spec_aug=False,
        spec_aug_time_warp_factor=80,
        bucketing_sampler=True,
        max_duration=args.max_duration,
        quadratic_duration=args.quadratic_duration,
        shuffle=True,
        drop_last=False,
        num_buckets=args.num_buckets,
        return_cuts=True,
        num_workers=args.num_workers,
        valid_num_workers=args.valid_num_workers,
    )
    return MultilingualAsrDataModule(data_args)


def encode_targets(
    tokenizer: spm.SentencePieceProcessor, texts: list[str], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, list[list[int]]]:
    sequences = tokenizer.encode(texts, out_type=int)
    lengths = torch.tensor([len(seq) for seq in sequences], device=device)
    tensors = [torch.tensor(seq, device=device) for seq in sequences]
    padded = nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0)
    return padded, lengths, sequences


def ottc_loss(
    logits: torch.Tensor,
    weight_logits: torch.Tensor,
    output_lengths: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    frame_weights, target_weights, frame_mask, one_hot = make_ottc_inputs(
        logits=logits,
        input_lengths=output_lengths,
        targets=targets,
        target_lengths=target_lengths,
        weight_logits=weight_logits,
    )
    loss = batched_ottc_loss_bucketized(
        logits=logits,
        targets=one_hot,
        frame_weights=frame_weights,
        target_weights=target_weights,
        frame_mask=frame_mask,
        target_mask=target_weights > 0,
    )
    return loss / logits.size(0)


def greedy_decode(logits: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    predictions = []
    for row, length in zip(logits.argmax(dim=-1), lengths):
        collapsed = torch.unique_consecutive(row[: int(length)]).tolist()
        predictions.append([token for token in collapsed if token != 0])
    return predictions


def edit_counts(reference: list[int], hypothesis: list[int]) -> Counter:
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
    return Counter(errors=dp[-1][-1], reference=len(reference))


def ids_to_phone_tokens(
    tokenizer: spm.SentencePieceProcessor, ids: list[int]
) -> list[str]:
    # Match the IF-MDD label space: 0..3 are control symbols, 4..126 are IPA.
    return [tokenizer.id_to_piece(idx) for idx in ids if idx >= 4]


@torch.inference_mode()
def validate(
    model: nn.Module,
    dataloader,
    tokenizer: spm.SentencePieceProcessor,
    device: torch.device,
    max_batches: int,
    output_dir: Path,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    loss_count = 0
    totals = Counter()
    rows = []
    for batch_index, batch in enumerate(dataloader):
        waveforms = batch["inputs"].to(device)
        sample_lengths = batch["supervisions"]["num_samples"].to(device)
        targets, target_lengths, references = encode_targets(
            tokenizer, batch["supervisions"]["text"], device
        )
        logits, weight_logits, output_lengths = model(waveforms, sample_lengths)
        loss_sum += float(
            ottc_loss(
                logits, weight_logits, output_lengths, targets, target_lengths
            ).cpu()
        )
        loss_count += 1
        hypotheses = greedy_decode(logits, output_lengths)
        cuts = batch["supervisions"]["cut"]
        for cut, reference, hypothesis in zip(cuts, references, hypotheses):
            totals.update(edit_counts(reference, hypothesis))
            rows.append(
                {
                    "cut_id": cut.id,
                    "ref_phones": ids_to_phone_tokens(tokenizer, reference),
                    "hyp_phones": ids_to_phone_tokens(tokenizer, hypothesis),
                }
            )
        if max_batches and batch_index + 1 >= max_batches:
            break
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_predictions = output_dir / f"predictions.rank_{rank:03d}.jsonl"
    with rank_predictions.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    aggregate = torch.tensor(
        [
            loss_sum,
            loss_count,
            totals["errors"],
            totals["reference"],
            len(rows),
        ],
        dtype=torch.float64,
        device=device,
    )
    if distributed:
        dist.all_reduce(aggregate)
        dist.barrier()

    phone_per = 0.0
    if rank == 0:
        all_rows = []
        for item_rank in range(world_size):
            item_path = output_dir / f"predictions.rank_{item_rank:03d}.jsonl"
            with item_path.open(encoding="utf-8") as stream:
                all_rows.extend(json.loads(line) for line in stream if line.strip())
        phone_per = float(write_phone_scores(all_rows, output_dir)["per"])
    phone_per_tensor = torch.tensor(phone_per, dtype=torch.float64, device=device)
    if distributed:
        dist.broadcast(phone_per_tensor, src=0)

    values = aggregate.tolist()
    return {
        "loss": values[0] / max(values[1], 1),
        "token_error_rate": 100.0 * values[2] / max(values[3], 1),
        "token_errors": int(values[2]),
        "reference_tokens": int(values[3]),
        "ipa_phone_per_mpd_eval_v4_style": float(phone_per_tensor.item()),
        "utterances": int(values[4]),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    args: argparse.Namespace,
    *,
    epoch_complete: bool,
    batch_in_epoch: int = 0,
) -> None:
    unwrapped_model = model.module if isinstance(model, DistributedDataParallel) else model
    torch.save(
        {
            "model": unwrapped_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "epoch_complete": epoch_complete,
            "batch_in_epoch": batch_in_epoch,
            "args": vars(args),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl")
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s %(levelname)s rank={rank} %(message)s",
    )
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if rank == 0:
        args.exp_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    device = (
        torch.device("cuda", local_rank)
        if distributed
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if distributed:
        torch.cuda.set_device(device)

    tokenizer = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    if tokenizer.get_piece_size() != 127 or tokenizer.piece_to_id("<blk>") != 0:
        raise ValueError("Expected the 127-token IPA Pack++ tokenizer with blank ID 0")

    model = WavLMOTTC(
        wavlm_cache=args.wavlm_cache,
        vocab_size=tokenizer.get_piece_size(),
        freeze_wavlm=args.freeze_wavlm,
        freeze_feature_extractor=args.freeze_feature_extractor,
    )
    init_report = initialize_from_ipa_checkpoint(
        model, args.init_checkpoint, tokenizer
    )
    if rank == 0:
        (args.exp_dir / "init_report.json").write_text(
            json.dumps(init_report, ensure_ascii=False, indent=2) + "\n"
        )
    model.to(device)

    ssl_parameters = [p for p in model.perceived_ssl.parameters() if p.requires_grad]
    head_parameters = [
        p
        for module in [model.enc, model.ctc_lin, model.lm_weight]
        for p in module.parameters()
        if p.requires_grad
    ]
    parameter_groups = [{"params": head_parameters, "lr": args.head_lr}]
    if ssl_parameters:
        parameter_groups.append({"params": ssl_parameters, "lr": args.wavlm_lr})
    optimizer = torch.optim.AdamW(
        parameter_groups, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=args.use_fp16 and device.type == "cuda"
    )
    start_epoch = args.start_epoch
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + int(
            state.get("epoch_complete", True)
        )
        if not state.get("epoch_complete", True):
            logging.warning(
                "Resuming weights from incomplete epoch=%s batch=%s; "
                "the streaming SHAR iterator restarts that epoch from its beginning.",
                state["epoch"],
                state.get("batch_in_epoch", 0),
            )
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            find_unused_parameters=True,
        )

    data_module = make_data_module(args)
    train_cuts = data_module.cuts_from_shar_dirs(args.train_shar_dir, shuffle=True)
    valid_cuts = data_module.cuts_from_shar_dirs(args.valid_shar_dir, shuffle=False)
    metrics_path = args.exp_dir / "metrics.jsonl"

    for epoch in range(start_epoch, args.num_epochs + 1):
        train_loader = data_module.train_dataloaders(train_cuts)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_losses = []
        join_context = (
            model.join()
            if isinstance(model, DistributedDataParallel)
            else nullcontext()
        )
        with join_context:
            for batch_index, batch in enumerate(train_loader):
                waveforms = batch["inputs"].to(device)
                sample_lengths = batch["supervisions"]["num_samples"].to(device)
                targets, target_lengths, _ = encode_targets(
                    tokenizer, batch["supervisions"]["text"], device
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=args.use_fp16 and device.type == "cuda",
                ):
                    logits, weight_logits, output_lengths = model(
                        waveforms, sample_lengths
                    )
                    loss = ottc_loss(
                        logits,
                        weight_logits,
                        output_lengths,
                        targets,
                        target_lengths,
                    )
                    scaled_loss = loss / args.accum_grad
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite OTTC loss at epoch={epoch}, batch={batch_index}"
                    )
                scaler.scale(scaled_loss).backward()
                if (batch_index + 1) % args.accum_grad == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                train_losses.append(float(loss.detach().cpu()))
                if (batch_index + 1) % args.log_interval == 0 or batch_index == 0:
                    allocated_gb = (
                        torch.cuda.memory_allocated(device) / 1.0e9
                        if device.type == "cuda"
                        else 0.0
                    )
                    reserved_gb = (
                        torch.cuda.max_memory_reserved(device) / 1.0e9
                        if device.type == "cuda"
                        else 0.0
                    )
                    logging.info(
                        "epoch=%d batch=%d ottc_loss=%.6f waveforms=%s frames=%s "
                        "targets=%s gpu_allocated_gb=%.2f gpu_max_reserved_gb=%.2f",
                        epoch,
                        batch_index + 1,
                        train_losses[-1],
                        tuple(waveforms.shape),
                        tuple(logits.shape),
                        tuple(targets.shape),
                        allocated_gb,
                        reserved_gb,
                    )
                if args.max_train_batches and batch_index + 1 >= args.max_train_batches:
                    break
                if (
                    rank == 0
                    and args.save_every_batches
                    and (batch_index + 1) % args.save_every_batches == 0
                ):
                    step_checkpoint = args.exp_dir / "checkpoint-latest-step.pt"
                    temporary_checkpoint = args.exp_dir / ".checkpoint-latest-step.tmp"
                    save_checkpoint(
                        temporary_checkpoint,
                        model,
                        optimizer,
                        scaler,
                        epoch,
                        args,
                        epoch_complete=False,
                        batch_in_epoch=batch_index + 1,
                    )
                    temporary_checkpoint.replace(step_checkpoint)
                    logging.info(
                        "Saved recoverable step checkpoint: %s",
                        step_checkpoint,
                    )
        if train_losses and len(train_losses) % args.accum_grad:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        valid_loader = data_module.valid_dataloaders(valid_cuts)
        valid_dir = args.exp_dir / f"valid_epoch_{epoch:03d}"
        validation = validate(
            model,
            valid_loader,
            tokenizer,
            device,
            args.max_valid_batches,
            valid_dir,
        )
        train_aggregate = torch.tensor(
            [sum(train_losses), len(train_losses)],
            dtype=torch.float64,
            device=device,
        )
        if distributed:
            dist.all_reduce(train_aggregate)
        metrics = {
            "epoch": epoch,
            "train_ottc_loss": (
                train_aggregate[0] / train_aggregate[1].clamp_min(1)
            ).item(),
            **validation,
        }
        if rank == 0:
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            logging.info("epoch summary: %s", json.dumps(metrics, ensure_ascii=False))
            epoch_checkpoint = args.exp_dir / f"epoch-{epoch:03d}.pt"
            save_checkpoint(
                epoch_checkpoint,
                model,
                optimizer,
                scaler,
                epoch,
                args,
                epoch_complete=True,
                batch_in_epoch=len(train_losses),
            )
            latest_checkpoint = args.exp_dir / "checkpoint-latest.pt"
            latest_checkpoint.unlink(missing_ok=True)
            latest_checkpoint.symlink_to(epoch_checkpoint.name)
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
