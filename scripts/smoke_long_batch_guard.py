#!/usr/bin/env python3

"""Replay the known 52.5-second OOM batch after padded-cost splitting."""

import argparse
import sys
from pathlib import Path

import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "zipformer_crctc"))

from asr_datamodule import _split_cutset_by_padded_duration
from train import ScaledAdam, compute_loss, get_model
from icefall.utils import AttributeDict, get_parameter_groups_with_lrs


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--bpe-model", type=Path, required=True)
    parser.add_argument("--max-padded-duration", type=float, default=720.0)
    parser.add_argument("--quadratic-duration", type=float, default=40.0)
    return parser.parse_args()


def subset_batch(batch, selected_ids):
    cuts = batch["supervisions"]["cut"]
    indices = [i for i, cut in enumerate(cuts) if cut.id in selected_ids]
    index = torch.tensor(indices, dtype=torch.long)
    supervisions = batch["supervisions"]
    num_frames = supervisions["num_frames"].index_select(0, index)
    max_frames = int(num_frames.max())
    return {
        "inputs": batch["inputs"].index_select(0, index)[:, :max_frames],
        "supervisions": {
            "text": [supervisions["text"][i] for i in indices],
            "sequence_idx": torch.arange(len(indices), dtype=torch.int32),
            "start_frame": supervisions["start_frame"].index_select(0, index),
            "num_frames": num_frames,
            "cut": [cuts[i] for i in indices],
        },
    }


def main():
    args = get_args()
    assert torch.cuda.is_available(), "This smoke requires a GPU."

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    excluded = {
        "model",
        "model_avg",
        "optimizer",
        "scheduler",
        "grad_scaler",
        "sampler",
    }
    params = AttributeDict(
        {key: value for key, value in checkpoint.items() if key not in excluded}
    )

    sp = spm.SentencePieceProcessor()
    sp.load(str(args.bpe_model))
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()

    model = get_model(params)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.cuda().train()

    optimizer = ScaledAdam(
        get_parameter_groups_with_lrs(
            model, lr=params.base_lr, include_names=True
        ),
        lr=params.base_lr,
        clipping_scale=2.0,
    )

    original = torch.load(args.batch, map_location="cpu", weights_only=False)
    cuts = original["supervisions"]["cut"]
    parts = _split_cutset_by_padded_duration(
        cuts,
        max_padded_duration=args.max_padded_duration,
        quadratic_duration=args.quadratic_duration,
    )
    long_part = max(parts, key=lambda part: max(c.duration for c in part))
    selected_ids = {cut.id for cut in long_part}
    replay = subset_batch(original, selected_ids)

    longest = max(c.duration for c in long_part)
    print(
        "LONG_BATCH_GUARD_INPUT "
        f"original_cuts={len(cuts)} original_frames={tuple(original['inputs'].shape)} "
        f"split_parts={[len(part) for part in parts]} "
        f"replay_cuts={len(long_part)} longest_seconds={longest:.2f} "
        f"replay_frames={tuple(replay['inputs'].shape)}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss, info = compute_loss(
            params=params,
            model=model,
            sp=sp,
            batch=replay,
            is_training=True,
        )
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print(
        "LONG_BATCH_GUARD_OK "
        f"loss={float(loss.detach()):.6f} "
        f"objective={info['ctc_objective'] / max(info['frames'], 1):.6f} "
        f"peak_allocated_gb={torch.cuda.max_memory_allocated() / 2**30:.2f} "
        f"peak_reserved_gb={torch.cuda.max_memory_reserved() / 2**30:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
