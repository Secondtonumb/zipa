#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import torch


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average the model weights in Icefall training checkpoints."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    return parser.parse_args()


def main() -> None:
    args = get_args()
    if len(args.checkpoints) < 2:
        raise ValueError("At least two checkpoints are required")
    missing = [path for path in args.checkpoints if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoints: {missing}")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")

    first = torch.load(
        args.checkpoints[0], map_location="cpu", weights_only=False, mmap=True
    )
    if "model" not in first:
        raise ValueError(f"{args.checkpoints[0]} has no 'model' state dict")

    averaged = {
        name: tensor.clone()
        for name, tensor in first["model"].items()
    }
    for checkpoint_path in args.checkpoints[1:]:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False, mmap=True
        )
        state_dict = checkpoint.get("model")
        if state_dict is None or state_dict.keys() != averaged.keys():
            raise ValueError(f"Incompatible model state dict: {checkpoint_path}")
        for name, tensor in averaged.items():
            tensor.add_(state_dict[name])
        del checkpoint, state_dict

    count = len(args.checkpoints)
    for tensor in averaged.values():
        if tensor.is_floating_point() or tensor.is_complex():
            tensor.div_(count)
        else:
            tensor.floor_divide_(count)

    metadata = {
        key: value
        for key, value in first.items()
        if key
        not in {
            "model",
            "model_avg",
            "optimizer",
            "scheduler",
            "sampler",
            "grad_scaler",
        }
    }
    metadata.update(
        {
            "model": averaged,
            "averaged_checkpoints": [str(path.resolve()) for path in args.checkpoints],
            "checkpoint_averaging_count": count,
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    torch.save(metadata, temporary)
    os.replace(temporary, args.output)
    print(f"Saved {count}-checkpoint average to {args.output}")


if __name__ == "__main__":
    main()
