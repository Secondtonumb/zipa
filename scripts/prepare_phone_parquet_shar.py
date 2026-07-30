#!/usr/bin/env python3
"""Convert a Hugging Face phone-recognition parquet split to Lhotse SHAR."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq
from lhotse import CutSet, Recording, SupervisionSegment


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--num-jobs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = get_args()
    if not args.parquet.is_file():
        raise FileNotFoundError(args.parquet)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cuts = []
    parquet = pq.ParquetFile(args.parquet)
    for row_group in range(parquet.num_row_groups):
        table = parquet.read_row_group(
            row_group, columns=["id", "audio", "transcript"]
        )
        for row in table.to_pylist():
            cut_id = row["id"]
            audio_bytes = row["audio"]["bytes"]
            transcript = row["transcript"]
            if not audio_bytes:
                raise ValueError(f"Missing embedded audio for {cut_id}")
            if not transcript:
                raise ValueError(f"Missing transcript for {cut_id}")

            recording = Recording.from_bytes(audio_bytes, recording_id=cut_id)
            supervision = SupervisionSegment(
                id=cut_id,
                recording_id=cut_id,
                start=0.0,
                duration=recording.duration,
                channel=0,
                text=transcript,
            )
            cuts.append(
                recording.to_cut().copy(supervisions=[supervision])
            )

    CutSet.from_cuts(cuts).to_shar(
        output_dir=args.output_dir,
        fields={"recording": "wav"},
        shard_size=args.shard_size,
        num_jobs=args.num_jobs,
        include_cuts=True,
    )
    print(f"Prepared {len(cuts)} cuts in {args.output_dir}")


if __name__ == "__main__":
    main()
