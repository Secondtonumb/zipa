#!/usr/bin/env python3
"""Render validation JSONL as a Kaldi/SCTK-style per.txt history."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def _count(row: Dict[str, Any], name: str, rate_name: str) -> int:
    if name in row:
        return int(row[name])
    return round(float(row[rate_name]) * int(row["ref_tokens"]) / 100.0)


def format_per_line(row: Dict[str, Any]) -> str:
    insertions = _count(row, "insertions", "insertion_rate")
    deletions = _count(row, "deletions", "deletion_rate")
    substitutions = _count(row, "substitutions", "substitution_rate")
    return (
        f"epoch {int(row['epoch']):04d} "
        f"%PER {float(row['phone_error_rate']):.2f} "
        f"[ {int(row['token_errors'])} / {int(row['ref_tokens'])}, "
        f"{insertions} ins, {deletions} del, {substitutions} sub ] "
        f"%PFER {float(row.get('pfer', 0.0)):.2f} "
        f"[ {float(row.get('pfer_cost', 0.0)):.2f} / "
        f"{int(row.get('pfer_ref_segments', 0))} segments ] "
        f"loss {float(row['valid_loss']):.6f} "
        f"exact {float(row.get('exact_match_rate', 0.0)):.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", type=Path, help="Path to valid_metrics.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path (default: per.txt next to the JSONL file)",
    )
    args = parser.parse_args()

    output = args.output or args.metrics.with_name("per.txt")
    rows = [
        json.loads(line)
        for line in args.metrics.read_text().splitlines()
        if line.strip()
    ]
    lines = [format_per_line(row) for row in rows if "phone_error_rate" in row]
    output.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"Wrote {len(lines)} epochs to {output}")


if __name__ == "__main__":
    main()
