#!/usr/bin/env python3
"""Summarize checkpoint decoding in the layout of ZIPA Tables 2 and 3."""

import argparse
import json
from pathlib import Path


SEEN = ("eng-c", "eng-o", "ger", "por", "fre", "spa", "dut", "ita", "cmn")
UNSEEN_SOCIO = (
    "Doreco",
    "VoxAngeles",
    "L2-Standard",
    "L2-Perceived",
    "Buckeye",
)


def parser() -> argparse.ArgumentParser:
    ans = argparse.ArgumentParser()
    ans.add_argument("root", type=Path)
    ans.add_argument("--model-label", required=True)
    ans.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write tables even when a scheduled local evaluation is incomplete.",
    )
    return ans


def load_results(root: Path) -> dict[str, dict]:
    results = {}
    for name in (*SEEN, "Doreco", "VoxAngeles", "L2-Perceived"):
        path = root / name / "summary.json"
        if path.is_file():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
    return results


def fmt(value) -> str:
    return "--" if value is None else f"{float(value):.2f}"


def metric_table(
    label: str,
    names: tuple[str, ...],
    results: dict[str, dict],
    metric: str,
) -> str:
    values = [
        results.get(name, {}).get(metric)
        if name not in {"L2-Standard", "Buckeye"}
        else None
        for name in names
    ]
    available = [float(value) for value in values if value is not None]
    average = sum(available) / len(available) if available else None
    lines = [
        f"# {metric.upper()} (%)",
        "",
        "| Model | " + " | ".join(names) + " | Avg. |",
        "|---|" + "|".join("---:" for _ in names) + "|---:|",
        f"| {label} | "
        + " | ".join(fmt(value) for value in values)
        + f" | {fmt(average)} |",
        "",
    ]
    if any(value is None for value in values):
        lines.append(
            "Avg. is computed over available decoded sets only; `--` was not "
            "included."
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parser().parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    results = load_results(args.root)
    expected = set(SEEN) | {"Doreco", "VoxAngeles", "L2-Perceived"}
    missing = sorted(expected - set(results))
    if missing and not args.allow_partial:
        raise RuntimeError(f"Missing completed evaluations: {', '.join(missing)}")

    sections = [
        f"# ZIPA paper-style evaluation: {args.model_label}",
        "",
        "Each value comes from this checkpoint alone (no checkpoint averaging).",
        "",
        "## Seen languages (ZIPA Table 2 layout)",
        "",
        metric_table(args.model_label, SEEN, results, "pfer"),
        metric_table(args.model_label, SEEN, results, "phone_error_rate"),
        "## Unseen and sociophonetic sets (ZIPA Table 3 layout)",
        "",
        metric_table(args.model_label, UNSEEN_SOCIO, results, "pfer"),
        metric_table(
            args.model_label, UNSEEN_SOCIO, results, "phone_error_rate"
        ),
    ]
    output = "\n".join(sections).rstrip() + "\n"
    (args.root / "ZIPA_PAPER_TABLES.md").write_text(output, encoding="utf-8")

    machine = {
        "model": args.model_label,
        "checkpoint_averaging": False,
        "missing": missing,
        "results": {
            name: {
                "utterances": value.get("utterances"),
                "per": value.get("phone_error_rate"),
                "pfer": value.get("pfer"),
                "summary": str(args.root / name / "summary.json"),
            }
            for name, value in results.items()
        },
    }
    (args.root / "ZIPA_PAPER_RESULTS.json").write_text(
        json.dumps(machine, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.root / "ZIPA_PAPER_TABLES.md")


if __name__ == "__main__":
    main()
