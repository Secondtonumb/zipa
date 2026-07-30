#!/usr/bin/env python3
"""Audit DoReCo IPA diacritics and create a text-only de-diacritized SHAR copy."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


# These are exactly the diacritic/modifier tokens in IPA Pack++ unigram_127.model.
DIACRITICS = tuple("ʰʲʷʼː˞ˠˤ̴̥̩̪̺̃̚")
DIACRITIC_SET = frozenset(DIACRITICS)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    return parser.parse_args()


def strip_diacritics(text: str) -> tuple[str, Counter[str]]:
    counts = Counter(char for char in text if char in DIACRITIC_SET)
    return "".join(char for char in text if char not in DIACRITIC_SET), counts


def rewrite_row(row: dict) -> tuple[dict, Counter[str], bool]:
    row_counts: Counter[str] = Counter()
    changed = False
    for supervision in row.get("supervisions", []):
        original = str(supervision.get("text", ""))
        stripped, counts = strip_diacritics(original)
        row_counts.update(counts)
        if stripped == original:
            continue
        changed = True
        supervision["text"] = stripped
        custom = supervision.setdefault("custom", {})
        custom["num_diacritics_removed"] = sum(counts.values())
        for key in ("raw", "original", "clean"):
            if key in custom:
                custom[key], _ = strip_diacritics(str(custom[key]))
    return row, row_counts, changed


def hardlink_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    args = get_args()
    if args.output_root.resolve() == args.input_root.resolve():
        raise ValueError("Output root must differ from input root")

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    total_counts: Counter[str] = Counter()
    symbol_cut_counts: Counter[str] = Counter()
    language_counts: dict[str, Counter[str]] = defaultdict(Counter)
    total_cuts = 0
    changed_cuts = 0
    languages = 0

    for language_dir in sorted(path for path in args.input_root.iterdir() if path.is_dir()):
        cut_paths = sorted(language_dir.glob("cuts.*.jsonl.gz"))
        if not cut_paths:
            continue
        languages += 1
        output_language_dir = args.output_root / language_dir.name
        output_language_dir.mkdir(parents=True, exist_ok=True)
        for source_tar in sorted(language_dir.glob("recording.*.tar")):
            destination_tar = output_language_dir / source_tar.name
            if not destination_tar.exists():
                hardlink_or_copy(source_tar, destination_tar)

        for source_cuts in cut_paths:
            destination_cuts = output_language_dir / source_cuts.name
            if destination_cuts.exists():
                raise FileExistsError(f"Refusing to overwrite {destination_cuts}")
            with tempfile.NamedTemporaryFile(
                dir=output_language_dir, prefix=f".{source_cuts.name}.", delete=False
            ) as temporary_stream:
                temporary_path = Path(temporary_stream.name)
            try:
                with gzip.open(source_cuts, "rt", encoding="utf-8") as source_stream, gzip.open(
                    temporary_path, "wt", encoding="utf-8"
                ) as destination_stream:
                    for line in source_stream:
                        row = json.loads(line)
                        row, counts, changed = rewrite_row(row)
                        total_cuts += 1
                        changed_cuts += int(changed)
                        total_counts.update(counts)
                        symbol_cut_counts.update(counts.keys())
                        language_counts[language_dir.name].update(counts)
                        destination_stream.write(
                            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                        )
                os.replace(temporary_path, destination_cuts)
            finally:
                temporary_path.unlink(missing_ok=True)

    symbol_rows = []
    for symbol in DIACRITICS:
        symbol_rows.append(
            {
                "symbol": symbol,
                "unicode_name": unicodedata.name(symbol, "UNKNOWN"),
                "unicode_category": unicodedata.category(symbol),
                "count": total_counts[symbol],
                "cuts": symbol_cut_counts[symbol],
                "cut_coverage_pct": 100.0
                * symbol_cut_counts[symbol]
                / max(total_cuts, 1),
            }
        )
    with (args.report_dir / "doreco_diacritic_counts.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(symbol_rows[0]))
        writer.writeheader()
        writer.writerows(symbol_rows)

    language_rows = []
    for language, counts in sorted(language_counts.items()):
        language_rows.append(
            {
                "language": language,
                "all_diacritics": sum(counts.values()),
                **{symbol: counts[symbol] for symbol in DIACRITICS},
            }
        )
    with (args.report_dir / "doreco_diacritic_counts_by_language.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(language_rows[0]))
        writer.writeheader()
        writer.writerows(language_rows)

    summary = {
        "input_root": str(args.input_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "languages": languages,
        "cuts": total_cuts,
        "cuts_with_diacritics": changed_cuts,
        "cuts_with_diacritics_pct": 100.0 * changed_cuts / max(total_cuts, 1),
        "total_diacritic_occurrences": sum(total_counts.values()),
        "aspiration_symbol": "ʰ",
        "aspiration_occurrences": total_counts["ʰ"],
        "symbol_counts": dict(
            sorted(total_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
    }
    (args.report_dir / "doreco_diacritic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# DoReCo IPA diacritic audit",
        "",
        f"- Languages: {languages}",
        f"- Cuts: {total_cuts}",
        f"- Cuts containing at least one diacritic: {changed_cuts} "
        f"({summary['cuts_with_diacritics_pct']:.2f}%)",
        f"- Total diacritic occurrences: {sum(total_counts.values())}",
        f"- Aspiration `ʰ` occurrences: {total_counts['ʰ']}",
        f"- De-diacritized SHAR root: `{args.output_root.resolve()}`",
        "",
        "| Symbol | Unicode name | Count | Cuts | Cut coverage |",
        "|---|---|---:|---:|---:|",
    ]
    for row in symbol_rows:
        lines.append(
            f"| `{row['symbol']}` | {row['unicode_name']} | {row['count']} | "
            f"{row['cuts']} | {row['cut_coverage_pct']:.2f}% |"
        )
    (args.report_dir / "DORECO_DIACRITIC_AUDIT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
