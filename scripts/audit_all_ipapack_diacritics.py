#!/usr/bin/env python3
"""Audit IPA Pack++ modifier tokens across supervised, pseudo, and evaluation SHARs."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path


# Exactly the modifier/diacritic tokens in ipa_simplified/unigram_127.model.
DIACRITICS = tuple("ʰʲʷʼː˞ˠˤ̴̥̩̪̺̃̚")
DIACRITIC_SET = frozenset(DIACRITICS)


@dataclass
class Source:
    scope: str
    dataset: str
    path: Path


@dataclass
class Stats:
    manifests: int = 0
    cuts: int = 0
    cuts_with_diacritics: int = 0
    occurrences: Counter[str] = field(default_factory=Counter)
    symbol_cuts: Counter[str] = field(default_factory=Counter)
    examples: dict[str, list[str]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def update(self, other: "Stats") -> None:
        self.manifests += other.manifests
        self.cuts += other.cuts
        self.cuts_with_diacritics += other.cuts_with_diacritics
        self.occurrences.update(other.occurrences)
        self.symbol_cuts.update(other.symbol_cuts)
        for symbol, examples in other.examples.items():
            for example in examples:
                if example not in self.examples[symbol] and len(self.examples[symbol]) < 3:
                    self.examples[symbol].append(example)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/all_ipapack_diacritics_20260730"),
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def discover_sources(data_root: Path) -> list[Source]:
    sources: list[Source] = []
    supervised = data_root / "ipapack_plus_all"
    for package in sorted(supervised.glob("ipapack_plus_*")):
        for dataset_root in sorted(package.glob("*_shar")):
            if "no_diacritics" in dataset_root.name:
                continue
            dataset = dataset_root.name.removesuffix("_shar")
            sources.append(Source("supervised", dataset, dataset_root))

    pseudo = data_root / "ipapack_plus_pseudo_manifests"
    if pseudo.is_dir():
        sources.append(Source("pseudo", "pseudo_labels", pseudo))

    evaluation = data_root / "evaluation" / "shar"
    if evaluation.is_dir():
        for dataset_root in sorted(path for path in evaluation.iterdir() if path.is_dir()):
            sources.append(Source("evaluation", dataset_root.name, dataset_root))

    l2arctic = data_root / "l2arctic_zipa_ipa_shar_16k"
    if l2arctic.is_dir():
        sources.append(Source("derived", "l2arctic_16k", l2arctic))
    return sources


def scan_manifest(task: tuple[str, str, str]) -> tuple[str, str, Stats]:
    scope, dataset, path_string = task
    path = Path(path_string)
    stats = Stats(manifests=1)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            stats.cuts += 1
            cut_counts: Counter[str] = Counter()
            example_texts: dict[str, str] = {}
            for supervision in row.get("supervisions", []):
                text = str(supervision.get("text", ""))
                for char in text:
                    if char in DIACRITIC_SET:
                        cut_counts[char] += 1
                        example_texts.setdefault(char, text[:240])
            if cut_counts:
                stats.cuts_with_diacritics += 1
                stats.occurrences.update(cut_counts)
                stats.symbol_cuts.update(cut_counts.keys())
                for symbol, text in example_texts.items():
                    if len(stats.examples[symbol]) < 3:
                        stats.examples[symbol].append(text)
    return scope, dataset, stats


def write_csv(output_dir: Path, rows: list[dict]) -> None:
    path = output_dir / "diacritics_by_dataset.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / max(denominator, 1)


def main() -> None:
    args = get_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sources = discover_sources(args.data_root)
    tasks: list[tuple[str, str, str]] = []
    source_paths: dict[tuple[str, str], list[str]] = defaultdict(list)
    for source in sources:
        source_paths[(source.scope, source.dataset)].append(str(source.path.resolve()))
        for manifest in sorted(source.path.rglob("cuts.*.jsonl.gz")):
            tasks.append((source.scope, source.dataset, str(manifest)))

    grouped: dict[tuple[str, str], Stats] = defaultdict(Stats)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, (scope, dataset, stats) in enumerate(
            executor.map(scan_manifest, tasks), start=1
        ):
            grouped[(scope, dataset)].update(stats)
            if index % 50 == 0 or index == len(tasks):
                print(f"scanned {index}/{len(tasks)} manifests", flush=True)

    scope_totals: dict[str, Stats] = defaultdict(Stats)
    all_locations = Stats()
    dataset_rows: list[dict] = []
    for (scope, dataset), stats in sorted(grouped.items()):
        scope_totals[scope].update(stats)
        all_locations.update(stats)
        dataset_rows.append(
            {
                "scope": scope,
                "dataset": dataset,
                "manifests": stats.manifests,
                "cuts": stats.cuts,
                "cuts_with_diacritics": stats.cuts_with_diacritics,
                "cut_coverage_pct": f"{pct(stats.cuts_with_diacritics, stats.cuts):.6f}",
                "total_occurrences": sum(stats.occurrences.values()),
                **{symbol: stats.occurrences[symbol] for symbol in DIACRITICS},
            }
        )
    write_csv(args.output_dir, dataset_rows)

    json_payload = {
        "definition": "exact modifier/diacritic tokens in IPA Pack++ unigram_127.model",
        "symbols": list(DIACRITICS),
        "source_paths": {
            f"{scope}/{dataset}": paths
            for (scope, dataset), paths in sorted(source_paths.items())
        },
        "datasets": {},
        "scope_totals": {},
        "all_locations": {},
    }
    for (scope, dataset), stats in sorted(grouped.items()):
        json_payload["datasets"][f"{scope}/{dataset}"] = {
            "manifests": stats.manifests,
            "cuts": stats.cuts,
            "cuts_with_diacritics": stats.cuts_with_diacritics,
            "cuts_with_diacritics_pct": pct(stats.cuts_with_diacritics, stats.cuts),
            "total_occurrences": sum(stats.occurrences.values()),
            "symbol_counts": {symbol: stats.occurrences[symbol] for symbol in DIACRITICS},
            "symbol_cut_counts": {symbol: stats.symbol_cuts[symbol] for symbol in DIACRITICS},
            "examples": dict(stats.examples),
        }
    for scope, stats in sorted(scope_totals.items()):
        json_payload["scope_totals"][scope] = {
            "cuts": stats.cuts,
            "cuts_with_diacritics": stats.cuts_with_diacritics,
            "cuts_with_diacritics_pct": pct(stats.cuts_with_diacritics, stats.cuts),
            "total_occurrences": sum(stats.occurrences.values()),
            "symbol_counts": {symbol: stats.occurrences[symbol] for symbol in DIACRITICS},
        }
    json_payload["all_locations"] = {
        "cuts": all_locations.cuts,
        "cuts_with_diacritics": all_locations.cuts_with_diacritics,
        "cuts_with_diacritics_pct": pct(
            all_locations.cuts_with_diacritics, all_locations.cuts
        ),
        "total_occurrences": sum(all_locations.occurrences.values()),
        "symbol_counts": {
            symbol: all_locations.occurrences[symbol] for symbol in DIACRITICS
        },
    }
    (args.output_dir / "all_ipapack_diacritics.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# IPA Pack++ diacritic/modifier audit",
        "",
        "The 15 symbols are exactly the modifier/diacritic tokens in "
        "`ipa_simplified/unigram_127.model`.",
        "",
        "Derived de-diacritized DoReCo copies and the obsolete 44.1 kHz "
        "L2-ARCTIC copy are excluded. Supervised, pseudo, evaluation, and "
        "derived data are reported separately to avoid misleading totals.",
        "",
        "## Scope totals",
        "",
        "| Scope | Cuts | Cuts with modifiers | Coverage | Occurrences |",
        "|---|---:|---:|---:|---:|",
    ]
    for scope, stats in sorted(scope_totals.items()):
        lines.append(
            f"| {scope} | {stats.cuts} | {stats.cuts_with_diacritics} | "
            f"{pct(stats.cuts_with_diacritics, stats.cuts):.2f}% | "
            f"{sum(stats.occurrences.values())} |"
        )
    lines.extend(
        [
            "",
            "## Per supervised dataset",
            "",
            "| Dataset | Cuts | Cuts with modifiers | Coverage | Occurrences | Symbols present |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for (scope, dataset), stats in sorted(grouped.items()):
        if scope != "supervised":
            continue
        present = " ".join(
            f"`{symbol}`({stats.occurrences[symbol]})"
            for symbol in DIACRITICS
            if stats.occurrences[symbol]
        )
        lines.append(
            f"| {dataset} | {stats.cuts} | {stats.cuts_with_diacritics} | "
            f"{pct(stats.cuts_with_diacritics, stats.cuts):.2f}% | "
            f"{sum(stats.occurrences.values())} | {present or 'none'} |"
        )
    lines.extend(
        [
            "",
            "## Symbol totals by scope",
            "",
            "| Symbol | Unicode name | "
            + " | ".join(sorted(scope_totals))
            + " |",
            "|---|---|" + "---:|" * len(scope_totals),
        ]
    )
    for symbol in DIACRITICS:
        lines.append(
            f"| `{symbol}` | {unicodedata.name(symbol, 'UNKNOWN')} | "
            + " | ".join(
                str(scope_totals[scope].occurrences[symbol])
                for scope in sorted(scope_totals)
            )
            + " |"
        )
    (args.output_dir / "ALL_IPAPACK_DIACRITIC_AUDIT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(json_payload["scope_totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
