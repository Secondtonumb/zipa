#!/usr/bin/env python3
"""Measure how often ZIPA insertion/deletion errors involve IPA diacritics."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm
from numba import njit


DIACRITICS = frozenset("ʰʲʷʼː˞ˠˤ̴̥̩̪̺̃̚")
SEEN_SETS = frozenset(("eng-c", "eng-o", "ger", "por", "fre", "spa", "dut", "ita", "cmn"))


@dataclass
class Counts:
    reference_tokens: int = 0
    hypothesis_tokens: int = 0
    reference_diacritics: int = 0
    hypothesis_diacritics: int = 0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    diacritic_deletions: int = 0
    diacritic_insertions: int = 0

    def add(self, other: "Counts") -> None:
        for key, value in asdict(other).items():
            setattr(self, key, getattr(self, key) + value)

    def metrics(self) -> dict:
        base_ref = self.reference_tokens - self.reference_diacritics
        base_hyp = self.hypothesis_tokens - self.hypothesis_diacritics
        base_del = self.deletions - self.diacritic_deletions
        base_ins = self.insertions - self.diacritic_insertions
        dia_del_rate = 100.0 * self.diacritic_deletions / max(self.reference_diacritics, 1)
        base_del_rate = 100.0 * base_del / max(base_ref, 1)
        dia_ins_rate = 100.0 * self.diacritic_insertions / max(self.hypothesis_diacritics, 1)
        base_ins_rate = 100.0 * base_ins / max(base_hyp, 1)
        return {
            **asdict(self),
            "reference_diacritic_pct": 100.0
            * self.reference_diacritics
            / max(self.reference_tokens, 1),
            "diacritic_deletion_share_pct": 100.0
            * self.diacritic_deletions
            / max(self.deletions, 1),
            "diacritic_insertion_share_pct": 100.0
            * self.diacritic_insertions
            / max(self.insertions, 1),
            "diacritic_deletion_rate_pct": dia_del_rate,
            "base_deletion_rate_pct": base_del_rate,
            "deletion_risk_ratio": dia_del_rate / max(base_del_rate, 1e-12),
            "diacritic_insertion_rate_pct": dia_ins_rate,
            "base_insertion_rate_pct": base_ins_rate,
            "insertion_risk_ratio": dia_ins_rate / max(base_ins_rate, 1e-12),
        }


@njit(cache=True)
def align_error_tokens(ref: np.ndarray, hyp: np.ndarray):
    """Match ZIPA `_edit_counts`: equal costs prefer S, then D, then I."""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    # Backtrace codes: C=0, S=1, D=2, I=3.
    for i in range(1, n + 1):
        dp[i, 0], back[i, 0] = i, 2
    for j in range(1, m + 1):
        dp[0, j], back[0, j] = j, 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
                back[i, j] = 0
            else:
                substitution = dp[i - 1, j - 1] + 1
                deletion = dp[i - 1, j] + 1
                insertion = dp[i, j - 1] + 1
                if substitution <= deletion and substitution <= insertion:
                    dp[i, j], back[i, j] = substitution, 1
                elif deletion <= insertion:
                    dp[i, j], back[i, j] = deletion, 2
                else:
                    dp[i, j], back[i, j] = insertion, 3
    deleted = np.empty(n, dtype=np.int64)
    inserted = np.empty(m, dtype=np.int64)
    substitutions = 0
    deletion_count = 0
    insertion_count = 0
    i, j = n, m
    while i or j:
        operation = back[i, j]
        if operation == 0:
            i -= 1
            j -= 1
        elif operation == 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif operation == 2:
            deletion_count += 1
            deleted[deletion_count - 1] = ref[i - 1]
            i -= 1
        else:
            insertion_count += 1
            inserted[insertion_count - 1] = hyp[j - 1]
            j -= 1
    return (
        substitutions,
        deleted[:deletion_count],
        inserted[:insertion_count],
    )


def token_is_diacritic(token_id: int, tokenizer: spm.SentencePieceProcessor) -> bool:
    return tokenizer.id_to_piece(int(token_id)) in DIACRITICS


def accumulate_token_row(
    ref: list[int],
    hyp: list[int],
    tokenizer: spm.SentencePieceProcessor,
    deletion_symbols: Counter,
    insertion_symbols: Counter,
    all_deletion_symbols: Counter,
    all_insertion_symbols: Counter,
) -> Counts:
    counts = Counts(
        reference_tokens=len(ref),
        hypothesis_tokens=len(hyp),
        reference_diacritics=sum(token_is_diacritic(item, tokenizer) for item in ref),
        hypothesis_diacritics=sum(token_is_diacritic(item, tokenizer) for item in hyp),
    )
    substitutions, deleted, inserted = align_error_tokens(
        np.asarray(ref, dtype=np.int64), np.asarray(hyp, dtype=np.int64)
    )
    counts.substitutions = int(substitutions)
    counts.deletions = len(deleted)
    counts.insertions = len(inserted)
    for ref_token in deleted:
        all_deletion_symbols[tokenizer.id_to_piece(int(ref_token))] += 1
        if token_is_diacritic(int(ref_token), tokenizer):
            counts.diacritic_deletions += 1
            deletion_symbols[tokenizer.id_to_piece(int(ref_token))] += 1
    for hyp_token in inserted:
        all_insertion_symbols[tokenizer.id_to_piece(int(hyp_token))] += 1
        if token_is_diacritic(int(hyp_token), tokenizer):
            counts.diacritic_insertions += 1
            insertion_symbols[tokenizer.id_to_piece(int(hyp_token))] += 1
    return counts


def analyze_run(root: Path, tokenizer: spm.SentencePieceProcessor) -> dict:
    by_set: dict[str, Counts] = {}
    aggregates = {"all": Counts(), "seen": Counts(), "unseen": Counts()}
    deletion_symbols: Counter = Counter()
    insertion_symbols: Counter = Counter()
    all_deletion_symbols: Counter = Counter()
    all_insertion_symbols: Counter = Counter()
    utterances = 0
    for path in sorted(root.glob("*/hypotheses.jsonl")):
        set_name = path.parent.name
        counts = Counts()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                one = accumulate_token_row(
                    row["reference_token_ids"],
                    row["hypothesis_token_ids"],
                    tokenizer,
                    deletion_symbols,
                    insertion_symbols,
                    all_deletion_symbols,
                    all_insertion_symbols,
                )
                counts.add(one)
                utterances += 1
        by_set[set_name] = counts
        aggregates["all"].add(counts)
        aggregates["seen" if set_name in SEEN_SETS else "unseen"].add(counts)
    if not by_set:
        raise FileNotFoundError(f"No */hypotheses.jsonl below {root}")
    return {
        "root": str(root.resolve()),
        "utterances": utterances,
        "aggregates": {key: value.metrics() for key, value in aggregates.items()},
        "by_set": {key: value.metrics() for key, value in sorted(by_set.items())},
        "top_diacritic_deletions": deletion_symbols.most_common(),
        "top_diacritic_insertions": insertion_symbols.most_common(),
        "top_all_deletions": all_deletion_symbols.most_common(),
        "top_all_insertions": all_insertion_symbols.most_common(),
    }


def fmt(value: float) -> str:
    return f"{value:.2f}"


def write_report(results: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "diacritic_error_analysis.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for run_name, result in results.items():
        for group_name, metrics in result["aggregates"].items():
            rows.append({"run": run_name, "group": group_name, **metrics})
    with (output_dir / "diacritic_error_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# ZIPA diacritic insertion/deletion analysis",
        "",
        "Diacritics are counted at the ZIPA SentencePiece-token level, matching the",
        "127-symbol output inventory and the OTTC training targets.",
        "",
        "## All evaluation sets",
        "",
        "| Run | Ref dia. % | Dia. deletions / all D | Dia. deletion rate | Base deletion rate | D risk ratio | Dia. insertions / all I | Dia. insertion rate | Base insertion rate | I risk ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run_name, result in results.items():
        m = result["aggregates"]["all"]
        lines.append(
            f"| {run_name} | {fmt(m['reference_diacritic_pct'])} | "
            f"{m['diacritic_deletions']}/{m['deletions']} "
            f"({fmt(m['diacritic_deletion_share_pct'])}%) | "
            f"{fmt(m['diacritic_deletion_rate_pct'])}% | "
            f"{fmt(m['base_deletion_rate_pct'])}% | "
            f"{fmt(m['deletion_risk_ratio'])}x | "
            f"{m['diacritic_insertions']}/{m['insertions']} "
            f"({fmt(m['diacritic_insertion_share_pct'])}%) | "
            f"{fmt(m['diacritic_insertion_rate_pct'])}% | "
            f"{fmt(m['base_insertion_rate_pct'])}% | "
            f"{fmt(m['insertion_risk_ratio'])}x |"
        )
    lines.extend(["", "## Seen vs unseen for the latest run", ""])
    latest_name = list(results)[-1]
    lines.extend(
        [
            f"Latest run: `{latest_name}`.",
            "",
            "| Group | Ref dia. % | Dia. D share | D risk ratio | Dia. I share | I risk ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for group in ("seen", "unseen"):
        m = results[latest_name]["aggregates"][group]
        lines.append(
            f"| {group} | {fmt(m['reference_diacritic_pct'])}% | "
            f"{fmt(m['diacritic_deletion_share_pct'])}% | "
            f"{fmt(m['deletion_risk_ratio'])}x | "
            f"{fmt(m['diacritic_insertion_share_pct'])}% | "
            f"{fmt(m['insertion_risk_ratio'])}x |"
        )
    lines.extend(["", "## Latest-run diacritic symbols", ""])
    for error_type in ("deletions", "insertions"):
        values = results[latest_name][f"top_diacritic_{error_type}"]
        rendered = ", ".join(f"`{symbol}`={count}" for symbol, count in values)
        lines.append(f"- {error_type}: {rendered or 'none'}")
    lines.extend(["", "## Latest-run Top-20 symbols among all errors", ""])
    for error_type in ("deletions", "insertions"):
        values = results[latest_name][f"top_all_{error_type}"][:20]
        rendered = ", ".join(
            f"`{symbol}`={count}{' [dia.]' if symbol in DIACRITICS else ''}"
            for symbol, count in values
        )
        lines.append(f"- {error_type}: {rendered or 'none'}")
    (output_dir / "DIACRITIC_ERROR_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=ROOT",
        help="Repeat for every decoded run to compare.",
    )
    parser.add_argument(
        "--bpe-model",
        type=Path,
        default=Path("ipa_simplified/unigram_127.model"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    results = {}
    for spec in args.run:
        name, separator, root = spec.partition("=")
        if not separator:
            raise ValueError(f"Expected NAME=ROOT, got: {spec}")
        results[name] = analyze_run(Path(root), tokenizer)
    write_report(results, args.output_dir)
    print(args.output_dir / "DIACRITIC_ERROR_REPORT.md")


if __name__ == "__main__":
    main()
