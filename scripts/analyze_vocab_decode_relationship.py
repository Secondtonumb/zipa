#!/usr/bin/env python3
"""Relate IPA modifier vocabulary frequency to token-level decode behavior."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sentencepiece as spm
from numba import njit


DIACRITICS = tuple("ʰʲʷʼː˞ˠˤ̴̥̩̪̺̃̚")
DIACRITIC_SET = frozenset(DIACRITICS)
SEEN_SETS = frozenset(("eng-c", "eng-o", "ger", "por", "fre", "spa", "dut", "ita", "cmn"))
SPLIT_PATTERN = re.compile(r"(^|[/_-])(dev|test)([/_-]|$)")


@dataclass
class TokenStats:
    ref: Counter[str] = field(default_factory=Counter)
    hyp: Counter[str] = field(default_factory=Counter)
    correct: Counter[str] = field(default_factory=Counter)
    sub_out: Counter[str] = field(default_factory=Counter)
    sub_in: Counter[str] = field(default_factory=Counter)
    deleted: Counter[str] = field(default_factory=Counter)
    inserted: Counter[str] = field(default_factory=Counter)
    confusions: Counter[tuple[str, str]] = field(default_factory=Counter)
    stripped_ref: int = 0
    stripped_substitutions: int = 0
    stripped_deletions: int = 0
    stripped_insertions: int = 0

    def add(self, other: "TokenStats") -> None:
        for name in ("ref", "hyp", "correct", "sub_out", "sub_in", "deleted", "inserted"):
            getattr(self, name).update(getattr(other, name))
        self.confusions.update(other.confusions)
        self.stripped_ref += other.stripped_ref
        self.stripped_substitutions += other.stripped_substitutions
        self.stripped_deletions += other.stripped_deletions
        self.stripped_insertions += other.stripped_insertions


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, metavar="NAME=ROOT")
    parser.add_argument("--data-root", type=Path, default=Path("data/ipapack_plus_all"))
    parser.add_argument(
        "--bpe-model", type=Path, default=Path("ipa_simplified/unigram_127.model")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/ottc_vocab_decode_relationship_20260730"),
    )
    parser.add_argument(
        "--reuse-training-json",
        type=Path,
        help="Reuse training_label_pool from an earlier relationship JSON.",
    )
    return parser.parse_args()


@njit(cache=True)
def align_ops(ref: np.ndarray, hyp: np.ndarray):
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    for i in range(1, n + 1):
        dp[i, 0], back[i, 0] = i, 2
    for j in range(1, m + 1):
        dp[0, j], back[0, j] = j, 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i, j], back[i, j] = dp[i - 1, j - 1], 0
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

    correct = np.empty(min(n, m), dtype=np.int64)
    sub_ref = np.empty(min(n, m), dtype=np.int64)
    sub_hyp = np.empty(min(n, m), dtype=np.int64)
    deleted = np.empty(n, dtype=np.int64)
    inserted = np.empty(m, dtype=np.int64)
    nc = ns = nd = ni = 0
    i, j = n, m
    while i or j:
        operation = back[i, j]
        if operation == 0:
            correct[nc] = ref[i - 1]
            nc += 1
            i -= 1
            j -= 1
        elif operation == 1:
            sub_ref[ns] = ref[i - 1]
            sub_hyp[ns] = hyp[j - 1]
            ns += 1
            i -= 1
            j -= 1
        elif operation == 2:
            deleted[nd] = ref[i - 1]
            nd += 1
            i -= 1
        else:
            inserted[ni] = hyp[j - 1]
            ni += 1
            j -= 1
    return correct[:nc], sub_ref[:ns], sub_hyp[:ns], deleted[:nd], inserted[:ni]


def is_ottc_training_manifest(path: Path) -> bool:
    text = str(path)
    return "/doreco_shar/" not in text and SPLIT_PATTERN.search(text) is None


def count_training_modifiers(data_root: Path) -> tuple[Counter[str], int, int]:
    counts: Counter[str] = Counter()
    cuts = 0
    label_codepoints = 0
    manifests = [
        path
        for path in data_root.rglob("cuts.*.jsonl.gz")
        if "no_diacritics" not in str(path) and is_ottc_training_manifest(path)
    ]
    for index, path in enumerate(sorted(manifests), start=1):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                cuts += 1
                for supervision in row.get("supervisions", []):
                    text = str(supervision.get("text", ""))
                    label_codepoints += len(text)
                    counts.update(char for char in text if char in DIACRITIC_SET)
        if index % 100 == 0 or index == len(manifests):
            print(f"training manifests {index}/{len(manifests)}", flush=True)
    return counts, cuts, label_codepoints


def add_sequence(stats: TokenStats, ref: list[int], hyp: list[int], pieces: list[str]) -> None:
    stats.ref.update(pieces[token] for token in ref)
    stats.hyp.update(pieces[token] for token in hyp)
    correct, sub_ref, sub_hyp, deleted, inserted = align_ops(
        np.asarray(ref, dtype=np.int64), np.asarray(hyp, dtype=np.int64)
    )
    stats.correct.update(pieces[int(token)] for token in correct)
    for ref_token, hyp_token in zip(sub_ref, sub_hyp):
        source, target = pieces[int(ref_token)], pieces[int(hyp_token)]
        stats.sub_out[source] += 1
        stats.sub_in[target] += 1
        stats.confusions[(source, target)] += 1
    stats.deleted.update(pieces[int(token)] for token in deleted)
    stats.inserted.update(pieces[int(token)] for token in inserted)
    stripped_ref = [token for token in ref if pieces[token] not in DIACRITIC_SET]
    stripped_hyp = [token for token in hyp if pieces[token] not in DIACRITIC_SET]
    _, stripped_sub_ref, _, stripped_deleted, stripped_inserted = align_ops(
        np.asarray(stripped_ref, dtype=np.int64),
        np.asarray(stripped_hyp, dtype=np.int64),
    )
    stats.stripped_ref += len(stripped_ref)
    stats.stripped_substitutions += len(stripped_sub_ref)
    stats.stripped_deletions += len(stripped_deleted)
    stats.stripped_insertions += len(stripped_inserted)


def analyze_run(root: Path, pieces: list[str]) -> dict:
    groups: dict[str, TokenStats] = defaultdict(TokenStats)
    by_set: dict[str, TokenStats] = {}
    utterances = 0
    for path in sorted(root.glob("*/hypotheses.jsonl")):
        set_name = path.parent.name
        set_stats = TokenStats()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                add_sequence(
                    set_stats,
                    row["reference_token_ids"],
                    row["hypothesis_token_ids"],
                    pieces,
                )
                utterances += 1
        by_set[set_name] = set_stats
        groups["all"].add(set_stats)
        groups["seen" if set_name in SEEN_SETS else "unseen"].add(set_stats)
    if not by_set:
        raise FileNotFoundError(f"No */hypotheses.jsonl under {root}")
    return {
        "root": str(root.resolve()),
        "utterances": utterances,
        "groups": {name: summarize(stats) for name, stats in groups.items()},
        "by_set": {name: summarize(stats) for name, stats in sorted(by_set.items())},
    }


def safe_pct(numerator: int, denominator: int) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def summarize(stats: TokenStats) -> dict:
    symbols = {}
    for symbol in DIACRITICS:
        symbols[symbol] = {
            "ref": stats.ref[symbol],
            "hyp": stats.hyp[symbol],
            "correct": stats.correct[symbol],
            "substituted_out": stats.sub_out[symbol],
            "deleted": stats.deleted[symbol],
            "substituted_in": stats.sub_in[symbol],
            "inserted": stats.inserted[symbol],
            "recall_pct": safe_pct(stats.correct[symbol], stats.ref[symbol]),
            "precision_pct": safe_pct(stats.correct[symbol], stats.hyp[symbol]),
            "emission_ratio_hyp_over_ref": (
                stats.hyp[symbol] / stats.ref[symbol] if stats.ref[symbol] else None
            ),
        }
    dia = aggregate_class(stats, lambda token: token in DIACRITIC_SET)
    base = aggregate_class(
        stats,
        lambda token: token not in DIACRITIC_SET
        and token not in {"<eps>", "<unk>", "<s>", "</s>", "<star>", "SIL", "SPN"},
    )
    modifier_confusions = [
        {"ref": ref, "hyp": hyp, "count": count}
        for (ref, hyp), count in stats.confusions.most_common()
        if ref in DIACRITIC_SET or hyp in DIACRITIC_SET
    ]
    total_ref = sum(stats.ref.values())
    total_errors = (
        sum(stats.sub_out.values())
        + sum(stats.deleted.values())
        + sum(stats.inserted.values())
    )
    stripped_errors = (
        stats.stripped_substitutions
        + stats.stripped_deletions
        + stats.stripped_insertions
    )
    return {
        "modifier": dia,
        "base": base,
        "token_error": {
            "ref": total_ref,
            "errors": total_errors,
            "ter_pct": safe_pct(total_errors, total_ref),
            "stripped_ref": stats.stripped_ref,
            "stripped_errors": stripped_errors,
            "stripped_ter_pct": safe_pct(stripped_errors, stats.stripped_ref),
        },
        "symbols": symbols,
        "top_modifier_confusions": modifier_confusions[:40],
        "top_hypothesis_tokens": stats.hyp.most_common(30),
    }


def aggregate_class(stats: TokenStats, predicate) -> dict:
    keys = {token for token in stats.ref.keys() | stats.hyp.keys() if predicate(token)}
    ref = sum(stats.ref[token] for token in keys)
    hyp = sum(stats.hyp[token] for token in keys)
    correct = sum(stats.correct[token] for token in keys)
    sub_out = sum(stats.sub_out[token] for token in keys)
    deleted = sum(stats.deleted[token] for token in keys)
    sub_in = sum(stats.sub_in[token] for token in keys)
    inserted = sum(stats.inserted[token] for token in keys)
    return {
        "ref": ref,
        "hyp": hyp,
        "correct": correct,
        "substituted_out": sub_out,
        "deleted": deleted,
        "substituted_in": sub_in,
        "inserted": inserted,
        "recall_pct": safe_pct(correct, ref),
        "precision_pct": safe_pct(correct, hyp),
        "error_rate_pct": safe_pct(sub_out + deleted, ref),
        "emission_ratio_hyp_over_ref": hyp / ref if ref else None,
    }


def fmt(value: float | None) -> str:
    return "--" if value is None else f"{value:.2f}"


def correlation_rows(training: Counter[str], metrics: dict) -> dict:
    rows = []
    for symbol in DIACRITICS:
        item = metrics["symbols"][symbol]
        if item["ref"] < 100:
            continue
        rows.append((math.log10(max(training[symbol], 1)), 100.0 - item["recall_pct"]))
    if len(rows) < 3:
        return {"n": len(rows), "pearson_log_frequency_vs_error": None}
    array = np.asarray(rows)
    return {
        "n": len(rows),
        "pearson_log_frequency_vs_error": float(np.corrcoef(array[:, 0], array[:, 1])[0, 1]),
    }


def write_outputs(
    output_dir: Path,
    training: Counter[str],
    train_cuts: int,
    train_codepoints: int,
    results: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_name = "epoch-10" if "epoch-10" in results else list(results)[-1]
    correlations = {
        run: {
            group: correlation_rows(training, result["groups"][group])
            for group in ("all", "seen", "unseen")
        }
        for run, result in results.items()
    }
    payload = {
        "training_label_pool": {
            "cuts_before_runtime_min_duration_filter": train_cuts,
            "label_codepoints": train_codepoints,
            "modifier_counts": dict(training),
            "modifier_total": sum(training.values()),
        },
        "correlations": correlations,
        "runs": results,
    }
    (output_dir / "vocab_decode_relationship.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows = []
    for run, result in results.items():
        for group in ("all", "seen", "unseen"):
            summary = result["groups"][group]
            for symbol in DIACRITICS:
                item = summary["symbols"][symbol]
                rows.append(
                    {
                        "run": run,
                        "group": group,
                        "symbol": symbol,
                        "train_count": training[symbol],
                        **item,
                    }
                )
    with (output_dir / "per_symbol_decode_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# OTTC vocabulary and decode relationship",
        "",
        f"Exact OTTC training-label pool: {train_cuts:,} cuts before the runtime "
        f"`min_duration=0.12` filter, {sum(training.values()):,} modifier occurrences.",
        "",
        "Token metrics use the 127-symbol SentencePiece alignment. Phone PER/PFER "
        "are separate metrics because evaluation later recombines base+modifier "
        "sequences into IPA phones.",
        "",
        "## Run-level modifier behavior",
        "",
        "| Run | Group | Modifier recall | Base recall | Modifier/base error risk | Modifier emission ratio |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for run, result in results.items():
        for group in ("seen", "unseen"):
            mod = result["groups"][group]["modifier"]
            base = result["groups"][group]["base"]
            ratio = (
                mod["error_rate_pct"] / base["error_rate_pct"]
                if base["error_rate_pct"]
                else None
            )
            lines.append(
                f"| {run} | {group} | {fmt(mod['recall_pct'])}% | "
                f"{fmt(base['recall_pct'])}% | {fmt(ratio)}x | "
                f"{fmt(mod['emission_ratio_hyp_over_ref'])} |"
            )
    lines.extend(
        [
            "",
            "## Counterfactual token error after stripping all modifiers",
            "",
            "| Run | Group | Original TER | Stripped TER | Absolute change |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for run, result in results.items():
        for group in ("seen", "unseen"):
            token_error = result["groups"][group]["token_error"]
            change = token_error["ter_pct"] - token_error["stripped_ter_pct"]
            lines.append(
                f"| {run} | {group} | {fmt(token_error['ter_pct'])}% | "
                f"{fmt(token_error['stripped_ter_pct'])}% | {fmt(change)} pp |"
            )
    lines.extend(
        [
            "",
            f"## Per modifier for {latest_name}",
            "",
            "| Symbol | Train count | Eval ref | Recall | Precision | Hyp/ref |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    metrics = results[latest_name]["groups"]["all"]["symbols"]
    for symbol in DIACRITICS:
        item = metrics[symbol]
        lines.append(
            f"| `{symbol}` | {training[symbol]} | {item['ref']} | "
            f"{fmt(item['recall_pct'])}% | {fmt(item['precision_pct'])}% | "
            f"{fmt(item['emission_ratio_hyp_over_ref'])} |"
        )
    lines.extend(["", f"## Top modifier confusions for {latest_name}", ""])
    for item in results[latest_name]["groups"]["all"]["top_modifier_confusions"][:20]:
        lines.append(f"- `{item['ref']}` -> `{item['hyp']}`: {item['count']}")
    (output_dir / "OTTC_VOCAB_DECODE_RELATIONSHIP.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = get_args()
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    pieces = [tokenizer.id_to_piece(index) for index in range(tokenizer.get_piece_size())]
    if args.reuse_training_json:
        prior = json.loads(args.reuse_training_json.read_text(encoding="utf-8"))[
            "training_label_pool"
        ]
        training = Counter(prior["modifier_counts"])
        train_cuts = prior["cuts_before_runtime_min_duration_filter"]
        train_codepoints = prior["label_codepoints"]
    else:
        training, train_cuts, train_codepoints = count_training_modifiers(args.data_root)
    results = {}
    for spec in args.run:
        name, separator, root = spec.partition("=")
        if not separator:
            raise ValueError(f"Expected NAME=ROOT, got {spec}")
        print(f"analyzing {name}", flush=True)
        results[name] = analyze_run(Path(root), pieces)
    write_outputs(args.output_dir, training, train_cuts, train_codepoints, results)
    print(args.output_dir / "OTTC_VOCAB_DECODE_RELATIONSHIP.md")


if __name__ == "__main__":
    main()
