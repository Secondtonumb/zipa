#!/usr/bin/env python3
"""Write sclite TRN files and an mpd_eval_v4-style PER report."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

from speechbrain.utils.metric_stats import ErrorRateStats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="JSONL produced by scripts/eval_l2arctic_ottc.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to the directory containing predictions.jsonl",
    )
    parser.add_argument(
        "--panphon-site-packages",
        type=Path,
        default=Path(__file__).resolve().parents[1] / ".deps/panphon_site",
        help="PanPhon site-packages used when JSONL stores continuous IPA only.",
    )
    return parser.parse_args()


def load_predictions(
    path: Path, panphon_site_packages: Path | None = None
) -> list[dict[str, Any]]:
    rows = []
    feature_table = None
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "cut_id" not in row:
                raise ValueError(
                    f"{path}:{line_number} is missing field: cut_id"
                )
            if "ref_phones" not in row or "hyp_phones" not in row:
                missing = {"reference", "hypothesis"} - row.keys()
                if missing:
                    raise ValueError(
                        f"{path}:{line_number} is missing fields: {sorted(missing)}"
                    )
                if feature_table is None:
                    if (
                        panphon_site_packages is not None
                        and panphon_site_packages.is_dir()
                    ):
                        sys.path.insert(0, str(panphon_site_packages.resolve()))
                    import panphon

                    feature_table = panphon.FeatureTable()
                row["ref_phones"] = feature_table.ipa_segs(row["reference"])
                row["hyp_phones"] = feature_table.ipa_segs(row["hypothesis"])
            rows.append(row)
    if not rows:
        raise ValueError(f"No prediction rows found in {path}")
    ids = [str(row["cut_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("cut_id values must be unique for sclite scoring")
    return rows


def write_phone_scores(
    rows: Iterable[dict[str, Any]], output_dir: Path
) -> dict[str, Any]:
    """Write standard TRN and SpeechBrain/mpd_eval_v4-compatible PER outputs."""
    rows = list(rows)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_trn = output_dir / "reference_phones.trn"
    hypothesis_trn = output_dir / "hypothesis_phones.trn"
    with reference_trn.open("w", encoding="utf-8") as ref_stream, \
            hypothesis_trn.open("w", encoding="utf-8") as hyp_stream:
        for row in rows:
            utterance_id = str(row["cut_id"])
            reference = " ".join(map(str, row["ref_phones"]))
            hypothesis = " ".join(map(str, row["hyp_phones"]))
            ref_stream.write(f"{reference} ({utterance_id})\n")
            hyp_stream.write(f"{hypothesis} ({utterance_id})\n")

    # mpd_eval_v4 uses this same SpeechBrain scorer for PER.  Its summary key
    # remains named WER even when each whitespace-delimited token is a phone.
    stats = ErrorRateStats()
    for row in rows:
        stats.append(
            ids=[str(row["cut_id"])],
            target=[[str(phone) for phone in row["ref_phones"]]],
            predict=[[str(phone) for phone in row["hyp_phones"]]],
        )
    report_path = output_dir / "per_mpd_eval_v4_style.txt"
    with report_path.open("w", encoding="utf-8") as stream:
        stats.write_stats(stream)
    speechbrain_summary = stats.summarize()

    summary = {
        "num_utterances": len(rows),
        "per": speechbrain_summary["WER"],
        "errors": speechbrain_summary["num_edits"],
        "reference_phones": speechbrain_summary["num_scored_tokens"],
        "insertions": speechbrain_summary["insertions"],
        "deletions": speechbrain_summary["deletions"],
        "substitutions": speechbrain_summary["substitutions"],
        "scorer": (
            "SpeechBrain ErrorRateStats, the PER scorer used by mpd_eval_v4; "
            "the report labels the phone-token error rate as WER"
        ),
        "outputs": {
            "reference_trn": str(reference_trn),
            "hypothesis_trn": str(hypothesis_trn),
            "mpd_eval_v4_style_report": str(report_path),
        },
        "sclite_command": (
            f"sclite -r {reference_trn} trn -h {hypothesis_trn} trn "
            f"-i swb -o all -O {output_dir / 'sclite'}"
        ),
    }
    (output_dir / "per_score_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()
    rows = load_predictions(args.predictions, args.panphon_site_packages)
    output_dir = args.output_dir or args.predictions.parent
    summary = write_phone_scores(rows, output_dir)
    shutil.copyfile(
        summary["outputs"]["mpd_eval_v4_style_report"],
        output_dir / "per.txt",
    )
    print(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
