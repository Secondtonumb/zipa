#!/usr/bin/env python3
"""Collect per-language ZIPA PFER results into JSON and Kaldi-style text."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from score_phone_predictions import write_phone_scores


LANGUAGES = ("eng", "deu", "nld", "fra", "ita", "spa", "por", "pol", "tam", "kaz", "cmn")
PAPER = {
    "eng": 1.40,
    "deu": 3.17,
    "nld": 2.83,
    "fra": 2.92,
    "ita": 3.22,
    "spa": 1.53,
    "por": 3.40,
    "pol": 4.31,
    "tam": 4.15,
    "kaz": 1.87,
    "cmn": 0.90,
}


def first_present(mapping: dict, *keys: str):
    for key in keys:
        if key in mapping:
            return mapping[key]
    raise KeyError(f"None of these fields are present: {', '.join(keys)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument(
        "--model-label",
        default="ZIPA-CR-NS-Large-public",
        help="Label used for the measured row and summary metadata.",
    )
    parser.add_argument(
        "--panphon-site-packages",
        type=Path,
        default=Path(__file__).resolve().parents[1] / ".deps/panphon_site",
        help="Local site-packages containing PanPhon, used for older JSONL rows.",
    )
    parser.add_argument(
        "--speechbrain-languages",
        default="eng",
        help=(
            "Comma-separated languages included in the root mpd_eval-style "
            "per.txt; use 'all' for every available language."
        ),
    )
    args = parser.parse_args()

    rows = []
    missing = []
    for language in LANGUAGES:
        path = args.result_dir / language / "summary.json"
        if not path.is_file():
            missing.append(language)
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        measured = float(summary["pfer"])
        rows.append(
            {
                "language": language,
                "pfer": measured,
                "paper_pfer": PAPER[language],
                "delta": measured - PAPER[language],
                "utterances": int(summary["utterances"]),
                "phone_error_rate": float(summary["phone_error_rate"]),
                "token_errors": int(
                    first_present(
                        summary,
                        "mpd_eval_v4_style_errors",
                        "token_errors",
                        "sentencepiece_token_errors",
                    )
                ),
                "ref_tokens": int(
                    first_present(
                        summary,
                        "mpd_eval_v4_style_reference_phones",
                        "ref_tokens",
                    )
                ),
                "insertions": int(
                    first_present(
                        summary,
                        "mpd_eval_v4_style_insertions",
                        "insertions",
                    )
                ),
                "deletions": int(
                    first_present(
                        summary,
                        "mpd_eval_v4_style_deletions",
                        "deletions",
                    )
                ),
                "substitutions": int(
                    first_present(
                        summary,
                        "mpd_eval_v4_style_substitutions",
                        "substitutions",
                    )
                ),
                "exact_utterances": int(summary["exact_utterances"]),
                "pfer_cost": float(summary["pfer_cost"]),
                "pfer_ref_segments": int(summary["pfer_ref_segments"]),
                "complete_split": bool(summary["complete_split"]),
                "checkpoint": summary["checkpoint"],
                "summary": str(path.resolve()),
            }
        )

    if missing and not args.allow_partial:
        raise FileNotFoundError("Missing language summaries: " + ", ".join(missing))

    macro_pfer = sum(row["pfer"] for row in rows) / len(rows) if rows else None
    paper_macro = sum(PAPER[lang] for lang in LANGUAGES) / len(LANGUAGES)
    result = {
        "model": args.model_label,
        "metric": "100 * sum(PanPhon feature edit distance) / reference phones",
        "languages": rows,
        "macro_pfer": macro_pfer,
        "paper_macro_pfer": paper_macro,
        "missing_languages": missing,
    }
    args.result_dir.mkdir(parents=True, exist_ok=True)
    (args.result_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    header = "Model eng deu nld fra ita spa por pol tam kaz cmn Avg."
    values = {row["language"]: row["pfer"] for row in rows}
    measured_cells = [
        f"{values[lang]:.2f}" if lang in values else "--" for lang in LANGUAGES
    ]
    measured_avg = f"{macro_pfer:.2f}" if macro_pfer is not None else "--"
    paper_cells = [f"{PAPER[lang]:.2f}" for lang in LANGUAGES]
    lines = [
        header,
        args.model_label + " " + " ".join(measured_cells + [measured_avg]),
        "ZIPA-CR-NS-Large-paper  " + " ".join(paper_cells + [f"{paper_macro:.2f}"]),
    ]
    (args.result_dir / "pfer.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    token_errors = sum(row["token_errors"] for row in rows)
    ref_tokens = sum(row["ref_tokens"] for row in rows)
    insertions = sum(row["insertions"] for row in rows)
    deletions = sum(row["deletions"] for row in rows)
    substitutions = sum(row["substitutions"] for row in rows)
    utterances = sum(row["utterances"] for row in rows)
    exact_utterances = sum(row["exact_utterances"] for row in rows)
    pfer_cost = sum(row["pfer_cost"] for row in rows)
    pfer_ref_segments = sum(row["pfer_ref_segments"] for row in rows)
    micro_per = 100.0 * token_errors / max(ref_tokens, 1)
    micro_pfer = 100.0 * pfer_cost / max(pfer_ref_segments, 1)
    exact_rate = 100.0 * exact_utterances / max(utterances, 1)

    per_lines = [
        f"model {args.model_label}",
        (
            f"%PER {micro_per:.2f} [ {token_errors} / {ref_tokens}, "
            f"{insertions} ins, {deletions} del, {substitutions} sub ]"
        ),
        (
            f"%PFER-micro {micro_pfer:.2f} "
            f"[ {pfer_cost:.2f} / {pfer_ref_segments} reference phones ]"
        ),
        (
            f"%PFER-macro {macro_pfer:.2f} "
            f"[ mean over {len(rows)} languages ]"
            if macro_pfer is not None
            else "%PFER-macro unavailable"
        ),
        f"%SER {100.0 - exact_rate:.2f} [ {utterances - exact_utterances} / {utterances} ]",
        (
            f"Scored {utterances} utterances across {len(rows)} languages; "
            f"missing={','.join(missing) if missing else 'none'}."
        ),
        "=" * 80,
        "LANGUAGE RESULTS",
        "",
    ]
    for row in rows:
        per_lines.append(
            f"{row['language']} %PER {row['phone_error_rate']:.2f} "
            f"[ {row['token_errors']} / {row['ref_tokens']}, "
            f"{row['insertions']} ins, {row['deletions']} del, "
            f"{row['substitutions']} sub ] "
            f"%PFER {row['pfer']:.2f} "
            f"[ {row['pfer_cost']:.2f} / {row['pfer_ref_segments']} phones ] "
            f"utterances {row['utterances']}"
        )
    per_lines.extend(["", "=" * 80, "PFER TABLE", "", *lines])
    (args.result_dir / "per_summary.txt").write_text(
        "\n".join(per_lines) + "\n", encoding="utf-8"
    )

    # Interactive/PBS drivers call this after each language with
    # --allow-partial. Avoid repeatedly rebuilding an increasingly large
    # SpeechBrain alignment report; the final call (with all languages present)
    # writes it once.
    if missing:
        print("\n".join(lines))
        print(
            "Skipping aggregate SpeechBrain per.txt until every language "
            "result is present."
        )
        return

    # Match mpd_eval_v4/IF-MDD exactly: aggregate every language and let
    # SpeechBrain ErrorRateStats write the full per-utterance alignment report.
    # New decode JSONL files already contain ref_phones/hyp_phones.  Older runs
    # contain only continuous IPA strings, which we segment with the same
    # PanPhon ipa_segs() implementation used by the decoder.
    if args.panphon_site_packages.is_dir():
        sys.path.insert(0, str(args.panphon_site_packages.resolve()))
    import panphon

    feature_table = panphon.FeatureTable()
    phone_rows = []
    if args.speechbrain_languages == "all":
        report_languages = LANGUAGES
    else:
        report_languages = tuple(
            language.strip()
            for language in args.speechbrain_languages.split(",")
            if language.strip()
        )
        invalid = sorted(set(report_languages) - set(LANGUAGES))
        if invalid:
            raise ValueError(
                "Unknown --speechbrain-languages values: " + ", ".join(invalid)
            )
    for language in report_languages:
        predictions = args.result_dir / language / "hypotheses.jsonl"
        if not predictions.is_file():
            continue
        with predictions.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    ref_phones = row.get("ref_phones") or feature_table.ipa_segs(
                        row["reference"]
                    )
                    hyp_phones = row.get("hyp_phones") or feature_table.ipa_segs(
                        row["hypothesis"]
                    )
                    cut_id = row["cut_id"]
                except KeyError as exc:
                    raise ValueError(
                        f"{predictions}:{line_number} is missing {exc.args[0]!r}"
                    ) from exc
                phone_rows.append(
                    {
                        "cut_id": f"{language}/{cut_id}",
                        "ref_phones": ref_phones,
                        "hyp_phones": hyp_phones,
                    }
                )
    if not phone_rows:
        raise ValueError(f"No hypotheses.jsonl rows found below {args.result_dir}")
    score_summary = write_phone_scores(phone_rows, args.result_dir)
    shutil.copyfile(
        score_summary["outputs"]["mpd_eval_v4_style_report"],
        args.result_dir / "per.txt",
    )
    print("\n".join(lines))
    print(
        f"SpeechBrain/mpd_eval PER ({','.join(report_languages)}): "
        f"{score_summary['per']:.2f}; "
        f"report: {args.result_dir / 'per.txt'}"
    )


if __name__ == "__main__":
    main()
