#!/usr/bin/env python3
"""Build deterministic English PanPhon-style target vocabularies from SHAR."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

ZIPA_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ZIPA_ROOT / "zipformer_crctc"))

from ipa_target_tokenizer import (  # noqa: E402
    SPECIAL_TOKENS,
    transform_phone_sequence,
)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ZIPA_ROOT
        / "ipa_simplified"
        / "english_ipa_target_vocabs.json",
    )
    parser.add_argument("--max-cuts", type=int, default=0)
    return parser


def english_train_dirs() -> list[Path]:
    data_root = ZIPA_ROOT / "data" / "ipapack_plus_all"
    directories = sorted(
        (data_root / "ipapack_plus_2" / "librispeech_shar").glob("train-*")
    )
    for package in ("ipapack_plus_5", "ipapack_plus_6"):
        directories.extend(
            sorted((data_root / package / "cv_shar").glob("en_train_*"))
        )
    return [path for path in directories if path.is_dir()]


def main() -> None:
    args = get_parser().parse_args()
    modes = ("panphon", "panphon_reduced", "panphon_base_diacritic_multilabel")
    counters = {mode: Counter() for mode in modes}
    cuts = 0
    directories = english_train_dirs()
    for directory in directories:
        for cuts_path in sorted(directory.glob("cuts.*.jsonl.gz")):
            with gzip.open(cuts_path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not row.get("supervisions"):
                        continue
                    text = row["supervisions"][0]["text"]
                    for mode in modes:
                        counters[mode].update(
                            transform_phone_sequence(text, mode)
                        )
                    cuts += 1
                    if args.max_cuts and cuts >= args.max_cuts:
                        break
            if args.max_cuts and cuts >= args.max_cuts:
                break
        if args.max_cuts and cuts >= args.max_cuts:
            break

    payload = {
        "schema_version": 1,
        "source": "IPA Pack++ English LibriSpeech train + Common Voice en_train",
        "cuts_scanned": cuts,
        "train_shar_dirs": [str(path.resolve()) for path in directories],
        "vocabularies": {},
    }
    for mode, counter in counters.items():
        vocab_key = (
            "panphon_base"
            if mode == "panphon_base_diacritic_multilabel"
            else mode
        )
        ordered = sorted(counter, key=lambda token: (-counter[token], token))
        payload["vocabularies"][vocab_key] = {
            "tokens": [*SPECIAL_TOKENS, *ordered],
            "counts": {token: counter[token] for token in ordered},
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "cuts_scanned": cuts,
                "vocab_sizes": {
                    key: len(value["tokens"])
                    for key, value in payload["vocabularies"].items()
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
