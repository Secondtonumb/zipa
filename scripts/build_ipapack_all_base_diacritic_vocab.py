#!/usr/bin/env python3
"""Build the multilingual base-phone vocabulary for the IPA Pack++ ablation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import sentencepiece as spm

ZIPA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ZIPA_ROOT / "zipformer_crctc"))

from ipa_target_tokenizer import DIACRITICS, SPECIAL_TOKENS  # noqa: E402


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bpe-model",
        type=Path,
        default=ZIPA_ROOT / "ipa_simplified" / "unigram_127.model",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ZIPA_ROOT
        / "ipa_simplified"
        / "ipapack_all_base_diacritic_vocab.json",
    )
    return parser.parse_args()


def main() -> None:
    args = get_args()
    sentencepiece = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    original_tokens = [
        sentencepiece.id_to_piece(index)
        for index in range(sentencepiece.get_piece_size())
    ]
    if tuple(original_tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
        raise ValueError("The 127-token model has an unexpected special-token prefix")
    ordered = [
        token
        for token in original_tokens[len(SPECIAL_TOKENS) :]
        if token not in DIACRITICS
    ]
    removed = [
        token
        for token in original_tokens[len(SPECIAL_TOKENS) :]
        if token in DIACRITICS
    ]
    if tuple(removed) != DIACRITICS:
        raise ValueError(f"Modifier inventory mismatch: {removed}")
    payload = {
        "schema_version": 1,
        "source": str(args.bpe_model.resolve()),
        "construction": "127-token inventory minus the exact 15 modifier tokens",
        "removed_modifiers": list(DIACRITICS),
        "vocabularies": {
            "unicode_reduced": {
                "tokens": [*SPECIAL_TOKENS, *ordered],
            },
            "panphon_base": {
                "tokens": [*SPECIAL_TOKENS, *ordered],
            }
        },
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
                "base_vocab_size": len(SPECIAL_TOKENS) + len(ordered),
                "removed_modifiers": len(removed),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
