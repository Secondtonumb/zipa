"""IPA target tokenizers for the English diacritic ablation experiments.

The existing ZipA tokenizer represents IPA as Unicode code points.  This
module also supports phone-level targets where a base phone and its attached
diacritics are one class, matching the PanPhon-style comparison in POWSM.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm


DIACRITICS: tuple[str, ...] = (
    "ʰ",
    "ʲ",
    "ʷ",
    "ʼ",
    "ː",
    "˞",
    "ˠ",
    "ˤ",
    "̃",
    "̚",
    "̥",
    "̩",
    "̪",
    "̴",
    "̺",
)

# POWSM's reduced example /pʰaːt̚/ -> /pʰ//a//t/ removes the length
# and no-audible-release marks while retaining phone-internal aspiration.
SUPRASEGMENTALS: frozenset[str] = frozenset(("ː", "̚"))
TIE_BARS: frozenset[str] = frozenset(("͡", "͜"))
SPECIAL_TOKENS: tuple[str, ...] = ("<blk>", "<sos/eos>", "<unk>", "▁")


def _is_attached_mark(char: str) -> bool:
    return char in DIACRITICS or unicodedata.combining(char) != 0


def segment_ipa_phones(text: str) -> list[str]:
    """Group a contiguous IPA string into base+diacritic phone units.

    IPA Pack++ English supervision has no phone separators.  Modifier letters
    and combining marks attach to the preceding base; tie bars additionally
    join the following base into the same phone.
    """

    phones: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if _is_attached_mark(char):
            if phones:
                phones[-1] += char
            index += 1
            continue

        phone = char
        index += 1
        while index < len(text) and _is_attached_mark(text[index]):
            phone += text[index]
            index += 1
        if index < len(text) and text[index] in TIE_BARS:
            phone += text[index]
            index += 1
            if index < len(text):
                phone += text[index]
                index += 1
                while index < len(text) and _is_attached_mark(text[index]):
                    phone += text[index]
                    index += 1
        phones.append(phone)
    return phones


def reduce_suprasegmentals(text: str) -> str:
    return "".join(char for char in text if char not in SUPRASEGMENTALS)


def remove_all_diacritics(text: str) -> str:
    """Remove every modifier token represented by the IPA Pack++ vocabulary."""
    return "".join(char for char in text if char not in DIACRITICS)


def split_base_and_diacritics(phone: str) -> tuple[str, list[int]]:
    labels = [int(mark in phone) for mark in DIACRITICS]
    base = "".join(char for char in phone if char not in DIACRITICS)
    return base, labels


def transform_phone_sequence(text: str, mode: str) -> list[str]:
    phones = segment_ipa_phones(text)
    if mode == "panphon":
        return phones
    if mode == "panphon_reduced":
        return [
            reduced
            for phone in phones
            if (reduced := reduce_suprasegmentals(phone))
        ]
    if mode == "panphon_base_diacritic_multilabel":
        return [
            base
            for phone in phones
            if (base := split_base_and_diacritics(phone)[0])
        ]
    raise ValueError(f"Unsupported phone target mode: {mode}")


class IpaTargetTokenizer:
    """Small adapter exposing the SentencePiece methods used by train.py."""

    def __init__(
        self,
        mode: str,
        sentencepiece: spm.SentencePieceProcessor,
        vocab_path: str | Path | None = None,
    ) -> None:
        self.mode = mode
        self.sentencepiece = sentencepiece
        self.tokens: list[str] | None = None
        self.token_to_id: dict[str, int] | None = None

        if mode.startswith("panphon") or mode == "unicode_no_modifiers":
            if not vocab_path:
                raise ValueError(f"{mode} requires --target-vocab")
            payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
            vocabularies = payload["vocabularies"]
            if mode == "panphon_base_diacritic_multilabel":
                vocab_key = "panphon_base"
            elif mode == "unicode_no_modifiers":
                vocab_key = "unicode_reduced"
            else:
                vocab_key = mode
            self.tokens = list(vocabularies[vocab_key]["tokens"])
            self.token_to_id = {
                token: index for index, token in enumerate(self.tokens)
            }
            if tuple(self.tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
                raise ValueError("Target vocabulary has invalid special-token prefix")

    @property
    def diacritic_labels(self) -> tuple[str, ...]:
        if self.mode == "panphon_base_diacritic_multilabel":
            return DIACRITICS
        return ()

    def piece_to_id(self, piece: str) -> int:
        if self.token_to_id is None:
            return int(self.sentencepiece.piece_to_id(piece))
        return self.token_to_id.get(piece, self.token_to_id["<unk>"])

    def get_piece_size(self) -> int:
        if self.tokens is None:
            return int(self.sentencepiece.get_piece_size())
        return len(self.tokens)

    def _encode_one(self, text: str) -> list[int]:
        if self.mode == "unicode":
            return list(self.sentencepiece.encode(text, out_type=int))
        if self.mode == "unicode_reduced":
            return list(
                self.sentencepiece.encode(
                    reduce_suprasegmentals(text), out_type=int
                )
            )
        if self.mode == "unicode_no_modifiers":
            assert self.token_to_id is not None
            pieces = self.sentencepiece.encode(
                remove_all_diacritics(text), out_type=str
            )
            unknown = self.token_to_id["<unk>"]
            return [self.token_to_id.get(piece, unknown) for piece in pieces]
        assert self.token_to_id is not None
        pieces = ["▁", *transform_phone_sequence(text, self.mode)]
        unknown = self.token_to_id["<unk>"]
        return [self.token_to_id.get(piece, unknown) for piece in pieces]

    def encode(self, texts, out_type=int):
        single = isinstance(texts, str)
        rows = [self._encode_one(text) for text in ([texts] if single else texts)]
        if out_type is str:
            rows = [[self.id_to_piece(index) for index in row] for row in rows]
        elif out_type is not int:
            raise ValueError(f"Unsupported out_type={out_type}")
        return rows[0] if single else rows

    def encode_with_diacritics(
        self, texts: Sequence[str]
    ) -> tuple[list[list[int]], list[list[list[int]]]]:
        if self.mode != "panphon_base_diacritic_multilabel":
            raise RuntimeError("Diacritic labels requested for a non-multilabel mode")
        assert self.token_to_id is not None
        unknown = self.token_to_id["<unk>"]
        all_ids: list[list[int]] = []
        all_labels: list[list[list[int]]] = []
        for text in texts:
            phone_ids = [self.token_to_id["▁"]]
            labels = [[0] * len(DIACRITICS)]
            for phone in segment_ipa_phones(text):
                base, phone_labels = split_base_and_diacritics(phone)
                if not base:
                    continue
                phone_ids.append(self.token_to_id.get(base, unknown))
                labels.append(phone_labels)
            all_ids.append(phone_ids)
            all_labels.append(labels)
        return all_ids, all_labels

    def id_to_piece(self, index: int) -> str:
        if self.tokens is None:
            return str(self.sentencepiece.id_to_piece(int(index)))
        if 0 <= int(index) < len(self.tokens):
            return self.tokens[int(index)]
        return "<unk>"

    def decode(self, ids: Iterable[int]) -> str:
        if self.tokens is None:
            return str(self.sentencepiece.decode(list(ids)))
        return "".join(
            self.id_to_piece(index)
            for index in ids
            if self.id_to_piece(index) not in SPECIAL_TOKENS
        )
