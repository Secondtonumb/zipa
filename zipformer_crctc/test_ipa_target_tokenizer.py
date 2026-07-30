import json
import tempfile
import unittest
from pathlib import Path

import sentencepiece as spm

from ipa_target_tokenizer import (
    DIACRITICS,
    IpaTargetTokenizer,
    remove_all_diacritics,
    reduce_suprasegmentals,
    segment_ipa_phones,
    split_base_and_diacritics,
    transform_phone_sequence,
)


class TestIpaTargetTokenizer(unittest.TestCase):
    def test_pow_sm_example(self):
        self.assertEqual(segment_ipa_phones("pʰaːt̚"), ["pʰ", "aː", "t̚"])
        self.assertEqual(
            transform_phone_sequence("pʰaːt̚", "panphon"),
            ["pʰ", "aː", "t̚"],
        )
        self.assertEqual(
            transform_phone_sequence("pʰaːt̚", "panphon_reduced"),
            ["pʰ", "a", "t"],
        )
        self.assertEqual(reduce_suprasegmentals("pʰaːt̚"), "pʰat")

    def test_multilabel_split(self):
        base, labels = split_base_and_diacritics("ãː")
        self.assertEqual(base, "a")
        self.assertEqual(labels[DIACRITICS.index("̃")], 1)
        self.assertEqual(labels[DIACRITICS.index("ː")], 1)
        self.assertEqual(sum(labels), 2)

    def test_remove_all_diacritics(self):
        self.assertEqual(
            remove_all_diacritics("pʰãːt̪ə˞"),
            "patə",
        )
        sp = spm.SentencePieceProcessor(
            model_file="ipa_simplified/unigram_127.model"
        )
        tokenizer = IpaTargetTokenizer(
            "unicode_no_modifiers",
            sp,
            "ipa_simplified/ipapack_all_base_diacritic_vocab.json",
        )
        ids = tokenizer.encode("pʰãːt̪ə˞", out_type=int)
        self.assertEqual(tokenizer.get_piece_size(), 112)
        self.assertEqual(tokenizer.decode(ids), "patə")

    def test_phone_vocab_round_trip(self):
        payload = {
            "vocabularies": {
                "panphon": {
                    "tokens": [
                        "<blk>",
                        "<sos/eos>",
                        "<unk>",
                        "▁",
                        "pʰ",
                        "aː",
                        "t̚",
                    ]
                }
            }
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            vocab = Path(temp_dir) / "vocab.json"
            vocab.write_text(json.dumps(payload), encoding="utf-8")
            sp = spm.SentencePieceProcessor(
                model_file="ipa_simplified/unigram_127.model"
            )
            tokenizer = IpaTargetTokenizer("panphon", sp, vocab)
            ids = tokenizer.encode("pʰaːt̚", out_type=int)
            self.assertEqual(ids, [3, 4, 5, 6])
            self.assertEqual(tokenizer.decode(ids), "pʰaːt̚")


if __name__ == "__main__":
    unittest.main()
