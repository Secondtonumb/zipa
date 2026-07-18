#!/usr/bin/env python3
"""Convert IF-MDD L2-ARCTIC IPA manifests to ZipA-compatible SHAR."""

import argparse
import json
import re
from pathlib import Path

import sentencepiece as spm
from lhotse import Recording, SupervisionSegment, fastcopy
from lhotse.shar.writers import SharWriter


ZIPA_NORMALIZATIONS = {
    "ɡ": "g",
    "ɛ̈": "ɛ",
    "j̈": "j",
    "ü": "u",
    "k̈": "k",
    "ɔ̈": "ɔ",
    "ʏ̈": "ʏ",
    "ɑ̈": "ɑ",
    "ɥ̈": "ɥ",
    "ï": "i",
    "ö": "o",
    "ɪ̈": "ɪ",
    "ÿ": "y",
    "ä": "a",
    "g̈": "g",
    "ə̈": "ə",
    "ẅ": "w",
    "ø̈": "ø",
    "ë": "e",
    "j̩̩̩̩": "j̩",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest-root",
        type=Path,
        default=Path("/work/gm64/m64000/IF-MDD/data/l2arctic_zipa_ipa_ctc"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/work/gm64/m64000/zipa/data/l2arctic_zipa_ipa_shar_16k"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/work/gm64/m64000/zipa/ipa_simplified/unigram_127.model"),
    )
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--sampling-rate", type=int, default=16000)
    parser.add_argument(
        "--target-field", choices=["perceived_train_target", "canonical_aligned"],
        default="perceived_train_target",
    )
    return parser.parse_args()


def normalize_ipa(text: str) -> str:
    text = re.sub(r"\s+", "", text)
    for source, target in ZIPA_NORMALIZATIONS.items():
        text = text.replace(source, target)
    return text


def prepare_split(
    manifest_path: Path,
    output_dir: Path,
    target_field: str,
    tokenizer: spm.SentencePieceProcessor,
    shard_size: int,
    sampling_rate: int,
) -> dict:
    entries = json.loads(manifest_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    total_duration = 0.0
    num_unk = 0

    with SharWriter(
        output_dir, fields={"recording": "flac"}, shard_size=shard_size
    ) as writer:
        for index, (wav_key, item) in enumerate(entries.items()):
            wav_path = Path(item.get("wav", wav_key))
            if not wav_path.is_file():
                raise FileNotFoundError(wav_path)

            recording_id = f"{item['spk_id']}_{wav_path.stem}"
            recording = Recording.from_file(wav_path, recording_id=recording_id)
            source_sampling_rate = recording.sampling_rate
            if source_sampling_rate != sampling_rate:
                recording = recording.resample(sampling_rate)
            text = normalize_ipa(item[target_field])
            token_ids = tokenizer.encode(text, out_type=int)
            num_unk += sum(token == tokenizer.unk_id() for token in token_ids)
            if not token_ids:
                raise ValueError(f"Empty target after tokenization: {wav_path}")

            cut = recording.to_cut()
            supervision = SupervisionSegment(
                id=f"{recording_id}_{index:05d}",
                recording_id=recording_id,
                start=0.0,
                duration=recording.duration,
                channel=0,
                text=text,
                speaker=item["spk_id"],
                custom={
                    "wav": str(wav_path),
                    "target_field": target_field,
                    "source_sampling_rate": source_sampling_rate,
                },
            )
            cut = fastcopy(cut, supervisions=[supervision])
            writer.write(cut)
            total_duration += recording.duration

    return {
        "manifest": str(manifest_path),
        "output": str(output_dir),
        "cuts": len(entries),
        "hours": total_duration / 3600,
        "unknown_tokens": num_unk,
        "sampling_rate": sampling_rate,
    }


def main() -> None:
    args = parse_args()
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    split_map = {
        "train": "train-train.json",
        "dev": "train-dev.json",
        "test": "test.json",
    }
    summary = {
        split: prepare_split(
            args.manifest_root / filename,
            args.output_root / split,
            args.target_field,
            tokenizer,
            args.shard_size,
            args.sampling_rate,
        )
        for split, filename in split_map.items()
    }
    summary["target_field"] = args.target_field
    summary["tokenizer"] = str(args.tokenizer)
    summary["sampling_rate"] = args.sampling_rate
    (args.output_root / "metadata.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
