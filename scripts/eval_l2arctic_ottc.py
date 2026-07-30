#!/usr/bin/env python3
"""Greedy-decode a ZipA CTC-family checkpoint on L2-ARCTIC SHAR."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import sentencepiece as spm
import torch
from lhotse import CutSet, Fbank
from lhotse.dataset import K2SpeechRecognitionDataset, OnTheFlyFeatures, SimpleCutSampler
from lhotse.dataset.iterable_dataset import IterableDatasetWrapper
from torch.utils.data import DataLoader


ZIPA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ZIPA_ROOT / "zipformer_crctc"))
sys.path.insert(0, str(ZIPA_ROOT / "icefall"))

from icefall.decode import ctc_greedy_search  # noqa: E402
from icefall.utils import AttributeDict  # noqa: E402
from score_phone_predictions import write_phone_scores  # noqa: E402
from train import get_model  # noqa: E402


NORMALIZATIONS = {
    "ɡ": "g", "ɛ̈": "ɛ", "j̈": "j", "ü": "u", "k̈": "k",
    "ɔ̈": "ɔ", "ʏ̈": "ʏ", "ɑ̈": "ɑ", "ɥ̈": "ɥ", "ï": "i",
    "ö": "o", "ɪ̈": "ɪ", "ÿ": "y", "ä": "a", "g̈": "g",
    "ə̈": "ə", "ẅ": "w", "ø̈": "ø", "ë": "e", "j̩̩̩̩": "j̩",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--test-shar-dir", type=Path,
        default=ZIPA_ROOT / "data/l2arctic_zipa_ipa_shar_16k/test",
    )
    parser.add_argument(
        "--source-manifest", type=Path,
        default=Path("/work/gm64/m64000/IF-MDD/data/l2arctic_zipa_ipa_ctc/test.json"),
    )
    parser.add_argument(
        "--tokenizer", type=Path,
        default=ZIPA_ROOT / "ipa_simplified/unigram_127.model",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-duration", type=float, default=120.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--expected-sampling-rate", type=int, default=16000)
    return parser.parse_args()


def normalize_phone(phone: str) -> str:
    phone = "".join(phone.split())
    for source, target in NORMALIZATIONS.items():
        phone = phone.replace(source, target)
    return phone


def edit_counts(ref, hyp) -> Counter:
    rows, cols = len(ref) + 1, len(hyp) + 1
    dp = [[0] * cols for _ in range(rows)]
    back = [[None] * cols for _ in range(rows)]
    for i in range(1, rows):
        dp[i][0], back[i][0] = i, "D"
    for j in range(1, cols):
        dp[0][j], back[0][j] = j, "I"
    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j], back[i][j] = dp[i - 1][j - 1], "C"
                continue
            candidates = [
                (dp[i - 1][j - 1] + 1, "S"),
                (dp[i - 1][j] + 1, "D"),
                (dp[i][j - 1] + 1, "I"),
            ]
            dp[i][j], back[i][j] = min(candidates, key=lambda item: item[0])
    counts = Counter()
    i, j = len(ref), len(hyp)
    while i or j:
        op = back[i][j]
        counts[op] += 1
        if op in ("C", "S"):
            i -= 1
            j -= 1
        elif op == "D":
            i -= 1
        else:
            j -= 1
    counts["N"] = len(ref)
    return counts


def segment_phones(text: str, phone_vocab) -> tuple[list[str], int]:
    """Segment an unspaced IPA prediction using the reference phone inventory."""
    best = [None] * (len(text) + 1)
    best[len(text)] = (0, 0, [])
    for index in range(len(text) - 1, -1, -1):
        options = []
        for phone in phone_vocab:
            if text.startswith(phone, index) and best[index + len(phone)] is not None:
                unk, count, seq = best[index + len(phone)]
                options.append((unk, count + 1, [phone] + seq))
        if best[index + 1] is not None:
            unk, count, seq = best[index + 1]
            options.append((unk + 1, count + 1, [text[index]] + seq))
        best[index] = min(options, key=lambda item: (item[0], item[1]))
    unknown, _, phones = best[0]
    return phones, unknown


def load_test_references(path: Path):
    manifest = json.loads(path.read_text())
    refs = {}
    vocab = set()
    for wav_key, item in manifest.items():
        phones = [normalize_phone(phone) for phone in item["perceived_train_target"].split()]
        phones = [phone for phone in phones if phone]
        refs[str(Path(item.get("wav", wav_key)).resolve())] = phones
        vocab.update(phones)
    return refs, sorted(vocab, key=lambda phone: (-len(phone), phone))


def public_small_params() -> AttributeDict:
    """Architecture published with zipa-small-crctc averaged weights."""
    return AttributeDict({
        "feature_dim": 80,
        "subsampling_factor": 4,
        "vocab_size": 127,
        "num_encoder_layers": "2,2,3,4,3,2",
        "downsampling_factor": "1,2,4,8,4,2",
        "feedforward_dim": "512,768,1024,1536,1024,768",
        "num_heads": "4,4,4,8,4,4",
        "encoder_dim": "192,256,384,512,384,256",
        "query_head_dim": "32",
        "value_head_dim": "12",
        "pos_head_dim": "4",
        "pos_dim": 48,
        "encoder_unmasked_dim": "192,192,256,256,256,192",
        "cnn_module_kernel": "31,31,15,15,15,31",
        "decoder_dim": 512,
        "joiner_dim": 512,
        "attention_decoder_dim": 512,
        "attention_decoder_num_layers": 6,
        "attention_decoder_attention_dim": 512,
        "attention_decoder_num_heads": 8,
        "attention_decoder_feedforward_dim": 2048,
        "causal": False,
        "chunk_size": "16,32,64,-1",
        "left_context_frames": "64,128,256,-1",
        "use_transducer": False,
        "use_ctc": True,
        "use_attention_decoder": False,
        "use_cr_ctc": True,
        "use_unsup_cr_ctc": False,
        "ctc_loss_type": "public_crctc",
    })


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    if "model" in checkpoint:
        excluded = {
            "model", "model_avg", "optimizer", "scheduler", "grad_scaler", "sampler"
        }
        params = AttributeDict({
            key: value for key, value in checkpoint.items() if key not in excluded
        })
        state_dict = checkpoint["model"]
    else:
        params = public_small_params()
        state_dict = checkpoint

    model = get_model(params)
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {"ctc_weight_output.weight", "ctc_weight_output.bias"}
    if set(incompatible.missing_keys) - allowed_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model mismatch: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return model.to(device).eval(), params


def make_dataloader(shar_dir: Path, max_duration: float, num_workers: int):
    cut_paths = sorted(shar_dir.glob("cuts.*.jsonl.gz"))
    recording_paths = [
        shar_dir / f"recording.{path.name[len('cuts.'):-len('.jsonl.gz')]}.tar"
        for path in cut_paths
    ]
    if not cut_paths or not all(path.is_file() for path in recording_paths):
        raise FileNotFoundError(f"Missing paired SHAR files in {shar_dir}")
    cuts = CutSet.from_shar(
        {"cuts": [str(path) for path in cut_paths],
         "recording": [str(path) for path in recording_paths]},
        split_for_dataloading=True,
    )
    dataset = K2SpeechRecognitionDataset(
        input_strategy=OnTheFlyFeatures(Fbank()), return_cuts=True
    )
    sampler = SimpleCutSampler(cuts, max_duration=max_duration, shuffle=False)
    iterable = IterableDatasetWrapper(dataset=dataset, sampler=sampler)
    return DataLoader(iterable, batch_size=None, num_workers=num_workers)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this script on an interactive GPU node")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    references, phone_vocab = load_test_references(args.source_manifest)
    model, params = load_model(args.checkpoint, device)
    dataloader = make_dataloader(args.test_shar_dir, args.max_duration, args.num_workers)

    token_totals, phone_totals = Counter(), Counter()
    unknown_segments = 0
    rows = []
    seen_cut_ids = set()
    processed = 0
    for batch_idx, batch in enumerate(dataloader):
        features = batch["inputs"].to(device)
        feature_lens = batch["supervisions"]["num_frames"].to(device)
        encoder_out, encoder_out_lens = model.forward_encoder(features, feature_lens)
        log_probs = model.ctc_output(encoder_out)
        hyp_ids_batch = ctc_greedy_search(
            log_probs,
            encoder_out_lens,
            blank_id=tokenizer.piece_to_id("<blk>"),
        )

        for cut, hyp_ids in zip(batch["supervisions"]["cut"], hyp_ids_batch):
            if cut.sampling_rate != args.expected_sampling_rate:
                raise RuntimeError(
                    f"Cut {cut.id} has sampling_rate={cut.sampling_rate}; "
                    f"expected {args.expected_sampling_rate}. Rebuild or resample SHAR "
                    "before feature extraction."
                )
            if cut.id in seen_cut_ids:
                raise RuntimeError(
                    f"Duplicate test cut {cut.id}; check SHAR worker splitting"
                )
            seen_cut_ids.add(cut.id)
            wav = str(Path(cut.supervisions[0].custom["wav"]).resolve())
            ref_phones = references[wav]
            ref_text = "".join(ref_phones)
            ref_ids = tokenizer.encode(ref_text, out_type=int)
            hyp_text = tokenizer.decode(hyp_ids).replace(" ", "")
            hyp_phones, unknown = segment_phones(hyp_text, phone_vocab)
            unknown_segments += unknown

            token_counts = edit_counts(ref_ids, hyp_ids)
            phone_counts = edit_counts(ref_phones, hyp_phones)
            token_totals.update(token_counts)
            phone_totals.update(phone_counts)
            rows.append({
                "cut_id": cut.id,
                "wav": wav,
                "ref_phones": ref_phones,
                "hyp_phones": hyp_phones,
                "ref_text": ref_text,
                "hyp_text": hyp_text,
                "ref_token_ids": ref_ids,
                "hyp_token_ids": hyp_ids,
                "token_edits": dict(token_counts),
                "phone_edits": dict(phone_counts),
                "unknown_hyp_symbols": unknown,
            })
            processed += 1
            if args.limit and processed >= args.limit:
                break
        print(f"decoded={processed}", flush=True)
        if args.limit and processed >= args.limit:
            break

    if not args.limit and processed != len(references):
        raise RuntimeError(
            f"Expected {len(references)} unique test cuts, decoded {processed}"
        )

    def rate(counts):
        return 100.0 * (counts["S"] + counts["D"] + counts["I"]) / max(counts["N"], 1)

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "ctc_loss_type": params.ctc_loss_type,
        "test_cuts": processed,
        "token_error_rate": rate(token_totals),
        "token_counts": dict(token_totals),
        "ipa_phone_per": rate(phone_totals),
        "phone_counts": dict(phone_totals),
        "unknown_hyp_symbols": unknown_segments,
        "sampling_rate": args.expected_sampling_rate,
        "scorer": "greedy CTC; token TER on SentencePiece ids; IPA PER via longest-match segmentation using the L2 reference phone inventory",
    }
    with (args.output_dir / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.output_dir / "ref_hyp.tsv").open("w") as stream:
        stream.write("cut_id\treference\thypothesis\n")
        for row in rows:
            reference = " ".join(row["ref_phones"])
            hypothesis = " ".join(row["hyp_phones"])
            stream.write(f'{row["cut_id"]}\t{reference}\t{hypothesis}\n')
    per_score_summary = write_phone_scores(rows, args.output_dir)
    summary["mpd_eval_v4_style_per"] = per_score_summary["per"]
    summary["per_score_outputs"] = per_score_summary["outputs"]
    summary["sclite_command"] = per_score_summary["sclite_command"]
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
