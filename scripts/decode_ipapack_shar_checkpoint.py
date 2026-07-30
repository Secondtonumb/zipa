#!/usr/bin/env python3
"""Greedy CTC decode for an IPA Pack SHAR split and an Icefall checkpoint."""

import argparse
import json
import logging
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ZIPA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ZIPA_ROOT / "icefall"))
sys.path.insert(0, str(ZIPA_ROOT / "zipformer_crctc"))

import sentencepiece as spm  # noqa: E402
from tqdm.auto import tqdm  # noqa: E402

from asr_datamodule import MultilingualAsrDataModule  # noqa: E402
from icefall.decode import ctc_greedy_search  # noqa: E402
from score_phone_predictions import write_phone_scores  # noqa: E402
from speechbrain.utils.edit_distance import wer_details_for_batch  # noqa: E402
from train import _edit_counts, get_model, get_params  # noqa: E402
from ifmdd_losses import (  # noqa: E402
    s3t2_greedy_complete,
    s3t2_star_star_greedy_complete,
    s3t2_topology_viterbi,
)
from ipa_target_tokenizer import DIACRITICS, IpaTargetTokenizer  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--public-model-size",
        choices=("auto", "small", "large"),
        default="auto",
        help=(
            "Architecture to use when checkpoint is a public bare state_dict. "
            "'auto' infers it from the checkpoint filename."
        ),
    )
    parser.add_argument(
        "--shar-dir",
        type=str,
        default="",
        help=(
            "Comma-separated SHAR directories. If empty, discover every dev "
            "directory under data/ipapack_plus_all."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bpe-model",
        type=Path,
        default=ZIPA_ROOT / "ipa_simplified/unigram_127.model",
    )
    parser.add_argument(
        "--target-vocab",
        type=Path,
        default=None,
        help=(
            "Vocabulary JSON for PanPhon target modes. By default use the "
            "target_vocab path saved in the checkpoint."
        ),
    )
    parser.add_argument(
        "--diacritic-threshold",
        type=float,
        default=0.5,
        help="Modifier probability threshold for multilabel reconstruction.",
    )
    parser.add_argument(
        "--save-diacritic-probabilities",
        action="store_true",
        help=(
            "Store every decoded position's modifier probabilities in JSONL. "
            "Disabled by default because complete-split output is very large."
        ),
    )
    parser.add_argument("--max-duration", type=int, default=120)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument(
        "--max-cuts",
        type=int,
        default=0,
        help="Decode at most this many cuts; 0 decodes the complete split.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--use-fp16",
        action="store_true",
        help="Use CUDA bfloat16 autocast, matching the training recipe.",
    )
    parser.add_argument(
        "--panphon-site-packages",
        type=Path,
        default=ZIPA_ROOT / ".deps/panphon_site",
    )
    parser.add_argument(
        "--subphonetic-decode",
        choices=("topology_viterbi", "topology_greedy_complete"),
        default="topology_viterbi",
        help=(
            "For subphonetic checkpoints, decode either the best legal "
            "full-frame topology path or the legacy collapsed greedy path."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing decode result in output-dir.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the interactive tqdm progress bar.",
    )
    return parser


def discover_dev_shar_dirs() -> list[Path]:
    root = ZIPA_ROOT / "data/ipapack_plus_all"
    directories = {
        path.parent
        for path in root.rglob("cuts.*.jsonl.gz")
        if re.search(r"(^|[/_-])dev([/_-]|$)", str(path.parent))
    }
    if not directories:
        raise FileNotFoundError(f"No dev SHAR directories found below {root}")
    return sorted(directories)


def public_model_params(checkpoint_path: Path, model_size: str):
    if model_size == "auto":
        name = checkpoint_path.name.lower()
        if "large" in name:
            model_size = "large"
        elif "small" in name:
            model_size = "small"
        else:
            raise ValueError(
                "Cannot infer public model size from checkpoint filename; "
                "pass --public-model-size small or large"
            )

    params = get_params()
    params.update(
        {
            "vocab_size": 127,
            "blank_id": 0,
            "sos_id": 1,
            "eos_id": 1,
            "num_encoder_layers": (
                "4,3,4,5,4,4" if model_size == "large" else "2,2,3,4,3,2"
            ),
            "downsampling_factor": "1,2,4,8,4,2",
            "feedforward_dim": (
                "768,768,1536,2048,1536,768"
                if model_size == "large"
                else "512,768,1024,1536,1024,768"
            ),
            "num_heads": (
                "6,6,6,8,6,6" if model_size == "large" else "4,4,4,8,4,4"
            ),
            "encoder_dim": (
                "512,512,768,1024,768,512"
                if model_size == "large"
                else "192,256,384,512,384,256"
            ),
            "query_head_dim": "64" if model_size == "large" else "32",
            "value_head_dim": "48" if model_size == "large" else "12",
            "pos_head_dim": "4",
            "pos_dim": 48,
            "encoder_unmasked_dim": (
                "192,192,256,320,256,192"
                if model_size == "large"
                else "192,192,256,256,256,192"
            ),
            "cnn_module_kernel": "31,31,15,15,15,31",
            "decoder_dim": 1024 if model_size == "large" else 512,
            "joiner_dim": 1024 if model_size == "large" else 512,
            "causal": False,
            "chunk_size": "16,32,64,-1",
            "left_context_frames": "64,128,256,-1",
            "use_transducer": False,
            "use_ctc": True,
            "use_attention_decoder": False,
            "use_cr_ctc": True,
            "use_unsup_cr_ctc": False,
            "ctc_loss_type": "crctc",
        }
    )
    return params, model_size


def load_model(
    checkpoint_path: Path,
    device: torch.device,
    public_model_size: str = "auto",
):
    logging.info("Loading checkpoint: %s", checkpoint_path)
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint object: {checkpoint_path}")

    if "model" in checkpoint:
        params = get_params()
        state_keys = {
            "model",
            "model_avg",
            "optimizer",
            "scheduler",
            "sampler",
            "grad_scaler",
        }
        params.update(
            {
                key: value
                for key, value in checkpoint.items()
                if key not in state_keys
            }
        )
        state_dict = checkpoint["model"]
        checkpoint_kind = "Icefall training checkpoint"
    else:
        params, inferred_size = public_model_params(
            checkpoint_path, public_model_size
        )
        state_dict = checkpoint
        checkpoint_kind = f"public bare state_dict ({inferred_size})"
    params.rank = 0
    params.world_size = 1

    model = get_model(params)
    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
    del checkpoint

    model.to(device)
    model.eval()
    logging.info(
        "Loaded %s strictly: %.2f M parameters, loss type=%s",
        checkpoint_kind,
        sum(parameter.numel() for parameter in model.parameters()) / 1e6,
        getattr(params, "ctc_loss_type", "ctc"),
    )
    return model, params


def load_panphon(site_packages: Path):
    if site_packages.is_dir():
        sys.path.append(str(site_packages))
    try:
        import panphon
        import panphon.distance

        return panphon.FeatureTable(), panphon.distance.Distance()
    except ImportError:
        logging.warning("PanPhon unavailable; PFER will be omitted.")
        return None, None


def supervision_metadata(cut) -> dict:
    supervision = cut.supervisions[0] if cut.supervisions else None
    custom = getattr(cut, "custom", None) or {}
    shard_origin = str(custom.get("shard_origin", ""))
    if "librispeech_shar" in shard_origin:
        dataset = "librispeech"
    elif "fleurs_shar" in shard_origin:
        dataset = "fleurs"
    elif "cv_shar" in shard_origin:
        dataset = "common_voice"
    else:
        dataset = "unknown"
    source_split = Path(shard_origin).parent.name if shard_origin else None
    return {
        "recording_id": cut.recording_id,
        "duration": cut.duration,
        "language": getattr(supervision, "language", None),
        "speaker": getattr(supervision, "speaker", None),
        "dataset": dataset,
        "source_split": source_split,
        "shard_origin": shard_origin or None,
    }


def decode_multilabel_diacritics(
    model,
    encoder_out: torch.Tensor,
    encoder_out_lens: torch.Tensor,
    hypotheses: list[list[int]],
    tokenizer: IpaTargetTokenizer,
    threshold: float,
) -> tuple[list[str], list[list[list[float]]]]:
    """Attach predicted modifiers to greedy base-phone hypotheses.

    The diacritic head is trained with the same OTTC frame measure as the base
    head and a uniform target-position measure. At inference, intersect those
    two one-dimensional measures and average frame probabilities within each
    decoded base-phone position.
    """

    frame_logits = model.diacritic_output(encoder_out)
    weight_logits = model.ctc_weight_output(encoder_out).squeeze(-1)
    decoded: list[str] = []
    all_probabilities: list[list[list[float]]] = []
    for batch_index, hypothesis in enumerate(hypotheses):
        length = int(encoder_out_lens[batch_index])
        target_length = len(hypothesis)
        if target_length == 0:
            decoded.append("")
            all_probabilities.append([])
            continue

        frame_weights = torch.softmax(
            weight_logits[batch_index, :length].float(), dim=0
        )
        frame_probabilities = torch.sigmoid(
            frame_logits[batch_index, :length].float()
        )
        frame_right = torch.cumsum(frame_weights, dim=0)
        frame_left = torch.cat(
            [frame_right.new_zeros(1), frame_right[:-1]], dim=0
        )

        position_rows: list[list[float]] = []
        reconstructed: list[str] = []
        for position, token_id in enumerate(hypothesis):
            target_left = position / target_length
            target_right = (position + 1) / target_length
            overlap = (
                torch.minimum(frame_right, frame_right.new_tensor(target_right))
                - torch.maximum(frame_left, frame_left.new_tensor(target_left))
            ).clamp_min(0)
            probability = (
                (overlap.unsqueeze(1) * frame_probabilities).sum(dim=0)
                / overlap.sum().clamp_min(torch.finfo(overlap.dtype).eps)
            )
            probability_row = probability.cpu().tolist()
            position_rows.append(probability_row)

            piece = tokenizer.id_to_piece(token_id)
            if piece in ("<blk>", "<sos/eos>", "<unk>", "▁"):
                if piece == "<unk>":
                    reconstructed.append(piece)
                continue
            modifiers = "".join(
                mark
                for mark, value in zip(DIACRITICS, probability_row)
                if value >= threshold
            )
            reconstructed.append(piece + modifiers)
        decoded.append("".join(reconstructed))
        all_probabilities.append(position_rows)
    return decoded, all_probabilities


@torch.no_grad()
def main() -> None:
    args = get_parser().parse_args()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.bpe_model = args.bpe_model.expanduser().resolve()
    if args.target_vocab is not None:
        args.target_vocab = args.target_vocab.expanduser().resolve()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.bpe_model.is_file():
        raise FileNotFoundError(args.bpe_model)
    if not 0.0 <= args.diacritic_threshold <= 1.0:
        raise ValueError("--diacritic-threshold must be between 0 and 1")

    result_paths = {
        "jsonl": args.output_dir / "hypotheses.jsonl",
        "per_example_jsonl": args.output_dir / "per_example.jsonl",
        "per_example_tsv": args.output_dir / "per_example.tsv",
        "hyp": args.output_dir / "hyp.txt",
        "ref": args.output_dir / "ref.txt",
        "ref_hyp_tsv": args.output_dir / "ref_hyp.tsv",
        "reference_trn": args.output_dir / "reference_phones.trn",
        "hypothesis_trn": args.output_dir / "hypothesis_phones.trn",
        "mpd_report": args.output_dir / "per_mpd_eval_v4_style.txt",
        "mpd_summary": args.output_dir / "per_score_summary.json",
        "summary": args.output_dir / "summary.json",
        "per": args.output_dir / "per.txt",
        "per_summary": args.output_dir / "per_summary.txt",
        "log": args.output_dir / "decode.log",
    }
    existing = [path for path in result_paths.values() if path.exists()]
    if existing and not args.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Result files already exist: {names}; use --overwrite")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(result_paths["log"], mode="w", encoding="utf-8"),
        ],
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    logging.info("Device: %s", device)

    if args.shar_dir:
        shar_dirs = [
            Path(item.strip()).expanduser().resolve()
            for item in args.shar_dir.split(",")
            if item.strip()
        ]
    else:
        shar_dirs = discover_dev_shar_dirs()
    shar_value = ",".join(str(path) for path in shar_dirs)
    logging.info("Using %d SHAR directories", len(shar_dirs))

    data_args = SimpleNamespace(
        max_shards=args.max_shards,
        min_duration=0.0,
        max_duration=args.max_duration,
        valid_max_duration=None,
        num_buckets=8,
        concatenate_cuts=False,
        duration_factor=1.0,
        gap=3.0,
        return_cuts=True,
        valid_num_workers=args.num_workers,
        pin_memory=False,
        input_strategy="Fbank",
    )
    data_module = MultilingualAsrDataModule(data_args)
    cuts = data_module.cuts_from_shar_dirs(shar_value, shuffle=False)
    dataloader = data_module.valid_dataloaders(cuts)

    model, params = load_model(
        args.checkpoint,
        device,
        public_model_size=args.public_model_size,
    )
    if getattr(params, "ctc_loss_type", "") == "subphonetic_ottc":
        topology = getattr(params, "subphonetic_topology", "s3_t2_star_star")
        decode_method = args.subphonetic_decode
    else:
        decode_method = "ctc_greedy_collapse"
    logging.info("Decode method: %s", decode_method)
    sentencepiece = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    target_mode = getattr(params, "target_mode", "unicode")
    target_vocab = args.target_vocab or getattr(params, "target_vocab", None)
    if target_vocab:
        target_vocab = Path(target_vocab).expanduser().resolve()
    tokenizer = IpaTargetTokenizer(
        mode=target_mode,
        sentencepiece=sentencepiece,
        vocab_path=target_vocab,
    )
    logging.info(
        "Target mode: %s; target vocabulary: %s",
        target_mode,
        target_vocab,
    )
    feature_table, panphon_distance = load_panphon(args.panphon_site_packages)

    totals = {
        "utterances": 0,
        "ref_tokens": 0,
        "hyp_tokens": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "exact_utterances": 0,
        "blank_frames": 0,
        "decoded_frames": 0,
        "pfer_cost": 0.0,
        "pfer_ref_segments": 0,
        "pfer_utterances": 0,
        "pfer_skipped": 0,
    }
    phone_rows = []

    with (
        result_paths["jsonl"].open("w", encoding="utf-8") as jsonl_stream,
        result_paths["per_example_jsonl"].open(
            "w", encoding="utf-8"
        ) as per_example_jsonl_stream,
        result_paths["per_example_tsv"].open(
            "w", encoding="utf-8"
        ) as per_example_tsv_stream,
        result_paths["hyp"].open("w", encoding="utf-8") as hyp_stream,
        result_paths["ref"].open("w", encoding="utf-8") as ref_stream,
        result_paths["ref_hyp_tsv"].open("w", encoding="utf-8") as ref_hyp_stream,
    ):
        ref_hyp_stream.write("cut_id\treference\thypothesis\n")
        per_example_tsv_stream.write(
            "cut_id\tdataset\tsource_split\tduration\tref_phones\t"
            "hyp_phones\tsubstitutions\tdeletions\tinsertions\t"
            "errors\tper\texact\treference\thypothesis\n"
        )
        progress = tqdm(
            dataloader,
            desc="IPA Pack++ decode",
            unit="batch",
            dynamic_ncols=True,
            disable=args.no_progress or not sys.stderr.isatty(),
        )
        for batch_idx, batch in enumerate(progress):
            remaining = (
                args.max_cuts - totals["utterances"] if args.max_cuts > 0 else None
            )
            if remaining is not None and remaining <= 0:
                break

            features = batch["inputs"].to(device)
            feature_lens = batch["supervisions"]["num_frames"].to(device)
            autocast_enabled = args.use_fp16 and device.type == "cuda"
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                encoder_out, encoder_out_lens = model.forward_encoder(
                    features, feature_lens
                )
                ctc_output = model.ctc_output(encoder_out)

            best_tokens = ctc_output.argmax(dim=-1)
            if getattr(params, "ctc_loss_type", "") == "subphonetic_ottc":
                if decode_method == "topology_viterbi":
                    hypotheses = s3t2_topology_viterbi(
                        ctc_output,
                        encoder_out_lens,
                        topology=topology,
                        blank_id=params.blank_id,
                    )
                else:
                    decode_fn = (
                        s3t2_greedy_complete
                        if topology == "s3_t2"
                        else s3t2_star_star_greedy_complete
                    )
                    hypotheses = decode_fn(
                        best_tokens,
                        encoder_out_lens,
                        num_states=3,
                        blank_id=params.blank_id,
                    )
            else:
                hypotheses = ctc_greedy_search(
                    ctc_output,
                    encoder_out_lens,
                    blank_id=params.blank_id,
                )
            raw_references = list(batch["supervisions"]["text"])
            references = tokenizer.encode(raw_references, out_type=int)
            if target_mode == "panphon_base_diacritic_multilabel":
                hypothesis_ipas, diacritic_probabilities = (
                    decode_multilabel_diacritics(
                        model=model,
                        encoder_out=encoder_out,
                        encoder_out_lens=encoder_out_lens,
                        hypotheses=hypotheses,
                        tokenizer=tokenizer,
                        threshold=args.diacritic_threshold,
                    )
                )
            else:
                hypothesis_ipas = [
                    tokenizer.decode(hypothesis) for hypothesis in hypotheses
                ]
                diacritic_probabilities = [None] * len(hypotheses)
            cuts_in_batch = batch["supervisions"]["cut"]

            take = len(references) if remaining is None else min(len(references), remaining)
            for index in range(take):
                reference = references[index]
                hypothesis = hypotheses[index]
                counts = _edit_counts(reference, hypothesis)
                errors = counts["S"] + counts["D"] + counts["I"]
                # Phone/PFER scoring always uses the untouched IPA supervision,
                # including modifiers omitted from reduced target inventories.
                reference_ipa = raw_references[index]
                hypothesis_ipa = hypothesis_ipas[index]
                cut = cuts_in_batch[index]
                if feature_table is not None:
                    ref_phones = feature_table.ipa_segs(reference_ipa)
                    hyp_phones = feature_table.ipa_segs(hypothesis_ipa)
                    phone_tokenization = "panphon_ipa_segs"
                else:
                    ref_phones = [
                        tokenizer.id_to_piece(token).replace("▁", "")
                        for token in reference
                        if tokenizer.id_to_piece(token) != "▁"
                    ]
                    hyp_phones = [
                        tokenizer.id_to_piece(token).replace("▁", "")
                        for token in hypothesis
                        if tokenizer.id_to_piece(token) != "▁"
                    ]
                    phone_tokenization = "sentencepiece_fallback"

                phone_detail = wer_details_for_batch(
                    ids=[str(cut.id)],
                    refs=[[str(phone) for phone in ref_phones]],
                    hyps=[[str(phone) for phone in hyp_phones]],
                )[0]
                metadata = supervision_metadata(cut)
                row = {
                    "cut_id": cut.id,
                    **metadata,
                    "reference": reference_ipa,
                    "hypothesis": hypothesis_ipa,
                    "reference_token_ids": reference,
                    "hypothesis_token_ids": hypothesis,
                    "target_mode": target_mode,
                    "ref_phones": ref_phones,
                    "hyp_phones": hyp_phones,
                    "phone_tokenization": phone_tokenization,
                    "substitutions": counts["S"],
                    "deletions": counts["D"],
                    "insertions": counts["I"],
                    "errors": errors,
                    "ref_tokens": len(reference),
                    "exact": errors == 0,
                    "phone_substitutions": phone_detail["substitutions"],
                    "phone_deletions": phone_detail["deletions"],
                    "phone_insertions": phone_detail["insertions"],
                    "phone_errors": phone_detail["num_edits"],
                    "phone_ref_tokens": phone_detail["num_ref_tokens"],
                    "per": phone_detail["WER"],
                    "phone_exact": phone_detail["num_edits"] == 0,
                }
                if args.save_diacritic_probabilities:
                    row["diacritic_probabilities"] = (
                        diacritic_probabilities[index]
                    )
                jsonl_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                per_example_jsonl_stream.write(
                    json.dumps(
                        {
                            key: row[key]
                            for key in (
                                "cut_id",
                                "recording_id",
                                "dataset",
                                "source_split",
                                "duration",
                                "language",
                                "speaker",
                                "reference",
                                "hypothesis",
                                "ref_phones",
                                "hyp_phones",
                                "phone_substitutions",
                                "phone_deletions",
                                "phone_insertions",
                                "phone_errors",
                                "phone_ref_tokens",
                                "per",
                                "phone_exact",
                            )
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                per_example_tsv_stream.write(
                    f"{cut.id}\t{metadata['dataset']}\t"
                    f"{metadata['source_split'] or ''}\t{cut.duration:.3f}\t"
                    f"{' '.join(ref_phones)}\t{' '.join(hyp_phones)}\t"
                    f"{phone_detail['substitutions']}\t"
                    f"{phone_detail['deletions']}\t"
                    f"{phone_detail['insertions']}\t"
                    f"{phone_detail['num_edits']}\t"
                    f"{phone_detail['WER']:.6f}\t"
                    f"{int(phone_detail['num_edits'] == 0)}\t"
                    f"{reference_ipa}\t{hypothesis_ipa}\n"
                )
                hyp_stream.write(f"{cut.id} {hypothesis_ipa}\n")
                ref_stream.write(f"{cut.id} {reference_ipa}\n")
                ref_hyp_stream.write(
                    f"{cut.id}\t{' '.join(ref_phones)}\t{' '.join(hyp_phones)}\n"
                )
                phone_rows.append(
                    {
                        "cut_id": cut.id,
                        "ref_phones": ref_phones,
                        "hyp_phones": hyp_phones,
                        "phone_tokenization": phone_tokenization,
                        "dataset": metadata["dataset"],
                        "source_split": metadata["source_split"],
                    }
                )

                totals["utterances"] += 1
                totals["ref_tokens"] += len(reference)
                totals["hyp_tokens"] += len(hypothesis)
                totals["substitutions"] += counts["S"]
                totals["deletions"] += counts["D"]
                totals["insertions"] += counts["I"]
                totals["exact_utterances"] += int(errors == 0)

                valid_tokens = best_tokens[index, : int(encoder_out_lens[index])]
                totals["blank_frames"] += int(
                    (valid_tokens == params.blank_id).sum().item()
                )
                totals["decoded_frames"] += int(encoder_out_lens[index])

                if feature_table is not None and panphon_distance is not None:
                    try:
                        ref_segments = feature_table.ipa_segs(reference_ipa)
                        if ref_segments:
                            totals["pfer_cost"] += float(
                                panphon_distance.feature_edit_distance(
                                    hypothesis_ipa, reference_ipa
                                )
                            )
                            totals["pfer_ref_segments"] += len(ref_segments)
                            totals["pfer_utterances"] += 1
                        else:
                            totals["pfer_skipped"] += 1
                    except Exception as exc:
                        totals["pfer_skipped"] += 1
                        if totals["pfer_skipped"] <= 3:
                            logging.warning("Skipping one PFER row: %s", exc)

            if batch_idx % 50 == 0:
                errors = (
                    totals["substitutions"]
                    + totals["deletions"]
                    + totals["insertions"]
                )
                logging.info(
                    "batch=%d cuts=%d running_SP_TER=%.2f%%",
                    batch_idx,
                    totals["utterances"],
                    100.0 * errors / max(totals["ref_tokens"], 1),
                )
            errors = (
                totals["substitutions"]
                + totals["deletions"]
                + totals["insertions"]
            )
            postfix = {
                "cuts": totals["utterances"],
                "SP-TER": f"{100.0 * errors / max(totals['ref_tokens'], 1):.2f}%",
            }
            if totals["pfer_ref_segments"]:
                postfix["PFER"] = (
                    f"{100.0 * totals['pfer_cost'] / totals['pfer_ref_segments']:.2f}%"
                )
            progress.set_postfix(postfix, refresh=batch_idx % 5 == 0)
        progress.close()

    token_errors = (
        totals["substitutions"] + totals["deletions"] + totals["insertions"]
    )
    per_score_summary = write_phone_scores(phone_rows, args.output_dir)
    by_dataset = {}
    for dataset in sorted({row["dataset"] for row in phone_rows}):
        dataset_rows = [row for row in phone_rows if row["dataset"] == dataset]
        dataset_output = args.output_dir / "by_dataset" / dataset
        dataset_summary = write_phone_scores(dataset_rows, dataset_output)
        shutil.copyfile(
            dataset_output / "per_mpd_eval_v4_style.txt",
            dataset_output / "per.txt",
        )
        by_dataset[dataset] = dataset_summary
    summary = {
        "checkpoint": str(args.checkpoint),
        "ctc_loss_type": getattr(params, "ctc_loss_type", "ctc"),
        "target_mode": target_mode,
        "target_vocab": str(target_vocab) if target_vocab else None,
        "diacritic_threshold": (
            args.diacritic_threshold
            if target_mode == "panphon_base_diacritic_multilabel"
            else None
        ),
        "decode_method": decode_method,
        "subphonetic_topology": getattr(params, "subphonetic_topology", None),
        "bpe_model": str(args.bpe_model),
        "shar_directories": len(shar_dirs),
        "complete_split": args.max_cuts == 0,
        **totals,
        "sentencepiece_token_errors": token_errors,
        "sentencepiece_token_error_rate": (
            100.0 * token_errors / max(totals["ref_tokens"], 1)
        ),
        "target_token_errors": token_errors,
        "target_token_error_rate": (
            100.0 * token_errors / max(totals["ref_tokens"], 1)
        ),
        "phone_error_rate": per_score_summary["per"],
        "mpd_eval_v4_style_per": per_score_summary["per"],
        "mpd_eval_v4_style_errors": per_score_summary["errors"],
        "mpd_eval_v4_style_reference_phones": (
            per_score_summary["reference_phones"]
        ),
        "mpd_eval_v4_style_insertions": per_score_summary["insertions"],
        "mpd_eval_v4_style_deletions": per_score_summary["deletions"],
        "mpd_eval_v4_style_substitutions": per_score_summary["substitutions"],
        "phone_tokenization": (
            phone_rows[0].get("phone_tokenization", "panphon_ipa_segs")
            if phone_rows
            else "panphon_ipa_segs"
        ),
        "sclite_command": per_score_summary["sclite_command"],
        "by_dataset": by_dataset,
        "exact_match_rate": (
            100.0 * totals["exact_utterances"] / max(totals["utterances"], 1)
        ),
        "blank_frame_rate": (
            100.0 * totals["blank_frames"] / max(totals["decoded_frames"], 1)
        ),
        "pfer": (
            100.0 * totals["pfer_cost"] / max(totals["pfer_ref_segments"], 1)
            if feature_table is not None
            else None
        ),
    }
    result_paths["summary"].write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    pfer_text = (
        f"%PFER {summary['pfer']:.2f} "
        f"[ {totals['pfer_cost']:.2f} / "
        f"{totals['pfer_ref_segments']} segments ]"
        if summary["pfer"] is not None
        else "%PFER unavailable"
    )
    result_paths["per_summary"].write_text(
        f"checkpoint {args.checkpoint.name} "
        f"%PER {per_score_summary['per']:.2f} "
        f"[ {per_score_summary['errors']} / "
        f"{per_score_summary['reference_phones']}, "
        f"{per_score_summary['insertions']} ins, "
        f"{per_score_summary['deletions']} del, "
        f"{per_score_summary['substitutions']} sub ] "
        f"{pfer_text} "
        f"exact {summary['exact_match_rate']:.2f}% "
        f"utterances {totals['utterances']}\n",
        encoding="utf-8",
    )
    shutil.copyfile(result_paths["mpd_report"], result_paths["per"])
    logging.info("Decode complete: %s", result_paths["per"])


if __name__ == "__main__":
    main()
