#!/usr/bin/env python3
"""Visualize ZIPA-OTTC frame posteriors and its ordered transport alignment."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ZIPA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ZIPA_ROOT / "icefall"))
sys.path.insert(0, str(ZIPA_ROOT / "zipformer_crctc"))
sys.path.insert(0, str(ZIPA_ROOT / "scripts"))

import sentencepiece as spm  # noqa: E402

from asr_datamodule import MultilingualAsrDataModule  # noqa: E402
from decode_ipapack_shar_checkpoint import load_model  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--shar-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bpe-model",
        type=Path,
        default=ZIPA_ROOT / "ipa_simplified/unigram_127.model",
    )
    parser.add_argument(
        "--cut-id",
        default="",
        help="Exact cut ID. If empty, choose a short non-empty example.",
    )
    parser.add_argument(
        "--max-example-duration",
        type=float,
        default=6.0,
        help="Upper duration used by automatic example selection.",
    )
    parser.add_argument("--max-duration", type=int, default=180)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument(
        "--top-k",
        type=int,
        default=12,
        help="Add this many globally strongest phones to the posterior heatmap.",
    )
    return parser


def piece_label(sp: spm.SentencePieceProcessor, token_id: int) -> str:
    piece = sp.id_to_piece(int(token_id))
    return {"▁": "SPACE", "<blk>": "BLANK"}.get(piece, piece)


def ordered_transport_plan(frame_weights: np.ndarray, target_size: int) -> np.ndarray:
    """Return the exact monotone 1-D coupling used by the bucketized OTTC loss."""
    if target_size <= 0:
        raise ValueError("The reference contains no target tokens.")
    a = np.asarray(frame_weights, dtype=np.float64)
    a = np.maximum(a, 0.0)
    a /= max(float(a.sum()), np.finfo(np.float64).tiny)
    b = np.full(target_size, 1.0 / target_size, dtype=np.float64)
    a_hi = np.cumsum(a)
    a_lo = np.concatenate(([0.0], a_hi[:-1]))
    b_hi = np.cumsum(b)
    b_lo = np.concatenate(([0.0], b_hi[:-1]))
    return np.maximum(
        0.0,
        np.minimum(a_hi[:, None], b_hi[None, :])
        - np.maximum(a_lo[:, None], b_lo[None, :]),
    )


def run_segments(ids: np.ndarray, blank_id: int) -> list[tuple[int, int, int]]:
    segments: list[tuple[int, int, int]] = []
    start = 0
    for end in range(1, len(ids) + 1):
        if end == len(ids) or ids[end] != ids[start]:
            token = int(ids[start])
            if token != blank_id:
                segments.append((start, end, token))
            start = end
    return segments


def select_example(dataloader, cut_id: str, max_duration: float):
    fallback = None
    for batch in dataloader:
        cuts = batch["supervisions"]["cut"]
        texts = batch["supervisions"]["text"]
        frames = batch["supervisions"]["num_frames"]
        for index, cut in enumerate(cuts):
            if fallback is None and cut.duration <= max_duration and texts[index].strip():
                fallback = (batch, index)
            if cut_id and cut.id == cut_id:
                return batch, index
        if not cut_id and fallback is not None:
            return fallback
    if cut_id:
        raise KeyError(f"Cut ID not found in SHAR data: {cut_id}")
    if fallback is None:
        raise RuntimeError("No suitable non-empty example was found.")
    return fallback


def plot_result(
    features: np.ndarray,
    posterior: np.ndarray,
    frame_weights: np.ndarray,
    transport: np.ndarray,
    reference_ids: list[int],
    sp: spm.SentencePieceProcessor,
    duration: float,
    cut_id: str,
    top_k: int,
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame_count, vocab_size = posterior.shape
    time_edges = np.linspace(0.0, duration, frame_count + 1)
    feature_edges = np.linspace(0.0, duration, features.shape[0] + 1)

    reference_unique = list(dict.fromkeys(reference_ids))
    mean_posterior = posterior.mean(axis=0)
    strongest = np.argsort(mean_posterior)[::-1].tolist()
    display_ids = [0] + reference_unique
    for token_id in strongest:
        if token_id not in display_ids and token_id > 2:
            display_ids.append(int(token_id))
        if len(display_ids) >= len(reference_unique) + top_k + 1:
            break
    display_ids = display_ids[: min(len(display_ids), 30)]

    prediction = posterior.argmax(axis=-1)
    segments = run_segments(prediction, blank_id=0)
    target_labels = [
        f"{index + 1}:{piece_label(sp, token_id)}"
        for index, token_id in enumerate(reference_ids)
    ]

    fig = plt.figure(figsize=(17, 12), constrained_layout=True)
    grid = fig.add_gridspec(5, 1, height_ratios=[2.2, 3.0, 1.0, 3.0, 1.35])
    ax_feat = fig.add_subplot(grid[0])
    ax_post = fig.add_subplot(grid[1], sharex=ax_feat)
    ax_alpha = fig.add_subplot(grid[2], sharex=ax_feat)
    ax_ot = fig.add_subplot(grid[3], sharex=ax_feat)
    ax_lane = fig.add_subplot(grid[4], sharex=ax_feat)

    ax_feat.imshow(
        features.T,
        origin="lower",
        aspect="auto",
        extent=[0.0, duration, 0, features.shape[1]],
        cmap="magma",
    )
    ax_feat.set_ylabel("Mel bin")
    ax_feat.set_title(f"ZIPA OTTC posterior visualization — {cut_id}")

    heatmap = posterior[:, display_ids].T
    image = ax_post.pcolormesh(
        time_edges,
        np.arange(len(display_ids) + 1),
        heatmap,
        shading="flat",
        cmap="viridis",
        vmin=0.0,
        vmax=max(0.15, float(np.percentile(heatmap, 99.5))),
    )
    ax_post.set_yticks(np.arange(len(display_ids)) + 0.5)
    ax_post.set_yticklabels([piece_label(sp, item) for item in display_ids])
    ax_post.set_ylabel("Phone token")
    ax_post.set_title("Frame-level phone posterior  p(phone | frame)")
    fig.colorbar(image, ax=ax_post, pad=0.01, label="Posterior probability")

    density = frame_weights * frame_count
    ax_alpha.plot(time_edges[:-1], density, color="#0284c7", linewidth=1.8)
    ax_alpha.axhline(1.0, color="#64748b", linestyle="--", linewidth=1.0)
    ax_alpha.fill_between(time_edges[:-1], density, alpha=0.18, color="#38bdf8")
    ax_alpha.set_ylabel("α / uniform")
    ax_alpha.set_title("Learned OTTC frame mass α (dashed line = uniform)")
    ax_alpha.set_ylim(bottom=0.0)

    target_normalized = transport / np.maximum(
        transport.sum(axis=0, keepdims=True), np.finfo(np.float64).tiny
    )
    ot_image = ax_ot.pcolormesh(
        time_edges,
        np.arange(len(reference_ids) + 1),
        target_normalized.T,
        shading="flat",
        cmap="Blues",
        vmin=0.0,
        vmax=max(0.05, float(np.percentile(target_normalized, 99.5))),
    )
    ax_ot.set_yticks(np.arange(len(reference_ids)) + 0.5)
    ax_ot.set_yticklabels(target_labels, fontsize=8)
    ax_ot.invert_yaxis()
    ax_ot.set_ylabel("Reference position")
    ax_ot.set_title("Ordered OT transport plan  γ(frame, reference position)")
    fig.colorbar(ot_image, ax=ax_ot, pad=0.01, label="Mass normalized per target")

    ax_lane.set_ylim(0.0, 1.0)
    ax_lane.set_yticks([0.27, 0.73])
    ax_lane.set_yticklabels(["OT reference", "posterior argmax"])
    ax_lane.grid(axis="x", alpha=0.25)
    colors = plt.get_cmap("tab20")

    for target_index, token_id in enumerate(reference_ids):
        mass = transport[:, target_index]
        active = np.flatnonzero(mass > 1e-10)
        if not active.size:
            continue
        start = time_edges[active[0]]
        end = time_edges[active[-1] + 1]
        ax_lane.plot(
            [start, end],
            [0.27, 0.27],
            color=colors(target_index % 20),
            linewidth=14,
            solid_capstyle="butt",
        )
        ax_lane.text(
            (start + end) / 2,
            0.27,
            piece_label(sp, token_id),
            ha="center",
            va="center",
            fontsize=9,
            color="black",
        )

    for index, (start_frame, end_frame, token_id) in enumerate(segments):
        start, end = time_edges[start_frame], time_edges[end_frame]
        ax_lane.plot(
            [start, end],
            [0.73, 0.73],
            color="#38bdf8",
            linewidth=14,
            solid_capstyle="butt",
        )
        if end - start >= max(0.05, duration / 120):
            ax_lane.text(
                (start + end) / 2,
                0.73,
                piece_label(sp, token_id),
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    ax_lane.set_xlim(0.0, duration)
    ax_lane.set_xlabel("Time (s)")
    ax_lane.set_title("Reference-conditioned OT alignment vs posterior best path")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    args = get_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    data_args = SimpleNamespace(
        max_shards=0,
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
    cuts = data_module.cuts_from_shar_dirs(str(args.shar_dir.resolve()), shuffle=False)
    dataloader = data_module.valid_dataloaders(cuts)
    batch, index = select_example(
        dataloader, args.cut_id, args.max_example_duration
    )

    model, params = load_model(args.checkpoint.resolve(), device)
    if getattr(params, "ctc_loss_type", "") not in ("ottc", "crottc"):
        raise ValueError(
            f"Checkpoint is not OTTC/CROTTC: ctc_loss_type={params.ctc_loss_type}"
        )
    if not hasattr(model, "ctc_weight_output"):
        raise AttributeError("Checkpoint model does not contain ctc_weight_output.")

    features = batch["inputs"][index : index + 1].to(device)
    feature_len = batch["supervisions"]["num_frames"][index : index + 1].to(device)
    valid_input_frames = int(feature_len.item())
    autocast_enabled = args.use_bf16 and device.type == "cuda"
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=autocast_enabled,
    ):
        encoder_out, encoder_lens = model.forward_encoder(features, feature_len)
        valid_frames = int(encoder_lens[0].item())
        encoder_out = encoder_out[:, :valid_frames]
        logits = model.ctc_output[:2](encoder_out)
        posterior = torch.softmax(logits.float(), dim=-1)[0]
        alpha = torch.softmax(
            model.ctc_weight_output(encoder_out).float().squeeze(-1), dim=1
        )[0]

    sentencepiece = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    reference_text = batch["supervisions"]["text"][index]
    reference_ids = sentencepiece.encode(reference_text, out_type=int)
    cut = batch["supervisions"]["cut"][index]
    transport = ordered_transport_plan(alpha.cpu().numpy(), len(reference_ids))

    figure_path = args.output_dir / f"{cut.id}.ottc_posterior.png"
    npz_path = args.output_dir / f"{cut.id}.ottc_posterior.npz"
    json_path = args.output_dir / f"{cut.id}.ottc_posterior.json"
    posterior_np = posterior.cpu().numpy()
    alpha_np = alpha.cpu().numpy()
    features_np = features[0, :valid_input_frames].float().cpu().numpy()
    plot_result(
        features=features_np,
        posterior=posterior_np,
        frame_weights=alpha_np,
        transport=transport,
        reference_ids=reference_ids,
        sp=sentencepiece,
        duration=float(cut.duration),
        cut_id=cut.id,
        top_k=args.top_k,
        output=figure_path,
    )
    np.savez_compressed(
        npz_path,
        posterior=posterior_np,
        frame_weights=alpha_np,
        transport=transport,
        reference_ids=np.asarray(reference_ids, dtype=np.int64),
        features=features_np,
    )
    metadata = {
        "cut_id": cut.id,
        "duration_s": float(cut.duration),
        "checkpoint": str(args.checkpoint.resolve()),
        "ctc_loss_type": str(params.ctc_loss_type),
        "reference_text": reference_text,
        "reference_ids": reference_ids,
        "reference_pieces": [piece_label(sentencepiece, item) for item in reference_ids],
        "posterior_shape": list(posterior_np.shape),
        "transport_shape": list(transport.shape),
        "figure": str(figure_path.resolve()),
        "arrays": str(npz_path.resolve()),
    }
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logging.info("Wrote figure: %s", figure_path)
    logging.info("Wrote arrays: %s", npz_path)
    logging.info("Wrote metadata: %s", json_path)


if __name__ == "__main__":
    main()
