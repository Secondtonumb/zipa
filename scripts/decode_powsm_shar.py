#!/usr/bin/env python3
"""Decode Lhotse SHAR cuts with POWSM or POWSM-CTC and score PER/PFER."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from lhotse import CutSet


ZIPA_ROOT = Path(__file__).resolve().parents[1]
CONTROL_TOKEN_RE = re.compile(r"<[^>]+>")


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", choices=("powsm", "powsm_ctc"), required=True)
    parser.add_argument("--shar-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lang-sym", default="<unk>")
    parser.add_argument("--max-cuts", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--score-python",
        type=Path,
        default=Path(
            "/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/bin/python"
        ),
    )
    return parser


def iter_cuts(shar_dirs: str):
    for item in shar_dirs.split(","):
        path = Path(item.strip())
        if not path.is_dir():
            raise FileNotFoundError(path)
        yield from CutSet.from_shar(in_dir=path)


def prepare_audio(cut, target_samples: int = 20 * 16000) -> tuple[np.ndarray, bool]:
    audio = cut.load_audio()
    if audio.ndim == 2:
        audio = audio.mean(axis=0)
    audio = np.asarray(audio, dtype=np.float32)
    if cut.sampling_rate != 16000:
        import scipy.signal

        divisor = math.gcd(int(cut.sampling_rate), 16000)
        audio = scipy.signal.resample_poly(
            audio, 16000 // divisor, int(cut.sampling_rate) // divisor
        ).astype(np.float32)
    truncated = audio.shape[0] > target_samples
    if truncated:
        audio = audio[:target_samples]
    elif audio.shape[0] < target_samples:
        audio = np.pad(audio, (0, target_samples - audio.shape[0]))
    return audio, truncated


def clean_prediction(raw: str | None) -> str:
    text = raw or ""
    if "<notimestamps>" in text:
        text = text.split("<notimestamps>", 1)[1]
    text = CONTROL_TOKEN_RE.sub("", text)
    return text.replace("/", "").replace(" ", "").strip()


def edit_details(reference: list[str], hypothesis: list[str]) -> dict[str, int]:
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    costs = [[0] * cols for _ in range(rows)]
    ops = [[None] * cols for _ in range(rows)]
    for i in range(1, rows):
        costs[i][0] = i
        ops[i][0] = "D"
    for j in range(1, cols):
        costs[0][j] = j
        ops[0][j] = "I"
    for i in range(1, rows):
        for j in range(1, cols):
            if reference[i - 1] == hypothesis[j - 1]:
                choices = ((costs[i - 1][j - 1], "E"),)
            else:
                choices = (
                    (costs[i - 1][j - 1] + 1, "S"),
                    (costs[i - 1][j] + 1, "D"),
                    (costs[i][j - 1] + 1, "I"),
                )
            costs[i][j], ops[i][j] = min(choices, key=lambda item: item[0])
    counts = {"S": 0, "D": 0, "I": 0}
    i, j = len(reference), len(hypothesis)
    while i or j:
        op = ops[i][j]
        if op in ("E", "S"):
            if op == "S":
                counts["S"] += 1
            i -= 1
            j -= 1
        elif op == "D":
            counts["D"] += 1
            i -= 1
        elif op == "I":
            counts["I"] += 1
            j -= 1
        else:
            raise RuntimeError((i, j, op))
    return counts


def load_model(model_name: str, device: str):
    model_tag = f"espnet/{model_name}"
    if model_name == "powsm":
        from espnet2.bin.s2t_inference import Speech2Text

        return Speech2Text.from_pretrained(
            model_tag,
            device=device,
            beam_size=1,
            penalty=0.0,
            maxlenratio=0.4,
            minlenratio=0.0,
            ctc_weight=0.3,
            lm_weight=0.0,
            task_sym="<pr>",
            lang_sym="<unk>",
        )
    from espnet2.bin.s2t_inference_ctc import Speech2TextGreedySearch

    return Speech2TextGreedySearch.from_pretrained(
        model_tag,
        device=device,
        use_flash_attn=False,
        task_sym="<pr>",
        lang_sym="<unk>",
    )


def decode_batch(model_name, model, audios, lang_sym, batch_size):
    if model_name == "powsm_ctc":
        # POWSM-CTC's official PR recipe conditions on <unk>, even when the
        # evaluation language is known.  Language-specific symbols make this
        # checkpoint emit almost entirely blanks for <pr>.
        return model.batch_decode(
            audios,
            batch_size=batch_size,
            text_prev=["<na>"] * len(audios),
            lang_sym=["<unk>"] * len(audios),
            task_sym=["<pr>"] * len(audios),
        )
    outputs = []
    for audio in audios:
        result = model(
            audio,
            text_prev="<na>",
            lang_sym=lang_sym,
            task_sym="<pr>",
        )
        outputs.append(result[0][0])
    return outputs


def main() -> None:
    args = get_parser().parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    result_files = [
        output_dir / name
        for name in (
            "hypotheses.jsonl",
            "per_example.jsonl",
            "per_example.tsv",
            "ref.txt",
            "hyp.txt",
            "summary.json",
            "per.txt",
            "decode.log",
        )
    ]
    existing = [path for path in result_files if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Results already exist in {output_dir}; pass --overwrite"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "decode.log", mode="w"),
        ],
    )
    logging.info(
        "model=%s shar=%s lang=%s max_cuts=%s",
        args.model,
        args.shar_dir,
        args.lang_sym,
        args.max_cuts,
    )

    import panphon
    import panphon.distance

    feature_table = panphon.FeatureTable()
    panphon_distance = panphon.distance.Distance()
    model = load_model(args.model, args.device)
    logging.info("Loaded espnet/%s", args.model)

    totals = {
        "utterances": 0,
        "reference_phones": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "pfer_cost": 0.0,
        "pfer_ref_segments": 0,
        "truncated_utterances": 0,
        "empty_hypotheses": 0,
    }
    jsonl_path = output_dir / "per_example.jsonl"
    hypothesis_jsonl_path = output_dir / "hypotheses.jsonl"
    tsv_path = output_dir / "per_example.tsv"

    with (
        jsonl_path.open("w", encoding="utf-8") as jsonl_stream,
        hypothesis_jsonl_path.open("w", encoding="utf-8") as hyp_jsonl_stream,
        tsv_path.open("w", encoding="utf-8") as tsv_stream,
        (output_dir / "ref.txt").open("w", encoding="utf-8") as ref_stream,
        (output_dir / "hyp.txt").open("w", encoding="utf-8") as hyp_stream,
    ):
        tsv_stream.write(
            "cut_id\tduration\tref_phones\thyp_phones\tS\tD\tI\terrors\tPER"
            "\treference\thypothesis\traw_prediction\ttruncated\n"
        )
        pending = []
        progress = tqdm(
            iter_cuts(args.shar_dir),
            desc=f"{args.model} decode",
            unit="cut",
            disable=args.no_progress,
            dynamic_ncols=True,
        )

        def flush_batch():
            if not pending:
                return
            cuts = [item[0] for item in pending]
            audios = [item[1] for item in pending]
            truncated_flags = [item[2] for item in pending]
            raw_predictions = decode_batch(
                args.model, model, audios, args.lang_sym, args.batch_size
            )
            if len(raw_predictions) != len(cuts):
                raise RuntimeError(
                    f"Decoder returned {len(raw_predictions)} rows for {len(cuts)} cuts"
                )
            for cut, raw_prediction, truncated in zip(
                cuts, raw_predictions, truncated_flags
            ):
                supervision = cut.supervisions[0] if cut.supervisions else None
                reference = (
                    str(supervision.text).replace(" ", "") if supervision else ""
                )
                hypothesis = clean_prediction(raw_prediction)
                ref_phones = feature_table.ipa_segs(reference)
                hyp_phones = feature_table.ipa_segs(hypothesis)
                details = edit_details(ref_phones, hyp_phones)
                errors = details["S"] + details["D"] + details["I"]
                per = 100.0 * errors / max(len(ref_phones), 1)
                row = {
                    "cut_id": cut.id,
                    "recording_id": cut.recording_id,
                    "duration": cut.duration,
                    "language": getattr(supervision, "language", None),
                    "lang_sym": args.lang_sym,
                    "model": f"espnet/{args.model}",
                    "reference": reference,
                    "hypothesis": hypothesis,
                    "raw_prediction": raw_prediction,
                    "ref_phones": ref_phones,
                    "hyp_phones": hyp_phones,
                    "substitutions": details["S"],
                    "deletions": details["D"],
                    "insertions": details["I"],
                    "phone_errors": errors,
                    "phone_ref_tokens": len(ref_phones),
                    "per": per,
                    "truncated_to_20s": truncated,
                }
                encoded = json.dumps(row, ensure_ascii=False) + "\n"
                jsonl_stream.write(encoded)
                hyp_jsonl_stream.write(encoded)
                tsv_stream.write(
                    f"{cut.id}\t{cut.duration:.3f}\t"
                    f"{' '.join(ref_phones)}\t{' '.join(hyp_phones)}\t"
                    f"{details['S']}\t{details['D']}\t{details['I']}\t"
                    f"{errors}\t{per:.6f}\t{reference}\t{hypothesis}\t"
                    f"{str(raw_prediction).replace(chr(9), ' ')}\t{int(truncated)}\n"
                )
                ref_stream.write(f"{cut.id} {reference}\n")
                hyp_stream.write(f"{cut.id} {hypothesis}\n")
                totals["utterances"] += 1
                totals["reference_phones"] += len(ref_phones)
                totals["substitutions"] += details["S"]
                totals["deletions"] += details["D"]
                totals["insertions"] += details["I"]
                totals["truncated_utterances"] += int(truncated)
                totals["empty_hypotheses"] += int(not hyp_phones)
                if ref_phones:
                    totals["pfer_cost"] += float(
                        panphon_distance.feature_edit_distance(
                            hypothesis, reference
                        )
                    )
                    totals["pfer_ref_segments"] += len(ref_phones)
            pending.clear()

        for cut in progress:
            if args.max_cuts > 0 and (
                totals["utterances"] + len(pending) >= args.max_cuts
            ):
                break
            audio, truncated = prepare_audio(cut)
            pending.append((cut, audio, truncated))
            target_batch = args.batch_size if args.model == "powsm_ctc" else 1
            if len(pending) >= target_batch:
                flush_batch()
                errors = (
                    totals["substitutions"]
                    + totals["deletions"]
                    + totals["insertions"]
                )
                progress.set_postfix(
                    PER=f"{100.0 * errors / max(totals['reference_phones'], 1):.2f}%",
                    refresh=totals["utterances"] % 50 == 0,
                )
        flush_batch()
        progress.close()

    if totals["utterances"] == 0:
        raise RuntimeError("No cuts were decoded")
    if totals["empty_hypotheses"] == totals["utterances"]:
        raise RuntimeError("Every decoded hypothesis was empty")

    score_env = dict(os.environ)
    score_env["LD_LIBRARY_PATH"] = (
        "/work/gm64/m64000/miniforge3/envs/sb_k2_cuda/lib:"
        + score_env.get("LD_LIBRARY_PATH", "")
    )
    subprocess.run(
        [
            str(args.score_python),
            str(ZIPA_ROOT / "scripts/score_phone_predictions.py"),
            "--predictions",
            str(jsonl_path),
            "--output-dir",
            str(output_dir),
            "--panphon-site-packages",
            str(ZIPA_ROOT / ".deps/panphon_site"),
        ],
        check=True,
        env=score_env,
    )
    per_summary = json.loads(
        (output_dir / "per_score_summary.json").read_text(encoding="utf-8")
    )
    errors = (
        totals["substitutions"] + totals["deletions"] + totals["insertions"]
    )
    summary = {
        "model": f"espnet/{args.model}",
        "lang_sym": args.lang_sym,
        "shar_dir": args.shar_dir,
        "complete_split": args.max_cuts == 0,
        **totals,
        "phone_errors": errors,
        "phone_error_rate": per_summary["per"],
        "mpd_eval_v4_style_per": per_summary["per"],
        "pfer": (
            100.0
            * totals["pfer_cost"]
            / max(totals["pfer_ref_segments"], 1)
        ),
        "official_input_policy": "16kHz, pad-or-truncate to 20 seconds",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "per_summary.txt").write_text(
        f"model espnet/{args.model} %PER {summary['phone_error_rate']:.2f} "
        f"[ {errors} / {totals['reference_phones']}, "
        f"{totals['insertions']} ins, {totals['deletions']} del, "
        f"{totals['substitutions']} sub ] "
        f"%PFER {summary['pfer']:.2f} "
        f"[ {totals['pfer_cost']:.2f} / "
        f"{totals['pfer_ref_segments']} segments ] "
        f"utterances {totals['utterances']} "
        f"truncated {totals['truncated_utterances']}\n",
        encoding="utf-8",
    )
    shutil.copyfile(output_dir / "per_mpd_eval_v4_style.txt", output_dir / "per.txt")
    logging.info("Decode complete: %s", output_dir / "summary.json")


if __name__ == "__main__":
    main()
