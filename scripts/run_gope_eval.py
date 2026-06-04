#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "artifacts" / "hf_cache"
os.environ.setdefault("HF_HOME", str(CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(CACHE_DIR))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if "--allow-downloads" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from gope_local.et_predictor import FEATURE_NAMES, HeuristicETPredictor, SkboyETPredictor, top_feature_words
from gope_local.eval_utils import is_correct, parse_prediction, summarize_rows
from gope_local.prompts import build_prompt

PREDICTION_FIELDS = [
    "id",
    "variant",
    "sample_index",
    "task_type",
    "answer",
    "prediction",
    "correct",
    "raw_output",
    "gaze_feature",
    "top_gaze_words",
    "top_gaze_values",
    "prompt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GoPE-local inference screening.")
    parser.add_argument("--task-file", type=Path, default=PROJECT_ROOT / "data" / "eval.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "eval")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "lope_prefix", "gope_local", "random_local"],
    )
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--generation-batch-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--prompt-style", choices=["direct", "reasoned"], default="reasoned")
    parser.add_argument("--gaze-feature", choices=FEATURE_NAMES, default="TRT")
    parser.add_argument("--top-k-gaze", type=int, default=5)
    parser.add_argument("--local-lorem-words", type=int, default=6)
    parser.add_argument("--prefix-lorem-min-words", type=int, default=100)
    parser.add_argument("--prefix-lorem-max-words", type=int, default=300)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--mock-gaze", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    local_files_only = not args.allow_downloads
    device = resolve_device(args.device)
    args.resolved_device = str(device)
    write_run_config(args.output_dir, args)
    tasks = load_jsonl(args.task_file)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    gaze_predictor = HeuristicETPredictor() if args.mock_gaze else SkboyETPredictor(local_files_only=local_files_only)
    tokenizer, model, is_encoder_decoder = load_lm(args.model_name, local_files_only=local_files_only, device=device)

    rows = []
    pending_jobs = []
    predictions_path = args.output_dir / "predictions.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        handle.flush()
        for item_index, item in enumerate(tasks):
            item.setdefault("task_type", "mcq" if item.get("choices") else "freeform")
            gaze_rows = gaze_predictor.predict_words(item["question"])
            top_gaze_rows = top_feature_words(gaze_rows, feature_name=args.gaze_feature, top_k=args.top_k_gaze)
            for variant in args.variants:
                prompt = build_prompt(
                    item=item,
                    variant=variant,
                    top_gaze_rows=top_gaze_rows,
                    feature_name=args.gaze_feature,
                    seed=args.seed + item_index * 101 + stable_variant_offset(variant),
                    prompt_style=args.prompt_style,
                    local_lorem_words=args.local_lorem_words,
                    prefix_lorem_min_words=args.prefix_lorem_min_words,
                    prefix_lorem_max_words=args.prefix_lorem_max_words,
                )
                for sample_index in range(args.num_samples):
                    sample_seed = args.seed + item_index * 1009 + sample_index * 9176 + stable_variant_offset(variant)
                    pending_jobs.append(
                        {
                            "id": item["id"],
                            "variant": variant,
                            "sample_index": sample_index,
                            "task_type": item["task_type"],
                            "answer": str(item["answer"]),
                            "gaze_feature": args.gaze_feature,
                            "top_gaze_words": " | ".join(row.word for row in top_gaze_rows),
                            "top_gaze_values": " | ".join(
                                f"{row.features.get(args.gaze_feature, float('nan')):.3f}" for row in top_gaze_rows
                            ),
                            "prompt": prompt,
                            "seed": sample_seed,
                        }
                    )
                    if len(pending_jobs) >= args.generation_batch_size:
                        flush_generation_batch(
                            pending_jobs=pending_jobs,
                            rows=rows,
                            writer=writer,
                            handle=handle,
                            tokenizer=tokenizer,
                            model=model,
                            is_encoder_decoder=is_encoder_decoder,
                            max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            device=device,
                        )

        flush_generation_batch(
            pending_jobs=pending_jobs,
            rows=rows,
            writer=writer,
            handle=handle,
            tokenizer=tokenizer,
            model=model,
            is_encoder_decoder=is_encoder_decoder,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
        )

    write_outputs(args.output_dir, rows)
    print(json.dumps(summarize_rows(rows), indent=2))


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    if device_arg == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but torch.backends.mps.is_available() is false.")
    return torch.device(device_arg)


def load_lm(model_name: str, local_files_only: bool, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
    model_kwargs = {"local_files_only": local_files_only, "use_safetensors": True}
    if device.type == "cuda":
        model_kwargs["torch_dtype"] = torch.bfloat16
    if getattr(config, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **model_kwargs)
        is_encoder_decoder = True
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        is_encoder_decoder = False
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not is_encoder_decoder:
        tokenizer.padding_side = "left"
    model.to(device)
    model.eval()
    return tokenizer, model, is_encoder_decoder


def generate_text_batch(
    prompts: list[str],
    tokenizer,
    model,
    is_encoder_decoder: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    device: torch.device,
) -> list[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    do_sample = temperature > 0.0
    if do_sample:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
    kwargs = {
        **inputs,
        "do_sample": do_sample,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    with torch.inference_mode():
        output_ids = model.generate(**kwargs)
    if is_encoder_decoder:
        return tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    input_width = inputs["input_ids"].shape[1]
    return [
        tokenizer.decode(output_ids[index, input_width:], skip_special_tokens=True).strip()
        for index in range(output_ids.shape[0])
    ]


def flush_generation_batch(
    pending_jobs: list[dict],
    rows: list[dict],
    writer: csv.DictWriter,
    handle,
    tokenizer,
    model,
    is_encoder_decoder: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
) -> None:
    if not pending_jobs:
        return
    batch_jobs = pending_jobs[:]
    pending_jobs.clear()
    raw_outputs = generate_text_batch(
        prompts=[job["prompt"] for job in batch_jobs],
        tokenizer=tokenizer,
        model=model,
        is_encoder_decoder=is_encoder_decoder,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=int(batch_jobs[0]["seed"]),
        device=device,
    )
    for job, raw_output in zip(batch_jobs, raw_outputs, strict=True):
        prediction = parse_prediction(raw_output, job["task_type"])
        row = {
            key: job[key]
            for key in [
                "id",
                "variant",
                "sample_index",
                "task_type",
                "answer",
                "gaze_feature",
                "top_gaze_words",
                "top_gaze_values",
                "prompt",
            ]
        }
        row["prediction"] = prediction
        row["correct"] = int(is_correct(prediction, job["answer"], job["task_type"]))
        row["raw_output"] = raw_output
        row = {field: row[field] for field in PREDICTION_FIELDS}
        rows.append(row)
        writer.writerow(row)
    handle.flush()


def stable_variant_offset(variant: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(variant))


def write_outputs(output_dir: Path, rows: list[dict]) -> None:
    summary = summarize_rows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def write_run_config(output_dir: Path, args: argparse.Namespace) -> None:
    config = vars(args).copy()
    for key in ["task_file", "output_dir"]:
        config[key] = str(config[key])
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
