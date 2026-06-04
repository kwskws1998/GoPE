#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "skboy/et_prediction_2",
    "roberta-base",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download GoPE-local model dependencies into a local HF cache.")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "hf_cache")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(args.cache_dir))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(args.cache_dir))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(args.cache_dir))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        print(f"Downloading {model_id} -> {args.cache_dir}", flush=True)
        snapshot_download(model_id, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
