#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m pip install -r requirements.txt

python scripts/download_models.py \
  --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct skboy/et_prediction_2 roberta-base

python scripts/prepare_data.py \
  --dataset gsm8k \
  --output-path data/gsm8k_test_200.jsonl \
  --limit 200

python scripts/run_gope_eval.py \
  --task-file data/gsm8k_test_200.jsonl \
  --output-dir artifacts/qwen15b_gsm8k_gope_local_n8 \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --variants baseline lope_prefix gope_local random_local \
  --num-samples 8 \
  --temperature 0.6 \
  --top-p 0.95 \
  --max-new-tokens 256 \
  --prompt-style reasoned \
  --gaze-feature TRT \
  --top-k-gaze 5 \
  --local-lorem-words 6 \
  --device cuda

python scripts/run_gope_eval.py \
  --task-file data/gsm8k_test_200.jsonl \
  --output-dir artifacts/qwen3b_gsm8k_gope_local_n8 \
  --model-name Qwen/Qwen2.5-3B-Instruct \
  --variants baseline lope_prefix gope_local random_local \
  --num-samples 8 \
  --temperature 0.6 \
  --top-p 0.95 \
  --max-new-tokens 256 \
  --prompt-style reasoned \
  --gaze-feature TRT \
  --top-k-gaze 5 \
  --local-lorem-words 6 \
  --device cuda
