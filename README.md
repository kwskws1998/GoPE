# GoPE Local Experiments

Inference-only screening for **Gaze-Localized Prompt Perturbation**.

The core comparison is:

- `baseline`: original prompt.
- `lope_prefix`: LoPE-style global Lorem prefix.
- `gope_local`: insert a short Lorem perturbation near high predicted gaze tokens.
- `random_local`: insert the same local perturbation near random question tokens.
- `gope_compact`: compact high-gaze token list, kept as a secondary comparison.

## Setup

```bash
cd /workspace/gope_local_experiments
python -m pip install -r requirements.txt
```

## Download Models

For Qwen 0.5B, 1.5B, 3B plus the ET predictor:

```bash
python scripts/download_models.py
```

To download only one Qwen model:

```bash
python scripts/download_models.py \
  --models Qwen/Qwen2.5-1.5B-Instruct skboy/et_prediction_2 FacebookAI/roberta-base
```

## Prepare Data

Toy MCQ:

```bash
python scripts/prepare_data.py \
  --dataset toy \
  --output-path data/toy.jsonl
```

GSM8K subset:

```bash
python scripts/prepare_data.py \
  --dataset gsm8k \
  --output-path data/gsm8k_test_200.jsonl \
  --limit 200
```

MATH-500 subset:

```bash
python scripts/prepare_data.py \
  --dataset math500 \
  --output-path data/math500_test_200.jsonl \
  --limit 200
```

## Run Evaluation

Recommended first GPU screen on RTX 3090 24GB:

```bash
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
```

Qwen 3B on RTX 3090 24GB should also be fine for inference with sequential sampling:

```bash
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
```

## Metrics

The runner writes:

- `predictions.csv`
- `summary.json`
- `run_config.json`

Summary metrics:

- `sample_accuracy`
- `acc_at_1`
- `pass_at_k`
- `majority_at_k`

The key paper-shaped ablation is `gope_local` vs `random_local`. If `gope_local` beats `random_local`, the gaze-localization itself matters.
