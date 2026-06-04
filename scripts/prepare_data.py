#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_TOY = PROJECT_ROOT.parent / "gaze_prompt_lope" / "data" / "smoke_negation_qa.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare JSONL tasks for GoPE-local inference screening.")
    parser.add_argument("--dataset", choices=["toy", "gsm8k", "math500"], default="toy")
    parser.add_argument("--output-path", type=Path, default=PROJECT_ROOT / "data" / "eval.jsonl")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.dataset == "toy":
        shutil.copyfile(SOURCE_TOY, args.output_path)
        print(json.dumps({"dataset": "toy", "output_path": str(args.output_path)}, indent=2))
        return
    if args.dataset == "gsm8k":
        rows = build_gsm8k(args.split, args.limit)
    else:
        rows = build_math500(args.split, args.limit)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"dataset": args.dataset, "n_rows": len(rows), "output_path": str(args.output_path)}, indent=2))


def build_gsm8k(split: str, limit: int) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split=split)
    rows = []
    for idx, item in enumerate(ds):
        answer = extract_gsm8k_answer(item["answer"])
        rows.append(
            {
                "id": f"gsm8k_{idx:05d}",
                "task_type": "freeform",
                "question": item["question"],
                "answer": answer,
            }
        )
        if 0 < limit <= len(rows):
            break
    return rows


def build_math500(split: str, limit: int) -> list[dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split=split)
    rows = []
    for idx, item in enumerate(ds):
        answer = item.get("answer") or item.get("solution") or ""
        rows.append(
            {
                "id": f"math500_{idx:05d}",
                "task_type": "freeform",
                "question": item["problem"],
                "answer": answer,
            }
        )
        if 0 < limit <= len(rows):
            break
    return rows


def extract_gsm8k_answer(answer: str) -> str:
    match = re.search(r"####\s*([^\n]+)", answer)
    return match.group(1).strip() if match else answer.strip().splitlines()[-1]


if __name__ == "__main__":
    main()
