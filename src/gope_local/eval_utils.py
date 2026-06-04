from __future__ import annotations

import re
from collections import Counter


def parse_prediction(text: str, task_type: str) -> str:
    if task_type == "mcq":
        return parse_mcq_answer(text)
    return normalize_freeform_answer(parse_freeform_answer(text))


def parse_mcq_answer(text: str) -> str:
    final_match = re.search(
        r"final\s+answer\s*[:\-]?\s*(?:option\s*)?([ABCD])\b",
        text,
        flags=re.IGNORECASE,
    )
    if final_match:
        return final_match.group(1).upper()
    match = re.search(r"\b([ABCD])\b", text.strip(), flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    matches = re.findall(r"([ABCD])", text.strip(), flags=re.IGNORECASE)
    return matches[-1].upper() if matches else ""


def parse_freeform_answer(text: str) -> str:
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return boxed[-1]
    final = re.search(r"final\s+answer\s*[:\-]?\s*([^\n]+)", text, flags=re.IGNORECASE)
    if final:
        return final.group(1)
    hashes = re.findall(r"####\s*([^\n]+)", text)
    if hashes:
        return hashes[-1]
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if numbers:
        return numbers[-1]
    return text.strip().splitlines()[-1] if text.strip() else ""


def normalize_freeform_answer(answer: str) -> str:
    answer = answer.strip()
    answer = answer.replace(",", "")
    answer = re.sub(r"\s+", " ", answer)
    answer = answer.strip(" .")
    return answer.lower()


def is_correct(prediction: str, answer: str, task_type: str) -> bool:
    if task_type == "mcq":
        return prediction.upper() == str(answer).strip().upper()
    return normalize_freeform_answer(prediction) == normalize_freeform_answer(str(answer))


def majority_vote(predictions: list[str]) -> str:
    if not predictions:
        return ""
    return Counter(predictions).most_common(1)[0][0]


def summarize_rows(rows: list[dict]) -> dict:
    by_variant: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        by_variant.setdefault(row["variant"], {}).setdefault(row["id"], []).append(row)
    summary = {}
    for variant, by_item in by_variant.items():
        n_items = len(by_item)
        sample_correct = sum(int(row["correct"]) for item_rows in by_item.values() for row in item_rows)
        n_samples = sum(len(item_rows) for item_rows in by_item.values())
        acc1 = 0
        passk = 0
        majority = 0
        for item_rows in by_item.values():
            item_rows = sorted(item_rows, key=lambda row: int(row["sample_index"]))
            acc1 += int(item_rows[0]["correct"])
            passk += int(any(int(row["correct"]) for row in item_rows))
            voted = majority_vote([row["prediction"] for row in item_rows])
            majority += int(is_correct(voted, item_rows[0]["answer"], item_rows[0]["task_type"]))
        summary[variant] = {
            "n_items": n_items,
            "n_samples": n_samples,
            "sample_accuracy": sample_correct / max(1, n_samples),
            "acc_at_1": acc1 / max(1, n_items),
            "pass_at_k": passk / max(1, n_items),
            "majority_at_k": majority / max(1, n_items),
            "correct_samples": sample_correct,
            "k": max((len(item_rows) for item_rows in by_item.values()), default=0),
        }
    return summary
