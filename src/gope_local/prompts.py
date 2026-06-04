from __future__ import annotations

import random
from collections.abc import Sequence

from .et_predictor import GazeWord, normalize_word


LOREM_WORDS = [
    "lorem",
    "ipsum",
    "dolor",
    "sit",
    "amet",
    "consectetur",
    "adipiscing",
    "elit",
    "sed",
    "do",
    "eiusmod",
    "tempor",
    "incididunt",
    "ut",
    "labore",
    "et",
    "dolore",
    "magna",
    "aliqua",
]


def build_prompt(
    item: dict,
    variant: str,
    top_gaze_rows: Sequence[GazeWord],
    feature_name: str,
    seed: int,
    prompt_style: str,
    local_lorem_words: int,
    prefix_lorem_min_words: int,
    prefix_lorem_max_words: int,
) -> str:
    question = item["question"]
    if variant == "baseline":
        return build_task_prompt(item, question=question, prompt_style=prompt_style)
    if variant == "lope_prefix":
        prefix = make_lorem_prefix(
            seed=seed,
            min_words=prefix_lorem_min_words,
            max_words=prefix_lorem_max_words,
            prompt_style=prompt_style,
        )
        return f"{prefix}\n\n{build_task_prompt(item, question=question, prompt_style=prompt_style)}"
    if variant == "gope_local":
        perturbed = insert_local_lorem(
            question=question,
            target_words=[row.word for row in top_gaze_rows],
            seed=seed,
            n_words=local_lorem_words,
        )
        return build_task_prompt(item, question=perturbed, prompt_style=prompt_style)
    if variant == "random_local":
        perturbed = insert_local_lorem(
            question=question,
            target_words=random_content_words(question, seed=seed, k=max(1, len(top_gaze_rows))),
            seed=seed,
            n_words=local_lorem_words,
        )
        return build_task_prompt(item, question=perturbed, prompt_style=prompt_style)
    if variant == "gope_compact":
        block = make_compact_gaze_block(top_gaze_rows, feature_name=feature_name)
        return f"{block}\n\n{build_task_prompt(item, question=question, prompt_style=prompt_style)}"
    raise ValueError(f"Unknown variant: {variant}")


def build_task_prompt(item: dict, question: str, prompt_style: str) -> str:
    if "choices" in item and item["choices"]:
        choice_lines = "\n".join(f"{key}. {value}" for key, value in item["choices"].items())
        if prompt_style == "reasoned":
            return (
                "Answer the multiple-choice question. Give a brief reason, then end with 'Final Answer: <option letter>'.\n\n"
                f"Question: {question}\n\n"
                f"Choices:\n{choice_lines}\n\n"
                "Reasoning:"
            )
        return (
            "Answer the multiple-choice question. Return only the option letter.\n\n"
            f"Question: {question}\n\n"
            f"Choices:\n{choice_lines}\n\n"
            "Answer:"
        )
    if prompt_style == "reasoned":
        return (
            "Solve the problem. Give a brief reason, then end with 'Final Answer: <answer>'.\n\n"
            f"Problem: {question}\n\n"
            "Reasoning:"
        )
    return f"Solve the problem. Return only the final answer.\n\nProblem: {question}\n\nAnswer:"


def make_lorem_prefix(seed: int, min_words: int, max_words: int, prompt_style: str) -> str:
    rng = random.Random(seed)
    n_words = rng.randint(min_words, max_words)
    words = [rng.choice(LOREM_WORDS) for _ in range(n_words)]
    boundary = (
        "Please reason step by step, and end with 'Final Answer: <answer>'."
        if prompt_style == "reasoned"
        else "Please reason step by step, and return only the final answer."
    )
    return " ".join(words) + f"\n{boundary}"


def insert_local_lorem(question: str, target_words: Sequence[str], seed: int, n_words: int) -> str:
    target_norms = {normalize_word(word).lower() for word in target_words}
    target_norms.discard("")
    if not target_norms:
        return question
    rng = random.Random(seed)
    output = []
    inserted = False
    for word in question.split():
        output.append(word)
        if not inserted and normalize_word(word).lower() in target_norms:
            perturb = " ".join(rng.choice(LOREM_WORDS) for _ in range(n_words))
            output.append(f"[{perturb}]")
            inserted = True
    return " ".join(output)


def random_content_words(question: str, seed: int, k: int) -> list[str]:
    words = [word for word in question.split() if normalize_word(word)]
    rng = random.Random(seed)
    if len(words) <= k:
        return words
    return rng.sample(words, k=k)


def make_compact_gaze_block(rows: Sequence[GazeWord], feature_name: str) -> str:
    tokens = ", ".join(f'"{escape_token(row.word)}"' for row in rows) if rows else "none"
    return (
        "<gaze>\n"
        f"Feature: {feature_name}.\n"
        f"High predicted {feature_name} question tokens: {tokens}\n"
        "</gaze>"
    )


def escape_token(token: str) -> str:
    return token.replace("\\", "\\\\").replace('"', '\\"')
