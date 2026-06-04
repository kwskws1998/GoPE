from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from huggingface_hub import hf_hub_download


SKBOY_REPO_ID = "skboy/et_prediction_2"
SKBOY_WEIGHTS = "et_predictor2_seed123.safetensors"
FEATURE_NAMES = ["nFix", "FFD", "GPT", "TRT", "fixProp"]

CONTENT_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "has",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "which",
    "who",
}


@dataclass(frozen=True)
class GazeWord:
    word: str
    aggregate_score: float
    features: dict[str, float]


class SkboyETPredictor:
    def __init__(
        self,
        repo_id: str = SKBOY_REPO_ID,
        weights_filename: str = SKBOY_WEIGHTS,
        local_files_only: bool = False,
    ) -> None:
        model_py = hf_hub_download(repo_id=repo_id, filename="model.py", local_files_only=local_files_only)
        weights = hf_hub_download(repo_id=repo_id, filename=weights_filename, local_files_only=local_files_only)
        module = _load_module(Path(model_py))
        self.predictor = module.FixationsPredictor2(weights)

    def predict_words(self, text: str) -> list[GazeWord]:
        features, words = self.predictor.predict_raw_text(text)
        features = np.asarray(features, dtype=np.float32)
        scores = _rank_average_score(features)
        rows: list[GazeWord] = []
        for word, score, feat in zip(words, scores, features):
            rows.append(
                GazeWord(
                    word=word,
                    aggregate_score=float(score),
                    features={name: float(value) for name, value in zip(FEATURE_NAMES, feat)},
                )
            )
        return rows


class HeuristicETPredictor:
    def predict_words(self, text: str) -> list[GazeWord]:
        rows = []
        for word in text.strip().split():
            cleaned = normalize_word(word).lower()
            trap = cleaned in {
                "not",
                "except",
                "unless",
                "only",
                "after",
                "before",
                "older",
                "younger",
                "cannot",
                "excluded",
            }
            score = len(cleaned) / 12.0 + (0.75 if trap else 0.0)
            rows.append(
                GazeWord(
                    word=word,
                    aggregate_score=float(score),
                    features={
                        "nFix": float(1.0 + score),
                        "FFD": float(score),
                        "GPT": float(score),
                        "TRT": float(score),
                        "fixProp": float(min(1.0, score)),
                    },
                )
            )
        return rows


def top_feature_words(rows: Iterable[GazeWord], feature_name: str, top_k: int) -> list[GazeWord]:
    if feature_name not in FEATURE_NAMES:
        raise ValueError(f"Unknown ET feature: {feature_name}. Expected one of {FEATURE_NAMES}.")
    candidates = []
    seen = set()
    for row in rows:
        norm = normalize_word(row.word).lower()
        if not norm or norm in CONTENT_STOPWORDS or norm in seen:
            continue
        if not re.search(r"[A-Za-z0-9]", norm):
            continue
        seen.add(norm)
        candidates.append(row)
    candidates.sort(key=lambda row: row.features.get(feature_name, float("-inf")), reverse=True)
    return candidates[:top_k]


def normalize_word(word: str) -> str:
    return re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", word)


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location("skboy_et_model", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rank_average_score(features: np.ndarray) -> np.ndarray:
    if features.size == 0:
        return np.array([], dtype=np.float32)
    columns = []
    for idx in range(features.shape[1]):
        values = features[:, idx]
        if np.allclose(values, values[0]):
            columns.append(np.zeros_like(values, dtype=np.float32))
            continue
        ranks = np.argsort(np.argsort(values)).astype(np.float32)
        columns.append(ranks / max(1.0, float(len(values) - 1)))
    return np.nan_to_num(np.stack(columns, axis=1).mean(axis=1), nan=0.0, posinf=1.0, neginf=0.0)
