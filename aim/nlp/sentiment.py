"""FinBERT tone. Tests inject a scorer; the transformer is loaded only when scoring for real."""

from __future__ import annotations

import sys


def clip_tone(positive: float, negative: float) -> float:
    """Net tone in ``[-1, 1]``. Neutral probability is kept by the caller and is not part of the net."""
    tone = float(positive) - float(negative)
    if tone > 1:
        return 1.0
    if tone < -1:
        return -1.0
    return tone


def score_record(positive: float, negative: float, neutral: float) -> dict[str, float]:
    return {
        "positive": float(positive),
        "negative": float(negative),
        "neutral": float(neutral),
        "tone": clip_tone(positive, negative),
    }


def average_scores(scores: list[dict[str, float]]) -> dict[str, float]:
    if not scores:
        return {"positive": float("nan"), "negative": float("nan"), "neutral": float("nan"), "tone": float("nan")}
    positive = sum(item["positive"] for item in scores) / len(scores)
    negative = sum(item["negative"] for item in scores) / len(scores)
    neutral = sum(item["neutral"] for item in scores) / len(scores)
    return score_record(positive, negative, neutral)


class FinBERTScorer:
    """Lazy ``ProsusAI/finbert`` wrapper. One score per turn, then the caller averages."""

    def __init__(self, model_name: str = "ProsusAI/finbert"):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None
        self._labels: list[str] | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                f"FinBERT is not installed for {sys.executable}. "
                "Select the Python (aim) kernel, or install the extra in that environment with: "
                "uv pip install -e '.[nlp]'"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        self._torch = torch
        config_labels = getattr(self._model.config, "id2label", {})
        self._labels = [str(config_labels.get(index, "")).lower() for index in range(len(config_labels))]

    def score(self, text: str) -> dict[str, float]:
        self._load()
        encoded = self._tokenizer(text[:2000], return_tensors="pt", truncation=True, max_length=512)
        with self._torch.no_grad():
            logits = self._model(**encoded).logits
            probs = self._torch.softmax(logits, dim=-1)[0].tolist()
        by_name = {self._labels[index]: float(probs[index]) for index in range(len(probs))}
        return score_record(
            by_name.get("positive", 0.0),
            by_name.get("negative", 0.0),
            by_name.get("neutral", 0.0),
        )
