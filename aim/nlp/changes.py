"""Quarter-over-quarter language change."""

from __future__ import annotations

import math

from aim.nlp.schema import NUMERIC_FIELDS


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def language_change(current: dict | None, prior: dict | None) -> dict:
    """Numeric deltas versus the prior call, plus phrase lists from the current extraction."""
    deltas = {}
    for field in NUMERIC_FIELDS:
        if current is None or prior is None or not _finite(current.get(field)) or not _finite(prior.get(field)):
            deltas[f"{field}_change"] = float("nan")
        else:
            deltas[f"{field}_change"] = float(current[field]) - float(prior[field])
    current = current or {}
    deltas["new_phrases"] = list(current.get("new_phrases") or [])
    deltas["dropped_phrases"] = list(current.get("dropped_phrases") or [])
    return deltas


def sentiment_change(current_tone: float, prior_tone: float) -> float:
    if not _finite(current_tone) or not _finite(prior_tone):
        return float("nan")
    delta = float(current_tone) - float(prior_tone)
    if delta > 1:
        return 1.0
    if delta < -1:
        return -1.0
    return delta
