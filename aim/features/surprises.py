"""Surprises versus prior guidance and versus the analyst estimate known before the call."""

from __future__ import annotations

import math

import pandas as pd

from aim.features.definitions import GUIDANCE_DIRECTION
from aim.features.pit import available


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def guidance_direction(action: str | None) -> float:
    if action not in GUIDANCE_DIRECTION or GUIDANCE_DIRECTION[action] is None:
        return float("nan")
    return float(GUIDANCE_DIRECTION[action])


def guidance_surprise(current_action: str | None, prior_action: str | None) -> float:
    current = guidance_direction(current_action)
    prior = guidance_direction(prior_action)
    if not _finite(current) or not _finite(prior):
        return float("nan")
    return current - prior


def analyst_eps_surprise(earnings: pd.DataFrame, symbol: str, call_date) -> float:
    """Percent surprise on the latest announcement dated on or before the call."""
    past = available(earnings, symbol, call_date, "date")
    if past.empty or "eps_actual" not in past.columns:
        return float("nan")
    row = past.iloc[-1]
    estimate = row.get("eps_estimated")
    actual = row.get("eps_actual")
    if not _finite(estimate) or not _finite(actual) or float(estimate) == 0:
        return float("nan")
    return (float(actual) - float(estimate)) / abs(float(estimate))


def estimate_revision(earnings: pd.DataFrame, symbol: str, call_date) -> float:
    """Change in consensus EPS between the last two announcements known by the call."""
    past = available(earnings, symbol, call_date, "date")
    if len(past) < 2:
        return float("nan")
    latest = past.iloc[-1].get("eps_estimated")
    prior = past.iloc[-2].get("eps_estimated")
    if not _finite(latest) or not _finite(prior) or float(prior) == 0:
        return float("nan")
    return (float(latest) - float(prior)) / abs(float(prior))


def is_new_information(
    current: dict | None,
    prior: dict | None,
    threshold: float = 0.15,
) -> float:
    """0 when this call repeats the prior outlook and lists no new phrases."""
    if current is None or prior is None:
        return 1.0
    phrases = current.get("new_phrases") or []
    if phrases:
        return 1.0
    if current.get("guidance_action") != prior.get("guidance_action"):
        return 1.0
    current_demand = current.get("demand_outlook")
    prior_demand = prior.get("demand_outlook")
    if _finite(current_demand) and _finite(prior_demand) and abs(float(current_demand) - float(prior_demand)) >= threshold:
        return 1.0
    if not _finite(current_demand) or not _finite(prior_demand):
        return 1.0
    return 0.0
