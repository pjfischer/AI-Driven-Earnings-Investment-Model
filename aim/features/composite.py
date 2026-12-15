"""Hand-built composite. Missing groups are dropped and the remaining weights are renormalized."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _finite(value) -> bool:
    try:
        return value is not None and not (isinstance(value, float) and math.isnan(value)) and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def renormalize(values: dict[str, float], weights: dict[str, float]) -> float:
    present = {
        key: float(value)
        for key, value in values.items()
        if _finite(value) and float(weights.get(key, 0) or 0) > 0
    }
    if not present:
        return float("nan")
    total = sum(float(weights[key]) for key in present)
    if total <= 0:
        return float("nan")
    return sum(present[key] * float(weights[key]) / total for key in present)


def cross_section_z(frame: pd.DataFrame, columns: list[str], by: str = "call_quarter") -> pd.DataFrame:
    """Z-score within each calendar quarter and clip at 3 standard deviations."""
    out = pd.DataFrame(index=frame.index)
    if by not in frame.columns:
        quarter = pd.to_datetime(frame["call_date"]).dt.to_period("Q").astype(str)
    else:
        quarter = frame[by]
    for column in columns:
        if column not in frame.columns:
            out[column] = np.nan
            continue
        values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

        def _z(series: pd.Series) -> pd.Series:
            deviation = series.std(ddof=0)
            if not _finite(deviation) or deviation == 0:
                return series * 0.0
            return ((series - series.mean()) / deviation).clip(-3, 3)

        out[column] = values.groupby(quarter).transform(_z)
    return out


def group_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Map raw features into the six signal groups, each on roughly [-1, 1] after z-scoring."""
    z_columns = [
        "revenue_growth",
        "revenue_acceleration",
        "eps_growth",
        "operating_margin",
        "fcf_margin",
        "roic",
        "earnings_yield",
        "estimate_revision",
        "momentum_126d",
    ]
    zed = cross_section_z(frame, z_columns)
    sentiment = _row_mean(frame, ["management_sentiment", "sentiment_change"])
    guidance_parts = pd.DataFrame(
        {
            "direction": _col(frame, "guidance_direction"),
            "confidence": _col(frame, "guidance_confidence") * 2 - 1,
        },
        index=frame.index,
    )
    guidance = _row_mean(guidance_parts, ["direction", "confidence"])
    fundamentals = _row_mean(
        zed,
        ["revenue_growth", "revenue_acceleration", "eps_growth", "operating_margin", "fcf_margin", "roic"],
    )
    # A z-score of 3 maps to 1 so the group shares a scale with the bounded transcript scores.
    return pd.DataFrame(
        {
            "sentiment": sentiment,
            "guidance": guidance,
            "fundamentals": (fundamentals / 3.0).clip(-1, 1),
            "revisions": (zed["estimate_revision"] / 3.0).clip(-1, 1),
            "valuation": (zed["earnings_yield"] / 3.0).clip(-1, 1),
            "momentum": (zed["momentum_126d"] / 3.0).clip(-1, 1),
        }
    )


def _row_mean(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    present = [column for column in columns if column in frame.columns]
    if not present:
        return pd.Series(np.nan, index=frame.index)
    values = frame[present].apply(pd.to_numeric, errors="coerce")
    return values.mean(axis=1, skipna=True)


def hand_composite(frame: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    groups = group_scores(frame)
    scores = [
        renormalize({key: row[key] for key in groups.columns}, weights)
        for _, row in groups.iterrows()
    ]
    return pd.Series(scores, index=frame.index, name="hand_composite")


def _col(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[name], errors="coerce")
