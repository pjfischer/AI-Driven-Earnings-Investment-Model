"""One feature row per earnings call, using only information published by the call date."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from aim.data.universe import SECTOR_ETF
from aim.features.composite import hand_composite
from aim.features.definitions import GUIDANCE_DIRECTION
from aim.features.pit import available, last_on_or_before
from aim.features.surprises import (
    analyst_eps_surprise,
    estimate_revision,
    guidance_surprise,
    is_new_information,
)

FUNDAMENTAL_COLUMNS = [
    "revenue_growth",
    "revenue_acceleration",
    "eps_growth",
    "operating_margin",
    "fcf_margin",
    "roic",
    "earnings_yield",
    "estimate_revision",
    "momentum_126d",
    "annual_vol",
    "leverage",
    "fcf",
]


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _yoy(history: pd.DataFrame, column: str) -> tuple[float, float]:
    """Latest year-over-year change and the change in that growth versus the prior quarter."""
    if history.empty or column not in history.columns or len(history) < 5:
        return float("nan"), float("nan")
    values = pd.to_numeric(history[column], errors="coerce").tolist()
    latest, base = values[-1], values[-5]
    prior, prior_base = values[-2], values[-6] if len(values) >= 6 else float("nan")
    growth = (latest / base - 1) if _finite(latest) and _finite(base) and base not in (0, 0.0) else float("nan")
    prior_growth = (
        (prior / prior_base - 1) if _finite(prior) and _finite(prior_base) and prior_base not in (0, 0.0) else float("nan")
    )
    acceleration = growth - prior_growth if _finite(growth) and _finite(prior_growth) else float("nan")
    return growth, acceleration


def fundamental_snapshot(statements: pd.DataFrame, symbol: str, call_date, close: float | None) -> dict:
    history = available(statements, symbol, call_date, "filed")
    if history.empty:
        return {column: float("nan") for column in ("revenue_growth", "revenue_acceleration", "eps_growth", "operating_margin", "fcf_margin", "roic", "earnings_yield", "leverage", "fcf")}
    history = history.sort_values("period_end" if "period_end" in history.columns else "filed")
    revenue_growth, revenue_acceleration = _yoy(history, "revenue")
    eps_growth, _ignored = _yoy(history, "eps_diluted")
    latest = history.iloc[-1]
    revenue = latest.get("revenue")
    operating = latest.get("operating_income")
    fcf = latest.get("fcf")
    equity = latest.get("equity")
    debt = latest.get("total_debt")
    operating_margin = float(operating) / float(revenue) if _finite(operating) and _finite(revenue) and float(revenue) else float("nan")
    fcf_margin = float(fcf) / float(revenue) if _finite(fcf) and _finite(revenue) and float(revenue) else float("nan")
    capital = (float(equity) if _finite(equity) else 0.0) + (float(debt) if _finite(debt) else 0.0)
    roic = float(operating) / capital if _finite(operating) and capital > 0 else float("nan")
    if _finite(equity) and float(equity) <= 0:
        leverage = float("inf")
    elif _finite(debt) and _finite(equity) and float(equity) > 0:
        leverage = float(debt) / float(equity)
    else:
        leverage = float("nan")
    trailing_eps = pd.to_numeric(history["eps_diluted"], errors="coerce").tail(4).sum(min_count=4) if "eps_diluted" in history else float("nan")
    earnings_yield = (
        float(trailing_eps) / float(close)
        if _finite(trailing_eps) and _finite(close) and float(close) > 0
        else float("nan")
    )
    return {
        "revenue_growth": revenue_growth,
        "revenue_acceleration": revenue_acceleration,
        "eps_growth": eps_growth,
        "operating_margin": operating_margin,
        "fcf_margin": fcf_margin,
        "roic": roic,
        "earnings_yield": earnings_yield,
        "leverage": leverage,
        "fcf": float(fcf) if _finite(fcf) else float("nan"),
    }


def price_features(closes: pd.Series, call_date, momentum_days: int, vol_window: int) -> dict:
    """Momentum and volatility ending at the last close on or before the call."""
    empty = {"momentum_126d": float("nan"), "annual_vol": float("nan"), "close": float("nan"), "feature_date": pd.NaT}
    if closes is None or closes.empty:
        return empty
    series = closes.sort_index()
    series.index = pd.to_datetime(series.index)
    asof = last_on_or_before(series, call_date)
    if asof is None:
        return empty
    location = series.index.get_loc(asof)
    if isinstance(location, slice):
        location = location.stop - 1
    close = float(series.iloc[location])
    momentum = float("nan")
    if location >= momentum_days:
        base = float(series.iloc[location - momentum_days])
        if base:
            momentum = close / base - 1
    window = series.iloc[max(0, location - vol_window) : location + 1]
    returns = window.pct_change().dropna()
    annual_vol = float(returns.std(ddof=0) * math.sqrt(252)) if len(returns) >= max(5, vol_window // 2) else float("nan")
    return {"momentum_126d": momentum, "annual_vol": annual_vol, "close": close, "feature_date": asof}


def build_panel(
    scores: pd.DataFrame,
    statements: pd.DataFrame,
    earnings: pd.DataFrame,
    prices: pd.DataFrame,
    sectors: pd.Series,
    composite_weights: dict[str, float],
    momentum_days: int = 126,
    vol_window: int = 60,
    new_information_delta: float = 0.15,
) -> pd.DataFrame:
    """Join transcript scores to fundamentals and prices that were already public."""
    if scores is None or scores.empty:
        return pd.DataFrame()
    price_map = _close_map(prices)
    rows = []
    prior: dict[str, dict] = {}
    ordered = scores.sort_values(["symbol", "call_date"])
    for record in ordered.itertuples(index=False):
        symbol = record.symbol
        call_date = pd.Timestamp(record.call_date)
        closes = price_map.get(symbol, pd.Series(dtype=float))
        market = price_features(closes, call_date, momentum_days, vol_window)
        facts = fundamental_snapshot(statements, symbol, call_date, market["close"])
        action = getattr(record, "guidance_action", None)
        direction = GUIDANCE_DIRECTION.get(action)
        current = {
            "guidance_action": action,
            "demand_outlook": getattr(record, "demand_outlook", None),
            "revenue_outlook": getattr(record, "revenue_outlook", None),
            "margin_outlook": getattr(record, "margin_outlook", None),
            "capex_outlook": getattr(record, "capex_outlook", None),
            "new_phrases": _phrase_list(getattr(record, "new_phrases", None)),
        }
        previous = prior.get(symbol)
        sector = sectors.get(symbol, "Unknown") if sectors is not None else "Unknown"
        row = {
            "symbol": symbol,
            "year": int(record.year),
            "quarter": int(record.quarter),
            "call_date": call_date,
            "sector": sector if isinstance(sector, str) else "Unknown",
            "sector_etf": SECTOR_ETF.get(sector if isinstance(sector, str) else "Unknown", "SPY"),
            "management_sentiment": _attr(record, "management_sentiment"),
            "sentiment_change": _attr(record, "sentiment_change"),
            "uncertainty": _attr(record, "uncertainty"),
            "guidance_confidence": _attr(record, "guidance_confidence"),
            "guidance_direction": float(direction) if direction is not None else float("nan"),
            "analyst_tone": _attr(record, "analyst_tone"),
            "demand_outlook": _attr(record, "demand_outlook"),
            "financial_risk": _attr(record, "financial_risk"),
            "qa_specificity": _attr(record, "qa_specificity"),
            "answer_avoidance": _avoidance(_attr(record, "avoided_questions")),
            "analyst_disagreement": _attr(record, "analyst_disagreement"),
            "competitive_position": _competitive(_attr(record, "pricing_power"), _attr(record, "competitive_pressure")),
            "guidance_surprise": guidance_surprise(action, previous.get("guidance_action") if previous else None),
            "analyst_eps_surprise": analyst_eps_surprise(earnings, symbol, call_date),
            "is_new_information": is_new_information(current, previous, new_information_delta),
            "estimate_revision": estimate_revision(earnings, symbol, call_date),
            "feature_date": market["feature_date"],
            **facts,
            "momentum_126d": market["momentum_126d"],
            "annual_vol": market["annual_vol"],
        }
        rows.append(row)
        prior[symbol] = current
    panel = pd.DataFrame(rows)
    panel["call_quarter"] = pd.to_datetime(panel["call_date"]).dt.to_period("Q").astype(str)
    panel["hand_composite"] = hand_composite(panel, composite_weights)
    return panel


def _close_map(prices: pd.DataFrame) -> dict[str, pd.Series]:
    if prices is None or prices.empty:
        return {}
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    out = {}
    for symbol, group in frame.groupby("symbol"):
        series = group.sort_values("date").drop_duplicates("date").set_index("date")["close"].astype(float)
        out[symbol] = series
    return out


def _attr(record, name: str) -> float:
    value = getattr(record, name, float("nan"))
    if isinstance(value, (list, dict)):
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _avoidance(count: float) -> float:
    if not _finite(count):
        return float("nan")
    return min(max(count, 0.0), 5.0) / 5.0


def _competitive(pricing_power: float, pressure: float) -> float:
    if not _finite(pricing_power) or not _finite(pressure):
        return float("nan")
    score = pricing_power - pressure
    return float(np.clip(score, -1, 1))


def _phrase_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value:
        return [part.strip() for part in value.split("|") if part.strip()]
    return []
