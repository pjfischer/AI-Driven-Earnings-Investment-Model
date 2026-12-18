"""Cardinality-constrained allocation.

A position cap that cannot fund the requested names raises the holding count.
Locked names inside the holding period stay in the book unless a hard risk
limit trips. Cash left by the turnover cap is invested up to the position cap
and the sector cap.
"""

from __future__ import annotations

import math

import cvxpy as cp
import numpy as np
import pandas as pd


def minimum_names(min_names: int, max_names: int, max_weight: float) -> int:
    """Smallest book that can still be fully invested under the position cap."""
    needed = math.ceil((1.0 / max_weight) - 1e-9)
    return int(min(max_names, max(min_names, needed)))


def passes_risk(row: dict | pd.Series, max_annual_vol: float, max_leverage: float, require_positive_fcf: bool) -> bool:
    vol = _num(row.get("annual_vol"))
    leverage = _num(row.get("leverage"))
    fcf = _num(row.get("fcf"))
    if vol is not None and vol > max_annual_vol:
        return False
    if leverage is not None and leverage > max_leverage:
        return False
    if require_positive_fcf and fcf is not None and fcf <= 0:
        return False
    return True


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _or(value, default: float) -> float:
    number = _num(value)
    return default if number is None else number


def locked_symbols(positions: list[dict], as_of, min_hold_days: int, hard_exits: set[str]) -> list[str]:
    """Names that cannot be sold yet. A hard risk limit overrides the hold."""
    as_of = pd.Timestamp(as_of)
    locked = []
    for position in positions:
        symbol = position["symbol"]
        if symbol in hard_exits:
            continue
        entry = pd.Timestamp(position["entry_date"])
        if (as_of - entry).days < min_hold_days:
            locked.append(symbol)
    return locked


def choose_names(
    ranked: list[str],
    sectors: dict[str, str],
    locked: list[str],
    max_names: int,
    min_count: int,
    sector_cap: float,
    min_weight: float,
) -> list[str]:
    selected: list[str] = []
    for name in locked:
        if name not in selected:
            selected.append(name)

    def room(sector: str) -> bool:
        count = sum(1 for name in selected if sectors.get(name, "Unknown") == sector)
        return (count + 1) * min_weight <= sector_cap + 1e-9

    for name in ranked:
        if name in selected:
            continue
        if len(selected) >= max_names:
            break
        if not room(sectors.get(name, "Unknown")):
            continue
        selected.append(name)
    if len(selected) < min_count:
        for name in ranked:
            if name not in selected:
                selected.append(name)
            if len(selected) >= min_count:
                break
    if len(locked) > max_names:
        return list(dict.fromkeys(locked))
    if len(selected) <= max_names:
        return selected
    kept = [name for name in selected if name in locked]
    for name in ranked:
        if name not in kept:
            kept.append(name)
        if len(kept) >= max_names:
            break
    return kept


def allocate(
    scores: pd.Series,
    sectors: pd.Series,
    volatility: pd.Series,
    current: pd.Series,
    locked: list[str],
    min_names: int,
    max_names: int,
    min_weight: float,
    max_weight: float,
    sector_cap: float,
    risk_aversion: float,
    cost_rate: float,
    max_turnover: float,
    min_change: float,
    horizon_days: int = 20,
    min_position: float = 0.03,
) -> pd.Series:
    """Maximize predicted return net of risk and transaction costs."""
    ranked = [symbol for symbol in scores.sort_values(ascending=False).index if symbol in scores.index]
    min_count = minimum_names(min_names, max_names, max_weight)
    sector_map = sectors.to_dict() if isinstance(sectors, pd.Series) else dict(sectors)
    selected = choose_names(ranked, sector_map, locked, max_names, min_count, sector_cap, min_weight)
    names = list(dict.fromkeys([*selected, *current.index.tolist()]))
    names = [name for name in names if name in scores.index or name in current.index or name in locked]
    if not names:
        return pd.Series(dtype=float)
    mu = np.array([_or(scores.get(name), 0.0) for name in names])
    vol = np.array([_or(volatility.get(name), 0.25) for name in names])
    variance = np.clip(vol, 0.05, None) ** 2 * (horizon_days / 252.0)
    covariance = np.diag(variance) + 1e-6 * np.eye(len(names))
    current_weight = np.array([float(current.get(name, 0.0) or 0.0) for name in names])
    selected_set = set(selected) | set(locked)
    lower_bound = np.array([min_weight if name in selected_set else 0.0 for name in names])
    upper_bound = np.array([max_weight if name in selected_set else 0.0 for name in names])
    # A locked book that is larger than the cap still has to sum to one.
    if upper_bound.sum() < 1:
        upper_bound = np.maximum(upper_bound, 1.0 / max(len(names), 1))
    lower_bound = np.minimum(lower_bound, upper_bound)
    if lower_bound.sum() > 1:
        lower_bound = lower_bound / lower_bound.sum()
    weights = _solve(mu, covariance, current_weight, lower_bound, upper_bound, names, sector_map, sector_cap, risk_aversion, cost_rate)
    if weights is None:
        weights = _fallback(names, selected, locked, min_weight, max_weight)
    weights = _pin_small_trades(weights, current_weight, min_change, mu, covariance, lower_bound, upper_bound, names, sector_map, sector_cap, risk_aversion, cost_rate)
    weights = _cap_turnover(weights, current_weight, max_turnover)
    series = pd.Series(weights, index=names)
    series = series[series > 1e-4]
    total = float(series.sum())
    # Solver noise around a fully invested book is rescaled.
    if 0.98 <= total <= 1.02:
        series = series / total
    series = _sweep_small_holdings(series, selected, min_position, max_weight)
    series = _invest_cash(series, selected, sector_map, max_weight, sector_cap)
    return series.sort_values(ascending=False)


def _sweep_small_holdings(series: pd.Series, recommended: list[str], min_position: float, max_weight: float) -> pd.Series:
    """Sell holdings below the minimum position and add that weight to the recommended names."""
    if series.empty or min_position <= 0:
        return series
    recommended_set = set(recommended)
    dust = [name for name, weight in series.items() if name not in recommended_set and float(weight) < min_position]
    if not dust:
        return series
    freed = float(series.loc[dust].sum())
    kept = series.drop(index=dust)
    recipients = [name for name in recommended if name in kept.index and float(kept[name]) > 0]
    if not recipients:
        recipients = [name for name in recommended if name in kept.index]
    if not recipients or freed <= 0:
        return kept
    kept = _give_weight(kept, recipients, freed, max_weight)
    return kept[kept > 1e-4]


def _invest_cash(series: pd.Series, selected: list[str], sectors: dict[str, str], max_weight: float, sector_cap: float) -> pd.Series:
    """Put uninvested weight into the selected names without passing either cap."""
    if series.empty:
        return series
    recipients = [name for name in selected if name in series.index]
    for _ in range(len(recipients) + 2):
        gap = 1.0 - float(series.sum())
        if gap <= 1e-6 or not recipients:
            break
        used: dict[str, float] = {}
        for name, weight in series.items():
            sector = sectors.get(name, "Unknown")
            used[sector] = used.get(sector, 0.0) + float(weight)
        room: dict[str, float] = {}
        for name in recipients:
            sector = sectors.get(name, "Unknown")
            space = min(max(0.0, max_weight - float(series[name])), max(0.0, sector_cap - used.get(sector, 0.0)))
            if space > 1e-8:
                room[name] = space
        if not room:
            break
        room_series = pd.Series(room)
        give = room_series / float(room_series.sum()) * gap
        give = pd.concat([give.rename("give"), room_series.rename("room")], axis=1).min(axis=1)
        for sector in set(sectors.get(name, "Unknown") for name in give.index):
            members = [name for name in give.index if sectors.get(name, "Unknown") == sector]
            sector_room = max(0.0, sector_cap - used.get(sector, 0.0))
            offered = float(give.loc[members].sum())
            if offered > sector_room + 1e-8 and offered > 0:
                give.loc[members] = give.loc[members] * (sector_room / offered)
        if float(give.sum()) <= 1e-8:
            break
        for name, extra in give.items():
            series.loc[name] = float(series.loc[name]) + float(extra)
    return series[series > 1e-4]


def _give_weight(series: pd.Series, recipients: list[str], amount: float, max_weight: float) -> pd.Series:
    """Add weight in proportion to what the recipients already hold, without passing the position cap."""
    remaining = float(amount)
    for _ in range(len(recipients) + 1):
        if remaining <= 1e-8:
            break
        room = pd.Series({name: max(0.0, max_weight - float(series[name])) for name in recipients})
        room = room[room > 1e-8]
        if room.empty:
            break
        base = series.reindex(room.index).astype(float).clip(lower=0)
        if float(base.sum()) <= 0:
            base = pd.Series(1.0, index=room.index)
        share = base / float(base.sum()) * remaining
        give = pd.concat([share.rename("share"), room.rename("room")], axis=1).min(axis=1)
        for name, extra in give.items():
            series.loc[name] = float(series.loc[name]) + float(extra)
        remaining -= float(give.sum())
        if float(give.sum()) <= 1e-8:
            break
    return series


def _solve(mu, covariance, current, lower, upper, names, sectors, sector_cap, risk_aversion, cost_rate):
    size = len(names)
    weight = cp.Variable(size)
    turnover = cp.Variable(size)
    objective = cp.Maximize(mu @ weight - risk_aversion * cp.quad_form(weight, cp.psd_wrap(covariance)) - cost_rate * cp.sum(turnover))
    constraints = [
        cp.sum(weight) == 1,
        weight >= lower,
        weight <= upper,
        turnover >= weight - current,
        turnover >= current - weight,
    ]
    for sector in sorted(set(sectors.get(name, "Unknown") for name in names)):
        indexes = [index for index, name in enumerate(names) if sectors.get(name, "Unknown") == sector]
        if not indexes:
            continue
        locked_floor = float(lower[indexes].sum())
        constraints.append(cp.sum(weight[indexes]) <= max(sector_cap, locked_floor))
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.OSQP, warm_start=False)
    except cp.SolverError:
        return None
    if weight.value is None:
        return None
    return np.clip(np.asarray(weight.value, dtype=float), 0, None)


def _pin_small_trades(weights, current, min_change, mu, covariance, lower, upper, names, sectors, sector_cap, risk_aversion, cost_rate):
    if weights is None or min_change <= 0:
        return weights
    pinned_lower = lower.copy()
    pinned_upper = upper.copy()
    changed = False
    for index, (new, old) in enumerate(zip(weights, current, strict=False)):
        if 1e-8 < abs(new - old) < min_change:
            pinned_lower[index] = old
            pinned_upper[index] = old
            changed = True
    if not changed:
        return weights
    if pinned_lower.sum() > 1 + 1e-6 or pinned_upper.sum() < 1 - 1e-6:
        return weights
    resolved = _solve(mu, covariance, current, pinned_lower, pinned_upper, names, sectors, sector_cap, risk_aversion, cost_rate)
    return weights if resolved is None else resolved


def _cap_turnover(weights: np.ndarray, current: np.ndarray, max_turnover: float) -> np.ndarray:
    one_way = 0.5 * float(np.abs(weights - current).sum())
    if max_turnover <= 0 or one_way <= max_turnover or one_way == 0:
        return weights
    scale = max_turnover / one_way
    blended = current + scale * (weights - current)
    return np.clip(blended, 0, None)


def _fallback(names, selected, locked, min_weight, max_weight) -> np.ndarray:
    chosen = [name for name in names if name in set(selected) | set(locked)] or list(names)
    raw = np.array([1.0 if name in chosen else 0.0 for name in names])
    if raw.sum() == 0:
        raw = np.ones(len(names))
    weights = raw / raw.sum()
    return np.clip(weights, 0, max_weight)
