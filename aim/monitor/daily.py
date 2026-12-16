"""Daily mark of the latest target weights against SPY."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from aim.data.loader import data_root
from aim.data.store import read_table


def targets_path(cfg) -> Path:
    return data_root(cfg) / "state" / "targets.json"


def save_targets(cfg, decision: dict) -> Path:
    """Remember the monthly target weights. This does not change the executed book."""
    weights = decision.get("weights")
    payload = {
        "as_of": decision.get("as_of"),
        "nav": decision.get("nav"),
        "weights": {} if weights is None or getattr(weights, "empty", True) else {str(symbol): float(weight) for symbol, weight in weights.items()},
    }
    path = targets_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_targets(cfg) -> dict:
    path = targets_path(cfg)
    if not path.exists():
        return {"as_of": None, "nav": None, "weights": {}}
    return json.loads(path.read_text())


def _closes(prices: pd.DataFrame, symbol: str) -> pd.Series:
    if prices is None or prices.empty or "symbol" not in prices.columns:
        return pd.Series(dtype=float)
    mine = prices.loc[prices["symbol"].astype(str) == symbol, ["date", "close"]].copy()
    if mine.empty:
        return pd.Series(dtype=float)
    mine["date"] = pd.to_datetime(mine["date"])
    return mine.drop_duplicates("date").set_index("date")["close"].astype(float).sort_index()


def daily_return(prices: pd.DataFrame, weights: dict[str, float], benchmark: str) -> dict:
    """One-day return of the target book and of the benchmark, using the last two closes."""
    bench = _closes(prices, benchmark)
    if len(bench) < 2:
        return {"date": None, "portfolio_return": None, "benchmark_return": None, "held": 0}
    day = bench.index[-1]
    prior = bench.index[-2]
    benchmark_return = float(bench.loc[day] / bench.loc[prior] - 1)
    portfolio_return = 0.0
    held = 0
    for symbol, weight in weights.items():
        series = _closes(prices, symbol)
        if prior not in series.index or day not in series.index or float(series.loc[prior]) == 0:
            continue
        portfolio_return += float(weight) * float(series.loc[day] / series.loc[prior] - 1)
        held += 1
    return {
        "date": str(pd.Timestamp(day).date()),
        "portfolio_return": portfolio_return,
        "benchmark_return": benchmark_return,
        "held": held,
    }


def record_daily(cfg) -> dict:
    """Append today's mark. Missing targets record the benchmark only."""
    prices = read_table(data_root(cfg) / "prices" / "eod.parquet")
    targets = load_targets(cfg)
    mark = daily_return(prices, dict(targets.get("weights") or {}), str(cfg.data.benchmark))
    path = cfg.resolve(cfg.paths.reports_dir) / "performance" / "daily.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "date": mark["date"],
        "portfolio_return": mark["portfolio_return"],
        "benchmark_return": mark["benchmark_return"],
        "held": mark["held"],
        "targets_as_of": targets.get("as_of"),
    }
    frame = pd.DataFrame([row])
    if path.exists():
        prior = pd.read_csv(path)
        prior = prior.loc[prior["date"].astype(str) != str(row["date"])]
        frame = pd.concat([prior, frame], ignore_index=True)
    frame.to_csv(path, index=False)
    mark["path"] = str(path)
    return mark
