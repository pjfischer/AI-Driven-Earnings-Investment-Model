"""Point-in-time daily backtest.

The book starts on the first trading day of the window. Each day uses only
earnings calls dated on or before that day. A new call updates that name's
score. Holdings change only when the rebalance interval says so, and the
equity curve compounds the close-to-close return.
"""

from __future__ import annotations

import pandas as pd

from aim.models.train import model_for_date, score_available
from aim.portfolio.rebalance import build_targets, latest_candidates
from aim.portfolio.state import empty_state


def run_backtest(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    cfg,
    start,
    end,
    score_col: str = "predicted",
    models: dict | None = None,
    feature_columns: list[str] | None = None,
) -> dict:
    days = _trading_days(prices, start, end)
    panel = panel.copy()
    if "predicted" not in panel.columns:
        panel["predicted"] = float("nan")
    closes = _close_frame(prices)
    state = empty_state(float(cfg.backtest.initial_capital))
    nav = float(cfg.backtest.initial_capital)
    spy = float(cfg.backtest.initial_capital)
    weights = pd.Series(dtype=float)
    turnover = 0.0
    cost = 0.0
    last_rebalance = None
    rebalances = 0
    holdings = []
    equity = []
    benchmark = []
    call_days = set()
    if not panel.empty and "call_date" in panel.columns:
        call_days = set(pd.to_datetime(panel["call_date"]).dt.normalize())
    interval = int(cfg.rebalance.interval_days)
    columns = list(feature_columns or [])
    for index, day in enumerate(days):
        if index > 0:
            nav *= 1 + _period_return(closes, weights, days[index - 1], day)
            spy_return = _one_return(closes, str(cfg.data.benchmark), days[index - 1], day)
            spy *= 1 + (spy_return if spy_return == spy_return else 0.0)
        state["nav"] = nav
        due = last_rebalance is None or (day - last_rebalance).days >= interval
        if models and (due or pd.Timestamp(day).normalize() in call_days):
            _refresh_predictions(panel, day, model_for_date(models, day), columns)
        if due:
            decision = build_targets(panel, state, day, cfg, score_col=score_col)
            cost_return = decision["one_way_turnover"] * float(cfg.optimizer.transaction_cost_bps) / 10000.0
            nav *= 1 - cost_return
            state["nav"] = nav
            weights = decision["weights"]
            state = _mark_state(state, decision, day, nav)
            last_rebalance = day
            turnover += decision["one_way_turnover"]
            cost += decision["estimated_cost"]
            rebalances += 1
            holdings.extend(_execution_rows(closes, decision["weights"], day, nav))
        equity.append({"date": day, "equity": nav})
        benchmark.append({"date": day, "equity": spy})
    equity_frame = pd.DataFrame(equity, columns=["date", "equity"])
    benchmark_frame = pd.DataFrame(benchmark, columns=["date", "equity"])
    if not equity_frame.empty:
        equity_frame["daily_return"] = equity_frame["equity"].pct_change().fillna(0.0)
        benchmark_frame["daily_return"] = benchmark_frame["equity"].pct_change().fillna(0.0)
    return {
        "equity": equity_frame,
        "benchmark": benchmark_frame,
        "turnover": turnover,
        "cost": cost,
        "holdings": pd.DataFrame(holdings, columns=["date", "symbol", "weight", "price", "shares"]),
        "state": state,
        "trading_days": len(days),
        "rebalances": rebalances,
        "start": None if not days else str(pd.Timestamp(days[0]).date()),
        "end": None if not days else str(pd.Timestamp(days[-1]).date()),
    }


def _refresh_predictions(panel: pd.DataFrame, day, model, columns: list[str]) -> None:
    """Replace scores for calls already public. Later calls stay untouched."""
    if model is None or not columns:
        return
    candidates = latest_candidates(panel, day, "predicted")
    if candidates.empty:
        return
    panel.loc[candidates.index, "predicted"] = score_available(model, candidates, columns)


def _trading_days(prices: pd.DataFrame, start, end) -> list[pd.Timestamp]:
    if prices is None or prices.empty or "date" not in prices.columns:
        return []
    dates = pd.to_datetime(prices["date"])
    window = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))].sort_values().unique()
    return [pd.Timestamp(day) for day in window]


def _execution_rows(closes: pd.DataFrame, weights: pd.Series, day, nav: float) -> list[dict]:
    rows = []
    for symbol, weight in weights.items():
        price = _price(closes, symbol, day)
        shares = float(weight) * float(nav) / price if price and price == price and price > 0 else float("nan")
        rows.append(
            {
                "date": str(pd.Timestamp(day).date()),
                "symbol": symbol,
                "weight": float(weight),
                "price": price,
                "shares": shares,
            }
        )
    return rows


def _price(closes: pd.DataFrame, symbol: str, day) -> float:
    if closes.empty or symbol not in closes.columns:
        return float("nan")
    series = closes[symbol].dropna()
    known = series[series.index <= pd.Timestamp(day)]
    if known.empty:
        return float("nan")
    return float(known.iloc[-1])


def _close_frame(prices: pd.DataFrame) -> pd.DataFrame:
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()


def _period_return(closes: pd.DataFrame, weights: pd.Series, start, end) -> float:
    if weights.empty:
        return 0.0
    total = 0.0
    for symbol, weight in weights.items():
        total += float(weight) * _one_return(closes, symbol, start, end)
    return total


def _one_return(closes: pd.DataFrame, symbol: str, start, end) -> float:
    if symbol not in closes.columns:
        return 0.0
    series = closes[symbol].dropna()
    start_price = series[series.index <= pd.Timestamp(start)]
    end_price = series[series.index <= pd.Timestamp(end)]
    if start_price.empty or end_price.empty:
        return 0.0
    begin = float(start_price.iloc[-1])
    finish = float(end_price.iloc[-1])
    if begin == 0:
        return 0.0
    return finish / begin - 1


def _mark_state(state: dict, decision: dict, as_of, nav: float) -> dict:
    previous = {item["symbol"]: item for item in state.get("positions") or []}
    positions = []
    for symbol, weight in decision["weights"].items():
        entry = previous.get(symbol, {}).get("entry_date", str(pd.Timestamp(as_of).date()))
        positions.append({"symbol": symbol, "weight": float(weight), "entry_date": entry, "shares": 0})
    return {"as_of": str(pd.Timestamp(as_of).date()), "nav": float(nav), "positions": positions}
