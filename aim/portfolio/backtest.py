"""Weekly backtest. Decisions use the close of the rebalance date and earn the next interval."""

from __future__ import annotations

import pandas as pd

from aim.portfolio.rebalance import build_targets
from aim.portfolio.state import empty_state


def run_backtest(panel: pd.DataFrame, prices: pd.DataFrame, cfg, start, end, score_col: str = "predicted") -> dict:
    dates = _rebalance_dates(prices, start, end, int(cfg.rebalance.interval_days))
    state = empty_state(float(cfg.backtest.initial_capital))
    equity = []
    benchmark = []
    nav = float(cfg.backtest.initial_capital)
    spy = float(cfg.backtest.initial_capital)
    turnover = 0.0
    cost = 0.0
    holdings = []
    closes = _close_frame(prices)
    for index, as_of in enumerate(dates[:-1]):
        decision = build_targets(panel, state, as_of, cfg, score_col=score_col)
        nxt = dates[index + 1]
        asset_return = _period_return(closes, decision["weights"], as_of, nxt)
        cost_return = decision["one_way_turnover"] * float(cfg.optimizer.transaction_cost_bps) / 10000.0
        nav = nav * (1 + asset_return - cost_return)
        spy_return = _one_return(closes, str(cfg.data.benchmark), as_of, nxt)
        spy = spy * (1 + (spy_return if spy_return == spy_return else 0))
        turnover += decision["one_way_turnover"]
        cost += decision["estimated_cost"]
        state = _mark_state(state, decision, as_of, nav)
        equity.append({"date": nxt, "equity": nav})
        benchmark.append({"date": nxt, "equity": spy})
        holdings.append({"date": str(pd.Timestamp(as_of).date()), "holdings": ",".join(decision["weights"].index)})
    equity_frame = pd.DataFrame(equity)
    benchmark_frame = pd.DataFrame(benchmark)
    return {
        "equity": equity_frame,
        "benchmark": benchmark_frame,
        "turnover": turnover,
        "cost": cost,
        "holdings": pd.DataFrame(holdings),
        "state": state,
    }


def _rebalance_dates(prices: pd.DataFrame, start, end, interval_days: int) -> list[pd.Timestamp]:
    dates = pd.to_datetime(prices["date"])
    window = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))].sort_values().unique()
    if len(window) == 0:
        return []
    chosen = [pd.Timestamp(window[0])]
    for stamp in window[1:]:
        stamp = pd.Timestamp(stamp)
        if (stamp - chosen[-1]).days >= interval_days:
            chosen.append(stamp)
    if pd.Timestamp(window[-1]) != chosen[-1]:
        chosen.append(pd.Timestamp(window[-1]))
    return chosen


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
