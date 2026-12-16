"""Retraining stays off the monthly rebalance, and the daily mark uses target weights."""

import pandas as pd
import pytest

from aim.config import load_config
from aim.monitor.daily import daily_return
from aim.schedule import run_monthly, run_quarterly, signal_names


def test_monthly_predicts_and_rebalances_without_training():
    calls = []
    summary = run_monthly(lambda: calls.append("predict") or 10, lambda: calls.append("rebalance") or "report.md")
    assert calls == ["predict", "rebalance"]
    assert summary["trained"] is False
    assert summary["predicted"] == 10


def test_quarterly_sets_the_tree_and_does_not_rebalance():
    cfg = load_config()
    seen = {}

    def train():
        seen["booster"] = cfg["model"]["booster"]
        return {"promoted": False}

    summary = run_quarterly(cfg, train)
    assert seen["booster"] == "hist_gbdt"
    assert summary["retrained"] is True
    assert summary["rebalanced"] is False
    assert signal_names(cfg) == ["sentiment", "guidance", "fundamentals", "revisions", "valuation"]


def test_daily_return_compares_the_book_with_spy():
    prices = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA", "SPY", "SPY"],
            "date": pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-14", "2026-12-15"]),
            "close": [100.0, 110.0, 400.0, 404.0],
        }
    )
    mark = daily_return(prices, {"AAA": 0.5}, "SPY")
    assert mark["date"] == "2026-12-15"
    assert mark["portfolio_return"] == pytest.approx(0.05)
    assert mark["benchmark_return"] == pytest.approx(0.01)
    assert mark["held"] == 1
