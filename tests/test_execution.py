"""Paper-trading guardrails. No Gateway and no network."""

import pandas as pd
import pytest

from aim.config import load_config
from aim.execution.ibkr import ExecutionDisabled, assert_mode, execute_orders, reconcile
from aim.execution.recommendations import order_intents
from aim.monitor.performance import feature_effectiveness, performance_stats


class FakeBroker:
    def __init__(self, power=1_000_000):
        self.power = power
        self.orders = []

    def buying_power(self):
        return self.power

    def submit_limit(self, symbol, action, quantity, limit_price):
        self.orders.append((symbol, action, quantity, limit_price))
        return str(len(self.orders))

    def status(self, order_id):
        return {"order_id": order_id, "status": "Filled", "filled": 10, "avg_price": 100}

    def disconnect(self):
        pass


def _decision():
    return {
        "nav": 100_000,
        "weights": pd.Series({"AAA": 0.10}),
        "trades": pd.DataFrame(
            [{"symbol": "AAA", "current_weight": 0.0, "target_weight": 0.10, "delta": 0.10, "side": "buy"}]
        ),
        "locked": [],
        "hard_exits": [],
        "one_way_turnover": 0.05,
        "estimated_cost": 50,
    }


def test_execution_is_off_by_default_and_live_is_locked():
    cfg = load_config()
    with pytest.raises(ExecutionDisabled):
        assert_mode(cfg)
    cfg["execution"]["mode"] = "live"
    with pytest.raises(ExecutionDisabled):
        assert_mode(cfg)


def test_paper_orders_use_a_limit_band_and_reconcile_fills():
    orders = order_intents(_decision(), {"AAA": 100.0}, band=0.005)
    assert orders[0]["action"] == "BUY"
    assert orders[0]["quantity"] == 100
    assert orders[0]["limit_price"] == pytest.approx(100.5)
    cfg = load_config()
    cfg["execution"]["mode"] = "paper"
    cfg["execution"]["poll_attempts"] = 1
    cfg["execution"]["poll_seconds"] = 0
    broker = FakeBroker()
    fills = execute_orders(_decision(), {"AAA": 100.0}, cfg, broker=broker)
    assert broker.orders[0][1] == "BUY"
    state = reconcile({"nav": 100_000, "positions": []}, fills, {"AAA": 100.0}, "2026-12-10")
    assert state["positions"][0]["symbol"] == "AAA"
    assert state["positions"][0]["entry_date"] == "2026-12-10"
    assert state["positions"][0]["shares"] == 10


def test_performance_and_feature_report():
    equity = pd.Series([100.0, 101.0, 102.0, 101.0], index=pd.bdate_range("2024-01-02", periods=4))
    stats = performance_stats(equity, equity, turnover=1.2, cost=10)
    assert stats["max_drawdown"] < 0
    assert stats["turnover"] == 1.2
    panel = pd.DataFrame(
        {
            "sector": ["Tech"] * 6,
            "management_sentiment": [0.1, 0.2, 0.0, -0.1, 0.3, 0.2],
            "sentiment_change": [0.2, 0.4, 0.1, -0.2, 0.5, 0.3],
            "ex_sector_20": [0.01, 0.02, 0.0, -0.01, 0.03, 0.02],
        }
    )
    table = feature_effectiveness(panel)
    assert "management_sentiment" in set(table["feature"])
    assert "change_beats_level" in table.attrs
