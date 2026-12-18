"""Position limits, the holding period, sector caps, costs, and turnover."""

import numpy as np
import pandas as pd

from aim.portfolio.optimize import (
    _cap_turnover,
    _sweep_small_holdings,
    allocate,
    locked_symbols,
    minimum_names,
    passes_risk,
)


def _allocate(**overrides):
    symbols = [f"N{i:02d}" for i in range(12)]
    scores = pd.Series({symbol: 0.2 - index * 0.01 for index, symbol in enumerate(symbols)})
    sectors = pd.Series({symbol: "Tech" if index < 4 else "Other" for index, symbol in enumerate(symbols)})
    volatility = pd.Series(0.2, index=symbols)
    kwargs = dict(
        scores=scores,
        sectors=sectors,
        volatility=volatility,
        current=pd.Series(dtype=float),
        locked=[],
        min_names=5,
        max_names=10,
        min_weight=0.05,
        max_weight=0.15,
        sector_cap=0.40,
        risk_aversion=0.1,
        cost_rate=0.001,
        max_turnover=1.0,
        min_change=0.0,
    )
    kwargs.update(overrides)
    return allocate(**kwargs)


def test_book_respects_count_and_weight_limits():
    assert minimum_names(5, 10, 0.15) == 7
    weights = _allocate()
    assert 7 <= len(weights) <= 10
    assert weights.sum() == pytest_approx(1)
    assert weights.max() <= 0.15 + 1e-3
    assert weights.min() >= 0.05 - 1e-3


def test_sector_cap_binds():
    symbols = [f"T{i}" for i in range(4)] + [f"O{i}" for i in range(8)]
    scores = pd.Series({symbol: (1.0 - index * 0.01) for index, symbol in enumerate(symbols)})
    sectors = pd.Series({symbol: "Tech" if symbol.startswith("T") else "Other" for symbol in symbols})
    weights = _allocate(scores=scores, sectors=sectors, volatility=pd.Series(0.2, index=symbols))
    tech = weights.reindex([symbol for symbol in symbols if symbol.startswith("T")]).fillna(0).sum()
    assert tech <= 0.40 + 1e-2


def test_holding_period_blocks_a_sale_until_a_hard_exit():
    positions = [{"symbol": "N11", "entry_date": "2026-12-01", "weight": 0.1}]
    assert locked_symbols(positions, "2026-12-10", 14, set()) == ["N11"]
    assert locked_symbols(positions, "2026-12-10", 14, {"N11"}) == []
    symbols = [f"N{i:02d}" for i in range(12)]
    scores = pd.Series({symbol: 0.01 for symbol in symbols})
    scores["N00"] = 0.5
    weights = _allocate(scores=scores, locked=["N11"], volatility=pd.Series(0.2, index=symbols))
    assert "N11" in weights.index
    assert weights["N11"] >= 0.05 - 1e-3


def test_three_percent_is_kept_and_smaller_holdings_are_sold():
    recommended = [f"N{i:02d}" for i in range(10)]
    weights = pd.Series({symbol: 0.092 for symbol in recommended})
    weights["KEEP"] = 0.03
    weights["SELL"] = 0.025
    weights["DUST"] = 0.025
    cleaned = _sweep_small_holdings(weights, recommended, 0.03, 0.15)
    assert "SELL" not in cleaned.index
    assert "DUST" not in cleaned.index
    assert cleaned["KEEP"] == pytest_approx(0.03)
    assert set(recommended) <= set(cleaned.index)
    assert cleaned.sum() == pytest_approx(1)
    assert cleaned.max() <= 0.15 + 1e-6


def test_holdings_under_three_percent_are_sold_into_the_recommended_book():
    symbols = [f"N{i:02d}" for i in range(10)]
    dust = [f"D{i:02d}" for i in range(15)]
    names = [*symbols, *dust]
    scores = pd.Series(0.0, index=names)
    for index, symbol in enumerate(symbols):
        scores[symbol] = 1 - index * 0.01
    sectors = pd.Series({name: f"S{index % 5}" for index, name in enumerate(names)})
    current = pd.Series({symbol: 0.0925 for symbol in symbols})
    for name in dust:
        current[name] = 0.005
    weights = _allocate(
        scores=scores,
        sectors=sectors,
        volatility=pd.Series(0.2, index=names),
        current=current,
        max_turnover=0.05,
        min_position=0.03,
    )
    assert set(dust).isdisjoint(weights.index)
    assert len(weights) <= 10
    assert weights.sum() == pytest_approx(1)
    assert weights.max() <= 0.15 + 1e-3


def test_turnover_cap_cash_is_invested_without_breaking_the_caps():
    symbols = [f"N{i:02d}" for i in range(12)]
    sectors = pd.Series({symbol: f"S{index % 5}" for index, symbol in enumerate(symbols)})
    weights = _allocate(max_weight=0.25, max_turnover=0.40, sectors=sectors)
    assert weights.sum() == pytest_approx(1)
    assert weights.max() <= 0.25 + 1e-6
    for sector, group in weights.groupby(sectors.reindex(weights.index)):
        assert float(group.sum()) <= 0.40 + 1e-6


def test_turnover_cap_leaves_cash_instead_of_forcing_trades():
    capped = _cap_turnover(np.ones(10) / 10, np.zeros(10), 0.10)
    one_way = 0.5 * np.abs(capped).sum()
    assert one_way <= 0.10 + 1e-6


def test_backtest_holds_new_positions_and_charges_turnover():
    from aim.config import load_config
    from aim.portfolio.backtest import run_backtest

    symbols = [f"N{i:02d}" for i in range(8)]
    dates = pd.bdate_range("2024-01-02", periods=40)
    price_rows = []
    for symbol in [*symbols, "SPY"]:
        for step, day in enumerate(dates):
            price_rows.append({"symbol": symbol, "date": day, "close": 100 * (1.001**step), "volume": 2_000_000})
    panel = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "call_date": dates[0],
                "predicted": 0.05,
                "annual_vol": float("nan") if symbol == "N00" else 0.2,
                "leverage": 0.4,
                "fcf": 1.0,
                "sector": "Tech" if symbol < "N04" else "Other",
                "hand_composite": 0.05,
            }
            for symbol in symbols
        ]
    )
    cfg = load_config()
    cfg["rebalance"]["interval_days"] = 7
    cfg["rebalance"]["min_hold_days"] = 14
    cfg["optimizer"]["max_one_way_turnover"] = 1.0
    result = run_backtest(panel, pd.DataFrame(price_rows), cfg, dates[0], dates[-1])
    held = result["holdings"]
    rebalance_dates = list(dict.fromkeys(held["date"].tolist()))
    first = set(held.loc[held["date"] == rebalance_dates[0], "symbol"])
    second = set(held.loc[held["date"] == rebalance_dates[1], "symbol"])
    assert first
    assert first <= second
    assert (held["price"] > 0).all()
    assert result["turnover"] > 0
    assert len(result["equity"]) == len(dates)
    assert result["equity"]["equity"].iloc[-1] > 0


def test_backtest_ignores_a_call_that_has_not_happened_yet():
    from aim.config import load_config
    from aim.portfolio.backtest import run_backtest

    symbols = [f"N{i:02d}" for i in range(8)]
    dates = pd.bdate_range("2024-01-02", periods=15)
    price_rows = []
    for symbol in [*symbols, "LATER", "SPY"]:
        for step, day in enumerate(dates):
            price_rows.append({"symbol": symbol, "date": day, "close": 50 + step, "volume": 2_000_000})
    rows = [
        {
            "symbol": symbol,
            "call_date": dates[0],
            "predicted": 0.05,
            "annual_vol": 0.2,
            "leverage": 0.4,
            "fcf": 1.0,
            "sector": "Tech",
        }
        for symbol in symbols
    ]
    rows.append(
        {
            "symbol": "LATER",
            "call_date": dates[-1],
            "predicted": 5.0,
            "annual_vol": 0.2,
            "leverage": 0.4,
            "fcf": 1.0,
            "sector": "Other",
        }
    )
    cfg = load_config()
    cfg["rebalance"]["interval_days"] = 1
    cfg["rebalance"]["min_hold_days"] = 14
    cfg["optimizer"]["max_one_way_turnover"] = 1.0
    result = run_backtest(pd.DataFrame(rows), pd.DataFrame(price_rows), cfg, dates[0], dates[-1])
    held = result["holdings"]
    first_day = held["date"].iloc[0]
    last_day = str(pd.Timestamp(dates[-1]).date())
    assert "LATER" not in set(held.loc[held["date"] == first_day, "symbol"])
    assert "LATER" in set(held.loc[held["date"] == last_day, "symbol"])
    curve = result["equity"]
    compounded = float(curve["equity"].iloc[0] * (1 + curve["daily_return"]).prod())
    assert float(curve["equity"].iloc[-1]) == pytest_approx(compounded)
    assert float(curve["equity"].iloc[0]) < float(cfg.backtest.initial_capital)


def test_risk_screen():
    assert not passes_risk({"annual_vol": 0.8, "leverage": 0.2, "fcf": 1}, 0.5, 5, True)
    assert not passes_risk({"annual_vol": 0.2, "leverage": 9, "fcf": 1}, 0.5, 5, True)
    assert not passes_risk({"annual_vol": 0.2, "leverage": 0.2, "fcf": -1}, 0.5, 5, True)
    assert passes_risk({"annual_vol": 0.2, "leverage": 0.2, "fcf": 1}, 0.5, 5, True)


def pytest_approx(value):
    import pytest

    return pytest.approx(value)
