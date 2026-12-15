"""Point-in-time joins, surprises, and the hand-built composite."""

import pandas as pd
import pytest

from aim.config import load_config
from aim.features.composite import hand_composite, renormalize
from aim.features.panel import build_panel
from aim.features.pit import available, first_after, last_on_or_before
from aim.features.surprises import analyst_eps_surprise, guidance_surprise, is_new_information
from aim.labels.returns import holding_return


def test_filing_after_the_call_is_invisible():
    frame = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA"],
            "filed": [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-05-02")],
            "revenue": [10, 999],
        }
    )
    visible = available(frame, "AAA", "2024-02-01", "filed")
    assert list(visible["revenue"]) == [10]


def test_feature_price_is_on_or_before_and_label_is_after():
    dates = pd.bdate_range("2024-01-02", periods=30)
    closes = pd.Series(range(100, 130), index=dates, dtype=float)
    call = dates[5]
    assert last_on_or_before(closes, call) == call
    ret, entry = holding_return(closes, call, 10)
    assert entry == dates[6]
    assert ret == pytest.approx(closes.iloc[16] / closes.iloc[6] - 1)


def test_repeat_disclosure_is_not_new_information():
    current = {"guidance_action": "maintained", "demand_outlook": 0.2, "revenue_outlook": 0.1, "new_phrases": []}
    prior = {"guidance_action": "maintained", "demand_outlook": 0.22, "revenue_outlook": 0.1, "new_phrases": []}
    assert is_new_information(current, prior, threshold=0.15) == 0.0
    current["new_phrases"] = ["AI demand"]
    assert is_new_information(current, prior, threshold=0.15) == 0.0
    current["revenue_outlook"] = 0.4
    assert is_new_information(current, prior, threshold=0.15) == 1.0
    assert guidance_surprise("raised", "cut") == pytest.approx(2.0)


def test_estimate_published_after_the_call_is_ignored():
    earnings = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA"],
            "date": [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-05-02")],
            "eps_actual": [1.2, 9.0],
            "eps_estimated": [1.0, 3.0],
        }
    )
    assert analyst_eps_surprise(earnings, "AAA", "2024-02-01") == pytest.approx(0.2)


def test_missing_composite_groups_are_renormalized():
    weights = dict(load_config().composite)
    assert sum(weights.values()) == pytest.approx(1.0)
    only_sentiment = {"sentiment": 1.0, "guidance": float("nan"), "fundamentals": float("nan"), "revisions": float("nan"), "valuation": float("nan"), "momentum": float("nan")}
    assert renormalize(only_sentiment, weights) == pytest.approx(1.0)
    assert renormalize({key: float("nan") for key in weights}, weights) != renormalize({key: float("nan") for key in weights}, weights)


def test_panel_uses_only_filings_known_at_the_call():
    scores = pd.DataFrame(
        [
            {
                "symbol": "AAA",
                "year": 2024,
                "quarter": 1,
                "call_date": pd.Timestamp("2024-02-01"),
                "management_sentiment": 0.4,
                "sentiment_change": 0.1,
                "uncertainty": 0.2,
                "guidance_confidence": 0.8,
                "guidance_action": "raised",
                "analyst_tone": 0.0,
                "demand_outlook": 0.5,
                "financial_risk": 0.1,
                "qa_specificity": 0.9,
                "avoided_questions": 0,
                "analyst_disagreement": 0.0,
                "pricing_power": 0.4,
                "competitive_pressure": 0.1,
                "new_phrases": "",
            }
        ]
    )
    rows = []
    for quarter, revenue in enumerate([80, 82, 85, 90, 100, 110], start=1):
        period = pd.Timestamp("2022-06-30") + pd.DateOffset(months=3 * (quarter - 1))
        rows.append(
            {
                "symbol": "AAA",
                "period_end": period,
                "filed": period + pd.Timedelta(days=40),
                "revenue": revenue,
                "eps_diluted": 1,
                "operating_income": 20,
                "fcf": 10,
                "equity": 50,
                "total_debt": 10,
            }
        )
    rows.append(
        {
            "symbol": "AAA",
            "period_end": pd.Timestamp("2024-03-31"),
            "filed": pd.Timestamp("2024-05-10"),
            "revenue": 999,
            "eps_diluted": 9,
            "operating_income": 100,
            "fcf": 50,
            "equity": 80,
            "total_debt": 10,
        }
    )
    dates = pd.bdate_range("2023-06-01", "2024-06-01")
    prices = pd.DataFrame({"symbol": "AAA", "date": dates, "close": 100.0, "volume": 1_000_000})
    spy = prices.copy()
    spy["symbol"] = "SPY"
    prices = pd.concat([prices, spy], ignore_index=True)
    panel = build_panel(
        scores,
        pd.DataFrame(rows),
        pd.DataFrame(columns=["symbol", "date", "eps_actual", "eps_estimated"]),
        prices,
        pd.Series({"AAA": "Information Technology"}),
        dict(load_config().composite),
        momentum_days=20,
        vol_window=10,
    )
    assert panel.loc[0, "revenue_growth"] == pytest.approx(110 / 82 - 1)
    assert panel.loc[0, "feature_date"] <= pd.Timestamp("2024-02-01")
    assert panel.loc[0, "is_new_information"] == 1.0
    scored = hand_composite(panel, dict(load_config().composite))
    assert scored.notna().all()
