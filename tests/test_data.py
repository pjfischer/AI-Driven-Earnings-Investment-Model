"""Universe rules and FMP payload parsing. No network."""

import pandas as pd

from aim.data.fmp import (
    normalize_transcript,
    select_transcript_periods,
    statements_frame,
    symbols_due,
)
from aim.data.universe import dedupe_share_classes, exclusion_reason, screen_universe


def test_exclusion_reasons_are_explicit():
    assert exclusion_reason(8, 20_000_000, 5_000_000_000, 10, 10_000_000, 2_000_000_000) == "below_min_price"
    assert exclusion_reason(20, 1_000_000, 5_000_000_000, 10, 10_000_000, 2_000_000_000) == "below_min_dollar_volume"
    assert exclusion_reason(20, 20_000_000, 1_000_000_000, 10, 10_000_000, 2_000_000_000) == "below_min_market_cap"
    assert exclusion_reason(20, 20_000_000, 5_000_000_000, 10, 10_000_000, 2_000_000_000) is None


def test_screen_records_the_failed_rule():
    constituents = pd.DataFrame(
        {"ticker": ["AAA", "BBB"], "name": ["A", "B"], "sector": ["Energy", "Energy"]}
    ).set_index("ticker")
    snapshots = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "price": [20.0, 4.0],
            "dollar_volume": [20_000_000.0, 20_000_000.0],
            "market_cap": [5_000_000_000.0, 5_000_000_000.0],
        }
    )
    eligible, excluded = screen_universe(constituents, snapshots, 10, 10_000_000, 2_000_000_000)
    assert list(eligible.index) == ["AAA"]
    assert excluded.loc[excluded["ticker"] == "BBB", "reason"].item() == "below_min_price"


def test_share_classes_keep_class_a():
    frame = pd.DataFrame(
        {
            "ticker": ["GOOG", "GOOGL"],
            "name": ["Alphabet (Class C)", "Alphabet (Class A)"],
            "sector": ["Information Technology", "Information Technology"],
        }
    )
    kept = dedupe_share_classes(frame)
    assert list(kept.index) == ["GOOGL"]


def test_statements_use_filing_date():
    income = [{"date": "2024-03-31", "revenue": 100, "epsDiluted": 1.5, "filingDate": "2024-05-02", "operatingIncome": 20}]
    balance = [{"date": "2024-03-31", "totalStockholdersEquity": 50, "totalDebt": 10, "filingDate": "2024-05-02"}]
    cash = [{"date": "2024-03-31", "freeCashFlow": 12, "filingDate": "2024-05-02"}]
    frame = statements_frame(income, balance, cash, "AAA")
    assert frame.loc[0, "filed"] == pd.Timestamp("2024-05-02")
    assert frame.loc[0, "period_end"] == pd.Timestamp("2024-03-31")
    assert frame.loc[0, "revenue"] == 100


def test_transcript_window_and_resume():
    rows = [
        {"year": 2018, "quarter": 4, "date": "2019-01-30"},
        {"fiscalYear": 2024, "quarter": 2, "date": "2024-08-01"},
    ]
    chosen = select_transcript_periods(rows, years=5, today=pd.Timestamp("2026-12-10").date())
    assert chosen == [{"year": 2024, "quarter": 2, "date": "2024-08-01"}]
    record = normalize_transcript([{"symbol": "AAA", "year": 2024, "quarter": 2, "date": "2024-08-01", "content": "Hello"}], "AAA", 2024, 2)
    assert record["content"] == "Hello"
    existing = pd.DataFrame({"symbol": ["AAA"], "call_date": [pd.Timestamp("2026-11-01")]})
    assert symbols_due(existing, ["AAA", "BBB"], "call_date", 100, today=pd.Timestamp("2026-12-10").date()) == ["BBB"]
    assert symbols_due(existing, ["AAA"], "call_date", 0, today=pd.Timestamp("2026-12-10").date()) == ["AAA"]
