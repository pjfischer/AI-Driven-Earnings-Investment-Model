"""Nightly refresh downloads only missing transcripts and reports those symbols."""

from datetime import date

import pandas as pd

from aim.data.nightly import periods_to_fetch, price_start, render_nightly_report


def test_price_refresh_skips_a_symbol_already_updated_today():
    existing = pd.DataFrame({"symbol": ["AAA", "BBB"], "date": [pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-15")]})
    today = date(2026, 12, 16)
    assert price_start(existing, "AAA", "2019-01-01", today) is None
    assert price_start(existing, "BBB", "2019-01-01", today) == "2026-12-15"
    assert price_start(existing, "CCC", "2019-01-01", today) == "2019-01-01"


def test_only_missing_transcript_periods_are_requested():
    existing = pd.DataFrame({"symbol": ["AAA", "AAA"], "year": [2026, 2026], "quarter": [2, 3]})
    periods = [{"year": 2026, "quarter": 2}, {"year": 2026, "quarter": 3}, {"year": 2026, "quarter": 4}]
    assert periods_to_fetch(existing, "AAA", periods) == [(2026, 4)]
    assert periods_to_fetch(existing, "BBB", periods) == [(2026, 2), (2026, 3), (2026, 4)]


def test_nightly_report_lists_the_new_transcripts():
    calls = pd.DataFrame(
        {
            "symbol": ["MSFT", "AAPL"],
            "year": [2026, 2026],
            "quarter": [4, 4],
            "call_date": [pd.Timestamp("2026-10-29"), pd.Timestamp("2026-10-30")],
        }
    )
    text = render_nightly_report(date(2026, 12, 16), {"symbols": ["AAPL", "MSFT", "SPY"], "rows": 3}, calls, "Scored 2 symbols.")
    assert "# Nightly update 2026-12-16" in text
    assert "Prices refreshed for 3 symbols (3 bars)." in text
    assert "| AAPL | 2026 | 4 | 2026-10-30 |" in text
    assert "| MSFT | 2026 | 4 | 2026-10-29 |" in text
    assert "Scored 2 symbols." in text


def test_nightly_report_says_when_nothing_was_downloaded():
    text = render_nightly_report(date(2026, 12, 16), {"symbols": [], "rows": 0}, pd.DataFrame(), "No transcripts to score.")
    assert "No new transcripts." in text
    assert "Prices refreshed for 0 symbols (0 bars)." in text
