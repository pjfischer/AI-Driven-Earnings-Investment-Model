"""Batch selection, screen merges, and the training gate. No network."""

import os

import pandas as pd
import pytest

from aim.config import load_config
from aim.data.batch import (
    BatchLock,
    cached_calls,
    forget_incomplete,
    pending_symbols,
    settle_processed,
    settled_symbols,
    training_ready,
)
from aim.data.loader import store_screen
from aim.data.store import write_table


def test_pending_skips_settled_and_excluded_names():
    tickers = ["AAPL", "MSFT", "NVDA", "XOM"]
    assert pending_symbols(tickers, {"MSFT"}, {"AAPL"}, 2) == ["NVDA", "XOM"]
    assert pending_symbols(tickers, set(), set(), 2) == ["AAPL", "MSFT"]


def test_incomplete_names_leave_the_queue_until_retried(tmp_path):
    write_table(
        tmp_path / "transcripts" / "raw.parquet",
        pd.DataFrame(
            [{"symbol": "AAPL", "year": 2024, "quarter": 1, "content": "hello", "call_date": "2024-02-01"}]
        ),
    )
    groups = settle_processed(tmp_path, ["AAPL", "MSFT"], "v1")
    assert groups["incomplete"] == ["AAPL"]
    assert groups["no_transcript"] == ["MSFT"]
    assert pending_symbols(["AAPL", "MSFT", "NVDA"], set(), settled_symbols(tmp_path), 36) == ["NVDA"]
    assert forget_incomplete(tmp_path) == 1
    assert pending_symbols(["AAPL", "MSFT", "NVDA"], set(), settled_symbols(tmp_path), 36) == ["AAPL", "NVDA"]


def test_screen_merge_keeps_earlier_batches(tmp_path):
    universe = tmp_path / "universe"
    first, excluded = _screen(["AAA"])
    store_screen(tmp_path, first, excluded, replace=False)
    second, excluded = _screen(["BBB"])
    store_screen(tmp_path, second, excluded, replace=False)
    stored = pd.read_parquet(universe / "eligible.parquet")
    assert set(stored["ticker"]) == {"AAA", "BBB"}


def test_training_waits_for_two_thousand_cached_calls(tmp_path):
    cfg = load_config()
    assert cached_calls(tmp_path, "v1") == 0
    assert training_ready(tmp_path, cfg) is False
    folder = tmp_path / "nlp" / "cache" / "v1"
    folder.mkdir(parents=True)
    (folder / "one.json").write_text("{}")
    assert cached_calls(tmp_path, "v1") == 1
    assert training_ready(tmp_path, cfg) is False


def test_a_live_batch_pid_blocks_a_second_process(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "batch.pid").write_text(str(os.getppid()))
    with pytest.raises(RuntimeError, match="already running"):
        BatchLock(tmp_path).acquire()


def _screen(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame({"ticker": tickers, "sector": ["Energy"] * len(tickers)}).set_index("ticker")
    return frame, pd.DataFrame(columns=["ticker", "reason", "price", "dollar_volume", "market_cap"])
