"""Forward returns from the first close after the call, minus the market and the sector."""

from __future__ import annotations

import pandas as pd

from aim.features.pit import first_after


def _closes(prices: pd.DataFrame, symbol: str) -> pd.Series:
    if prices is None or prices.empty:
        return pd.Series(dtype=float)
    group = prices.loc[prices["symbol"] == symbol].copy()
    if group.empty:
        return pd.Series(dtype=float)
    group["date"] = pd.to_datetime(group["date"])
    return group.sort_values("date").drop_duplicates("date").set_index("date")["close"].astype(float)


def holding_return(closes: pd.Series, call_date, horizon: int) -> tuple[float, pd.Timestamp | None]:
    """Return from the first close after ``call_date`` to ``horizon`` sessions later.

    The close on the call date is not an entry price. A same-day transcript cannot
    use that session's close.
    """
    entry = first_after(closes, call_date)
    if entry is None:
        return float("nan"), None
    location = closes.index.get_loc(entry)
    if isinstance(location, slice):
        location = location.start
    exit_at = location + horizon
    if exit_at >= len(closes):
        return float("nan"), pd.Timestamp(entry)
    start = float(closes.iloc[location])
    end = float(closes.iloc[exit_at])
    if start == 0:
        return float("nan"), pd.Timestamp(entry)
    return end / start - 1, pd.Timestamp(entry)


def attach_labels(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    horizons: list[int] | None = None,
    benchmark: str = "SPY",
) -> pd.DataFrame:
    """Add raw, market-excess, and sector-excess forward returns. Does not fit a model."""
    horizons = horizons or [10, 20, 40, 60]
    if panel is None or panel.empty:
        return panel
    out = panel.copy()
    cache: dict[str, pd.Series] = {}

    def series(symbol: str) -> pd.Series:
        if symbol not in cache:
            cache[symbol] = _closes(prices, symbol)
        return cache[symbol]

    for horizon in horizons:
        raw, excess_market, excess_sector, entries = [], [], [], []
        for record in out.itertuples(index=False):
            stock, entry = holding_return(series(record.symbol), record.call_date, horizon)
            market, _ignored = holding_return(series(benchmark), record.call_date, horizon)
            sector_symbol = getattr(record, "sector_etf", None) or benchmark
            sector, _ignored_sector = holding_return(series(sector_symbol), record.call_date, horizon)
            raw.append(stock)
            excess_market.append(stock - market if _ok(stock) and _ok(market) else float("nan"))
            excess_sector.append(stock - sector if _ok(stock) and _ok(sector) else float("nan"))
            entries.append(entry)
        out[f"fwd_{horizon}"] = raw
        out[f"ex_market_{horizon}"] = excess_market
        out[f"ex_sector_{horizon}"] = excess_sector
        if horizon == horizons[0]:
            out["entry_date"] = entries
    return out


def _ok(value) -> bool:
    return value == value and value is not None
