"""Download universe, prices, statements, estimates, and transcripts.

A full universe pass is resumable: a symbol whose newest stored date is inside
``stale_days`` is skipped. The run stops cleanly when FMP refuses further calls.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd

from aim.data.fmp import FMPClient, FMPPlanError, symbols_due
from aim.data.store import read_table, upsert, write_table
from aim.data.universe import (
    SECTOR_ETF,
    Universe,
    dollar_volume_snapshot,
    screen_universe,
)

log = logging.getLogger(__name__)

BENCHMARKS = ("SPY", *sorted(set(SECTOR_ETF.values())))


def data_root(cfg) -> Path:
    return Path(cfg.resolve(cfg.paths.data_dir))


def _limit_symbols(symbols: list[str], explicit: list[str] | None, max_symbols: int) -> list[str]:
    chosen = list(symbols)
    if explicit:
        allow = {symbol.strip().upper() for symbol in explicit if str(symbol).strip()}
        chosen = [symbol for symbol in chosen if symbol in allow]
    if max_symbols and max_symbols > 0:
        chosen = chosen[:max_symbols]
    return chosen


def update_all(
    cfg,
    client: FMPClient,
    symbols: list[str] | None = None,
    max_symbols: int | None = None,
    today: date | None = None,
) -> dict:
    """Refresh constituents, screens, and per-symbol FMP tables.

    ``symbols`` restricts the download. Filters still apply, so a name that
    fails price, dollar volume, or market cap is stored under exclusions and
    is not fetched further.
    """
    root = data_root(cfg)
    sources = list(cfg.data.universe_sources)
    universe = Universe(root / "universe" / "constituents.parquet", sources)
    constituents = universe.load(refresh=True)
    tickers = list(constituents.index)
    explicit = symbols if symbols is not None else list(cfg.data.symbols or [])
    cap = cfg.data.max_symbols if max_symbols is None else max_symbols
    tickers = _limit_symbols(tickers, explicit, int(cap or 0))

    profiles = _profiles(client, tickers)
    prices = _prices(cfg, client, tickers + [item for item in BENCHMARKS if item not in tickers], today)
    snapshot = dollar_volume_snapshot(prices, int(cfg.universe.adv_window))
    if not profiles.empty:
        snapshot = snapshot.merge(profiles[["symbol", "market_cap"]], left_on="ticker", right_on="symbol", how="left")
        if "symbol" in snapshot.columns:
            snapshot = snapshot.drop(columns=["symbol"])
    else:
        snapshot["market_cap"] = pd.NA
    eligible, excluded = screen_universe(
        constituents.loc[constituents.index.intersection(tickers)],
        snapshot,
        float(cfg.universe.min_price),
        float(cfg.universe.min_avg_dollar_volume),
        float(cfg.universe.min_market_cap),
    )
    replace = not explicit
    store_screen(root, eligible, excluded, replace=replace)
    log.info("eligible %d, excluded %d", len(eligible), len(excluded))

    stale = int(cfg.data.fmp.stale_days)
    summary = {
        "eligible": len(eligible),
        "excluded": len(excluded),
        "transcripts": 0,
        "stopped": False,
        "processed": [],
    }
    for symbol in eligible.index:
        try:
            summary["transcripts"] += _symbol_bundle(cfg, client, symbol, stale, today)
        except FMPPlanError as exc:
            summary["stopped"] = True
            summary["stop_reason"] = str(exc)
            log.warning("FMP stopped the refresh: %s", exc)
            break
        summary["processed"].append(symbol)
    return summary


def _profiles(client: FMPClient, tickers: list[str]) -> pd.DataFrame:
    rows = []
    for symbol in tickers:
        try:
            rows.append(client.profile(symbol))
        except FMPPlanError:
            raise
        except Exception as exc:  # one bad profile should not hide a plan error
            log.debug("profile %s failed: %s", symbol, exc)
    if not rows:
        return pd.DataFrame(columns=["symbol", "price", "market_cap", "sector", "avg_volume"])
    return pd.DataFrame(rows)


def _prices(cfg, client: FMPClient, tickers: list[str], today: date | None) -> pd.DataFrame:
    root = data_root(cfg)
    path = root / "prices" / "eod.parquet"
    existing = read_table(path)
    end = (today or date.today()).isoformat()
    start = str(cfg.data.start_date)
    due = symbols_due(existing, tickers, "date", int(cfg.data.fmp.stale_days), today)
    frames = [existing] if not existing.empty else []
    for symbol in due:
        frame = client.prices(symbol, start, end)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.drop_duplicates(["symbol", "date"], keep="last")
    write_table(path, combined)
    return combined


def store_screen(root: Path, eligible: pd.DataFrame, excluded: pd.DataFrame, replace: bool) -> None:
    """Write the screen. A partial symbol list keeps names from earlier batches."""
    eligible_out = eligible.reset_index()
    if not replace:
        touched: set[str] = set()
        if "ticker" in eligible_out.columns:
            touched.update(eligible_out["ticker"].astype(str))
        if not excluded.empty and "ticker" in excluded.columns:
            touched.update(excluded["ticker"].astype(str))
        prior_eligible = read_table(root / "universe" / "eligible.parquet")
        prior_excluded = read_table(root / "universe" / "exclusions.parquet")
        if not prior_eligible.empty and "ticker" in prior_eligible.columns:
            kept = prior_eligible.loc[~prior_eligible["ticker"].astype(str).isin(touched)]
            eligible_out = pd.concat([kept, eligible_out], ignore_index=True)
        if not prior_excluded.empty and "ticker" in prior_excluded.columns:
            kept = prior_excluded.loc[~prior_excluded["ticker"].astype(str).isin(touched)]
            excluded = pd.concat([kept, excluded], ignore_index=True) if not excluded.empty else kept
    write_table(root / "universe" / "eligible.parquet", eligible_out)
    write_table(root / "universe" / "exclusions.parquet", excluded)


def _symbol_bundle(cfg, client: FMPClient, symbol: str, _stale_days: int, today: date | None) -> int:
    root = data_root(cfg)
    years = int(cfg.data.transcript_years)
    dates_path = root / "transcripts" / "dates.parquet"
    raw_path = root / "transcripts" / "raw.parquet"
    existing_raw = read_table(raw_path)
    periods = select_periods(client, symbol, years, today)
    upsert(dates_path, pd.DataFrame([{**item, "symbol": symbol} for item in periods]), ["symbol", "year", "quarter"])
    have = set()
    if not existing_raw.empty and "symbol" in existing_raw.columns:
        mine = existing_raw.loc[existing_raw["symbol"] == symbol]
        if not mine.empty:
            have = set(zip(mine["year"].astype(int), mine["quarter"].astype(int), strict=False))
    rows = []
    for period in periods:
        key = (int(period["year"]), int(period["quarter"]))
        if key in have:
            continue
        record = client.transcript(symbol, key[0], key[1])
        if record:
            rows.append(record)
    added = 0
    if rows:
        frame = pd.DataFrame(rows)
        frame["call_date"] = pd.to_datetime(frame["call_date"])
        upsert(raw_path, frame, ["symbol", "year", "quarter"])
        added = len(rows)

    statements = client.statements(symbol)
    if not statements.empty:
        upsert(root / "fundamentals" / "statements.parquet", statements, ["symbol", "period_end"])
    earnings = client.earnings(symbol)
    if not earnings.empty:
        upsert(root / "fundamentals" / "surprises.parquet", earnings, ["symbol", "date"])
    estimates = client.estimates(symbol)
    if not estimates.empty:
        upsert(root / "fundamentals" / "estimates.parquet", estimates, ["symbol", "period_end"])
    executives = client.executives(symbol)
    if not executives.empty:
        upsert(root / "fundamentals" / "executives.parquet", executives, ["symbol", "name"])
    guidance_path = str(cfg.data.fmp.guidance_path or "")
    if guidance_path:
        guidance = client.guidance(symbol, guidance_path)
        if guidance:
            frame = pd.DataFrame(guidance)
            frame["symbol"] = symbol
            upsert(root / "fundamentals" / "guidance.parquet", frame, ["symbol"])
    return added


def select_periods(client: FMPClient, symbol: str, years: int, today: date | None) -> list[dict]:
    from aim.data.fmp import select_transcript_periods

    return select_transcript_periods(client.transcript_dates(symbol), years, today)
