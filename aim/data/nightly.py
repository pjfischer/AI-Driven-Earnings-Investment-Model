"""Nightly price refresh and new-transcript scoring.

Prices are requested from the last stored day through today. Transcripts that
are already stored are left alone. Only names with a new call are scored.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from aim.data.batch import score_symbols
from aim.data.fmp import FMPPlanError
from aim.data.loader import BENCHMARKS, data_root, select_periods
from aim.data.store import read_table, upsert, write_table
from aim.features.build import rebuild_features
from aim.nlp.llm import LLMConnectionError
from aim.schedule import signal_names

log = logging.getLogger(__name__)


def universe_symbols(cfg) -> list[str]:
    """Eligible names when the screen exists, otherwise the stored constituents."""
    root = data_root(cfg)
    eligible = read_table(root / "universe" / "eligible.parquet")
    if not eligible.empty and "ticker" in eligible.columns:
        return [str(ticker) for ticker in eligible["ticker"].tolist()]
    from aim.data.universe import Universe

    frame = Universe(root / "universe" / "constituents.parquet", list(cfg.data.universe_sources)).load(refresh=False)
    return [str(ticker) for ticker in frame.index]


def price_start(existing: pd.DataFrame, symbol: str, default_start: str, today: date) -> str | None:
    """First day to request. None when today's bar is already stored."""
    if existing is None or existing.empty or "symbol" not in existing.columns or "date" not in existing.columns:
        return default_start
    mine = existing.loc[existing["symbol"].astype(str) == symbol, "date"]
    if mine.empty:
        return default_start
    last = pd.to_datetime(mine).max()
    if last.date() >= today:
        return None
    return last.date().isoformat()


def periods_to_fetch(existing: pd.DataFrame, symbol: str, periods: list[dict]) -> list[tuple[int, int]]:
    """Year and quarter pairs that are not already in the transcript store."""
    have: set[tuple[int, int]] = set()
    if existing is not None and not existing.empty and {"symbol", "year", "quarter"} <= set(existing.columns):
        mine = existing.loc[existing["symbol"].astype(str) == symbol]
        if not mine.empty:
            have = set(zip(mine["year"].astype(int), mine["quarter"].astype(int), strict=False))
    missing = []
    for period in periods:
        key = (int(period["year"]), int(period["quarter"]))
        if key not in have:
            missing.append(key)
    return missing


def refresh_prices(cfg, client, symbols: list[str], today: date) -> dict:
    """Append end-of-day bars from the last stored date through today."""
    root = data_root(cfg)
    path = root / "prices" / "eod.parquet"
    existing = read_table(path)
    default_start = str(cfg.data.start_date)
    end = today.isoformat()
    updated: list[str] = []
    frames = []
    for symbol in symbols:
        start = price_start(existing, symbol, default_start, today)
        if start is None:
            continue
        frame = client.prices(symbol, start, end)
        if frame is None or frame.empty:
            continue
        frames.append(frame)
        updated.append(symbol)
    rows = 0
    if frames:
        incoming = pd.concat(frames, ignore_index=True)
        rows = len(incoming)
        parts = [existing, incoming] if not existing.empty else [incoming]
        combined = pd.concat(parts, ignore_index=True)
        combined["date"] = pd.to_datetime(combined["date"])
        combined = combined.drop_duplicates(["symbol", "date"], keep="last")
        write_table(path, combined)
    log.info("prices refreshed for %d symbols, %d bars", len(updated), rows)
    return {"symbols": updated, "rows": rows}


def fetch_new_transcripts(cfg, client, symbols: list[str], today: date) -> dict:
    """Download transcript periods that are not already stored."""
    root = data_root(cfg)
    raw_path = root / "transcripts" / "raw.parquet"
    years = int(cfg.data.transcript_years)
    existing = read_table(raw_path)
    added: list[dict] = []
    stopped = False
    reason = ""
    for symbol in symbols:
        try:
            periods = select_periods(client, symbol, years, today)
            missing = periods_to_fetch(existing, symbol, periods)
            rows = []
            for year, quarter in missing:
                record = client.transcript(symbol, year, quarter)
                if record:
                    rows.append(record)
        except FMPPlanError as exc:
            stopped = True
            reason = str(exc)
            log.warning("FMP stopped the transcript refresh: %s", exc)
            break
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        frame["call_date"] = pd.to_datetime(frame["call_date"])
        existing = upsert(raw_path, frame, ["symbol", "year", "quarter"])
        added.extend(rows)
        log.info("downloaded %d new transcripts for %s", len(rows), symbol)
    calls = pd.DataFrame(added)
    if not calls.empty and "call_date" in calls.columns:
        calls["call_date"] = pd.to_datetime(calls["call_date"])
    return {"calls": calls, "stopped": stopped, "stop_reason": reason}


def render_nightly_report(today: date, prices: dict, calls: pd.DataFrame, score_note: str, signals: list[str] | None = None) -> str:
    """Markdown report of the symbols that received a new transcript."""
    lines = [
        f"# Nightly update {today.isoformat()}",
        "",
        f"Prices refreshed for {len(prices.get('symbols') or [])} symbols ({int(prices.get('rows') or 0)} bars).",
        "",
        "## Transcripts downloaded",
        "",
    ]
    if calls is None or calls.empty:
        lines.append("No new transcripts.")
    else:
        lines.append("| Symbol | Year | Quarter | Call date |")
        lines.append("|---|---:|---:|---|")
        ordered = calls.sort_values(["symbol", "call_date"] if "call_date" in calls.columns else ["symbol"])
        for row in ordered.itertuples(index=False):
            call_date = pd.Timestamp(getattr(row, "call_date")).date()
            lines.append(f"| {row.symbol} | {int(row.year)} | {int(row.quarter)} | {call_date} |")
    if signals:
        lines.extend(["", "Signals refreshed after the new calls: " + ", ".join(signals) + "."])
    if score_note:
        lines.extend(["", score_note])
    return "\n".join(lines) + "\n"


def run_nightly(cfg, client, today: date | None = None) -> dict:
    """Refresh prices, store new transcripts, score those names, and write the report."""
    today = today or date.today()
    symbols = universe_symbols(cfg)
    price_symbols = list(dict.fromkeys([*symbols, *BENCHMARKS]))
    prices = refresh_prices(cfg, client, price_symbols, today)
    fetched = fetch_new_transcripts(cfg, client, symbols, today)
    calls = fetched["calls"]
    score_note = "No transcripts to score."
    refreshed: list[str] = []
    if calls is not None and not calls.empty:
        names = [str(symbol) for symbol in calls["symbol"].astype(str).unique()]
        try:
            score_symbols(cfg, names)
            rows = rebuild_features(cfg)
            refreshed = signal_names(cfg)
            score_note = f"Scored {len(names)} symbols and refreshed {rows} feature rows."
        except (LLMConnectionError, RuntimeError) as exc:
            score_note = f"Scoring did not finish: {exc}"
            log.warning("%s", score_note)
    if fetched["stopped"]:
        score_note = f"{score_note} FMP stopped the download: {fetched['stop_reason']}"
    text = render_nightly_report(today, prices, calls, score_note, refreshed)
    report = cfg.resolve(cfg.paths.reports_dir) / today.isoformat() / "nightly.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text)
    log.info("wrote %s", report)
    return {
        "report": str(report),
        "prices": len(prices["symbols"]),
        "transcripts": 0 if calls is None or calls.empty else len(calls),
        "symbols": [] if calls is None or calls.empty else sorted(calls["symbol"].astype(str).unique()),
        "stopped": fetched["stopped"],
        "score_note": score_note,
    }
