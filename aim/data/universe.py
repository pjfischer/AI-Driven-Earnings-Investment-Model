"""S&P 500 and Nasdaq 100 constituents, then liquidity and size filters."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_NDX = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
ICB_TO_GICS = {
    "Technology": "Information Technology",
    "Health Care": "Health Care",
    "Financials": "Financials",
    "Consumer Discretionary": "Consumer Discretionary",
    "Consumer Staples": "Consumer Staples",
    "Telecommunications": "Communication Services",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
    "Basic Materials": "Materials",
}
SECTOR_ETF = {
    "Information Technology": "XLK",
    "Health Care": "XLV",
    "Financials": "XLF",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Communication Services": "XLC",
    "Industrials": "XLI",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Materials": "XLB",
    "Unknown": "SPY",
}
_HEADERS = {"User-Agent": "Mozilla/5.0 (ai-driven-investment-model)"}


def normalize_ticker(symbol: str) -> str:
    """Wikipedia uses BRK.B; vendors use BRK-B."""
    return str(symbol).strip().upper().replace(".", "-")


def dedupe_share_classes(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep one listing per company. Class A is preferred."""
    base = (
        frame["name"]
        .astype(str)
        .str.replace(r"\s*\((Class|class)\s+[A-Z]\)\s*", "", regex=True)
        .str.strip()
    )
    is_a = frame["name"].astype(str).str.contains(r"\(Class A\)", regex=True)
    tmp = frame.assign(_base=base, _pref=(~is_a).astype(int))
    if "ticker" not in tmp.columns:
        tmp = tmp.reset_index()
    tmp = tmp.sort_values(["_base", "_pref", "ticker"])
    keep = tmp.drop_duplicates("_base", keep="first")["ticker"]
    indexed = frame.set_index("ticker") if "ticker" in frame.columns else frame
    return indexed.loc[sorted(keep)]


def _read_tables(url: str) -> list[pd.DataFrame]:
    html = requests.get(url, headers=_HEADERS, timeout=30).text
    return pd.read_html(io.StringIO(html))


def _pick_table(tables: list[pd.DataFrame], min_rows: int) -> pd.DataFrame:
    for table in tables:
        columns = [str(column) for column in table.columns]
        if len(table) >= min_rows and any(column in ("Symbol", "Ticker") for column in columns):
            return table
    raise RuntimeError("constituent table not found")


def fetch_sp500() -> pd.DataFrame:
    table = _pick_table(_read_tables(WIKI_SP500), 400)
    return pd.DataFrame(
        {
            "ticker": table["Symbol"].map(normalize_ticker),
            "name": table["Security"],
            "sector": table["GICS Sector"],
            "industry": table.get("GICS Sub-Industry"),
            "source": "sp500",
        }
    )


def fetch_ndx100() -> pd.DataFrame:
    table = _pick_table(_read_tables(WIKI_NDX), 90)
    symbol_col = "Ticker" if "Ticker" in table.columns else "Symbol"
    name_col = "Company" if "Company" in table.columns else table.columns[0]
    sector_col = next(
        (column for column in table.columns if "GICS Sector" in str(column) or "ICB Industry" in str(column)),
        None,
    )
    sector = table[sector_col] if sector_col else pd.Series(np.nan, index=table.index)
    if sector_col and "ICB" in str(sector_col):
        sector = sector.map(lambda value: ICB_TO_GICS.get(str(value).strip(), np.nan))
    return pd.DataFrame(
        {
            "ticker": table[symbol_col].map(normalize_ticker),
            "name": table[name_col],
            "sector": sector,
            "industry": np.nan,
            "source": "ndx100",
        }
    )


def build_constituents(sources: list[str]) -> pd.DataFrame:
    frames = []
    if "sp500" in sources:
        frames.append(fetch_sp500())
    if "ndx100" in sources:
        frames.append(fetch_ndx100())
    if not frames:
        raise ValueError("universe sources are empty")
    frame = pd.concat(frames, ignore_index=True)
    sources_by_ticker = frame.groupby("ticker")["source"].agg(lambda values: "+".join(sorted(set(values))))
    frame = frame.drop_duplicates("ticker")
    frame["source"] = frame["ticker"].map(sources_by_ticker)
    frame["sector"] = frame["sector"].fillna("Unknown")
    return dedupe_share_classes(frame).sort_index()


def exclusion_reason(
    price: float | None,
    dollar_volume: float | None,
    market_cap: float | None,
    min_price: float,
    min_avg_dollar_volume: float,
    min_market_cap: float,
) -> str | None:
    """Return the first failed rule, or None when the name is eligible."""
    if price is None or not np.isfinite(price) or price <= min_price:
        return "below_min_price"
    if dollar_volume is None or not np.isfinite(dollar_volume) or dollar_volume <= min_avg_dollar_volume:
        return "below_min_dollar_volume"
    if market_cap is None or not np.isfinite(market_cap) or market_cap <= min_market_cap:
        return "below_min_market_cap"
    return None


def screen_universe(
    constituents: pd.DataFrame,
    snapshots: pd.DataFrame,
    min_price: float,
    min_avg_dollar_volume: float,
    min_market_cap: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split constituents into eligible names and an auditable exclusion table.

    ``snapshots`` is one row per ticker with ``price``, ``dollar_volume``, and ``market_cap``.
    """
    rows = constituents.reset_index()
    if "ticker" not in rows.columns:
        rows = rows.rename(columns={rows.columns[0]: "ticker"})
    merged = rows.merge(snapshots, on="ticker", how="left")
    reasons = [
        exclusion_reason(
            row.price if "price" in merged.columns else None,
            row.dollar_volume if "dollar_volume" in merged.columns else None,
            row.market_cap if "market_cap" in merged.columns else None,
            min_price,
            min_avg_dollar_volume,
            min_market_cap,
        )
        for row in merged.itertuples(index=False)
    ]
    merged["reason"] = reasons
    eligible = merged[merged["reason"].isna()].drop(columns=["reason"]).set_index("ticker").sort_index()
    excluded = merged[merged["reason"].notna()][
        ["ticker", "reason", "price", "dollar_volume", "market_cap"]
    ].reset_index(drop=True)
    return eligible, excluded


def dollar_volume_snapshot(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    """Last close, trailing average dollar volume, per symbol."""
    if prices.empty:
        return pd.DataFrame(columns=["ticker", "price", "dollar_volume"])
    frame = prices.sort_values("date").copy()
    frame["dollar"] = frame["close"] * frame["volume"]
    rows = []
    for ticker, group in frame.groupby("symbol"):
        tail = group.tail(window)
        rows.append(
            {
                "ticker": ticker,
                "price": float(group["close"].iloc[-1]),
                "dollar_volume": float(tail["dollar"].mean()) if len(tail) else np.nan,
            }
        )
    return pd.DataFrame(rows)


class Universe:
    def __init__(self, path: Path, sources: list[str]):
        self.path = Path(path)
        self.sources = sources
        self._frame: pd.DataFrame | None = None

    def load(self, refresh: bool = False) -> pd.DataFrame:
        if self._frame is not None and not refresh:
            return self._frame
        if self.path.exists() and not refresh:
            self._frame = pd.read_parquet(self.path)
        else:
            self._frame = build_constituents(self.sources)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._frame.to_parquet(self.path)
            log.info("saved %d constituents to %s", len(self._frame), self.path)
        return self._frame

    @property
    def tickers(self) -> list[str]:
        return list(self.load().index)

    def sector_map(self) -> pd.Series:
        return self.load()["sector"]
