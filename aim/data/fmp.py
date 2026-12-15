"""Financial Modeling Prep client for the Ultimate plan.

The key is read from ``FMP_API_KEY`` or from ``.env``. It is never written to
config or logs. Requests are paced and stop when the plan refuses every
further call. A single missing symbol does not stop the run.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from aim.config import PROJECT_ROOT
from aim.data.env import fmp_api_key

log = logging.getLogger(__name__)

DEFAULT_BASE = "https://financialmodelingprep.com/stable"

INCOME_FIELDS = {
    "revenue": "revenue",
    "operating_income": "operatingIncome",
    "net_income": "netIncome",
    "eps_diluted": "epsDiluted",
}
BALANCE_FIELDS = {
    "equity": "totalStockholdersEquity",
    "total_debt": "totalDebt",
}
CASH_FIELDS = {
    "fcf": "freeCashFlow",
    "operating_cash_flow": "operatingCashFlow",
}


class FMPPlanError(RuntimeError):
    """The plan refused a request in a way that applies to every symbol."""


class FMPSymbolError(FMPPlanError):
    """This symbol is outside the plan. Other symbols can continue."""


class _Pace:
    def __init__(self, min_interval_s: float):
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.perf_counter()
            delay = self._next - now
            if delay > 0:
                time.sleep(delay)
                now = time.perf_counter()
            self._next = now + self.min_interval_s


def redact(text: str, api_key: str) -> str:
    if api_key:
        return text.replace(api_key, "***")
    return text


def hard_limit_message(message: str) -> bool:
    text = message.lower()
    return "limit reach" in text or "too many requests" in text


def symbols_due(
    existing: pd.DataFrame | None,
    symbols: list[str],
    date_col: str,
    stale_days: int,
    today: date | None = None,
) -> list[str]:
    """Symbols with no stored date, or whose newest date is older than ``stale_days``."""
    if existing is None or existing.empty or date_col not in existing.columns or "symbol" not in existing.columns:
        return list(symbols)
    have = existing.dropna(subset=[date_col])
    if have.empty:
        return list(symbols)
    latest = have.groupby("symbol")[date_col].max()
    cutoff = pd.Timestamp(today or date.today()).normalize() - pd.Timedelta(days=stale_days)
    current = set(latest[latest >= cutoff].index)
    return [symbol for symbol in symbols if symbol not in current]


def select_transcript_periods(rows: list[dict], years: int, today: date | None = None) -> list[dict]:
    """Keep fiscal periods inside the trailing ``years`` window."""
    anchor = today or date.today()
    first_year = anchor.year - years
    chosen = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        year = row.get("fiscalYear", row.get("year"))
        quarter = row.get("quarter")
        if year is None or quarter is None:
            continue
        try:
            year_i = int(year)
            quarter_i = int(quarter)
        except (TypeError, ValueError):
            continue
        if year_i >= first_year and quarter_i in (1, 2, 3, 4):
            chosen.append(
                {
                    "year": year_i,
                    "quarter": quarter_i,
                    "date": row.get("date"),
                }
            )
    return chosen


def statements_frame(income: list, balance: list, cash: list, ticker: str) -> pd.DataFrame:
    """One row per period end. Availability is the filing date, not the period end."""
    by_date: dict[str, dict] = {}

    def take(rows: list, fields: dict[str, str], with_filed: bool) -> None:
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            period = row.get("date")
            if not period:
                continue
            record = by_date.setdefault(str(period)[:10], {})
            for dest, source in fields.items():
                if row.get(source) is not None:
                    record[dest] = row.get(source)
            if with_filed and not record.get("filed"):
                filed = row.get("filingDate") or str(row.get("acceptedDate") or "")[:10]
                if filed:
                    record["filed"] = filed

    take(income, INCOME_FIELDS, with_filed=True)
    take(balance, BALANCE_FIELDS, with_filed=True)
    take(cash, CASH_FIELDS, with_filed=True)
    if not by_date:
        return pd.DataFrame()
    frame = pd.DataFrame([{"period_end": period, **record} for period, record in by_date.items()])
    frame.insert(0, "symbol", ticker)
    frame["period_end"] = pd.to_datetime(frame["period_end"])
    if "filed" in frame.columns:
        frame["filed"] = pd.to_datetime(frame["filed"], errors="coerce")
    value_cols = [column for column in frame.columns if column not in ("symbol", "period_end", "filed")]
    frame[value_cols] = frame[value_cols].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=["period_end"])
    frame = frame.dropna(subset=value_cols, how="all")
    return frame.sort_values("period_end").reset_index(drop=True)


def normalize_transcript(payload, symbol: str, year: int, quarter: int) -> dict | None:
    row = payload[0] if isinstance(payload, list) and payload else payload
    if not isinstance(row, dict):
        return None
    content = row.get("content") or ""
    if not str(content).strip():
        return None
    call_date = row.get("date")
    return {
        "symbol": symbol,
        "year": int(row.get("year") or year),
        "quarter": int(row.get("quarter") or quarter),
        "call_date": str(call_date)[:10] if call_date else None,
        "content": str(content),
    }


def normalize_prices(payload, symbol: str) -> pd.DataFrame:
    if isinstance(payload, dict):
        rows = payload.get("historical") or payload.get("data") or []
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    records = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("date"):
            continue
        records.append(
            {
                "symbol": row.get("symbol") or symbol,
                "date": str(row["date"])[:10],
                "open": row.get("open"),
                "high": row.get("high"),
                "low": row.get("low"),
                "close": row.get("close", row.get("adjClose")),
                "volume": row.get("volume"),
            }
        )
    if not records:
        return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    frame = pd.DataFrame(records)
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)


def normalize_earnings(payload, symbol: str) -> pd.DataFrame:
    rows = payload if isinstance(payload, list) else []
    records = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("date"):
            continue
        records.append(
            {
                "symbol": symbol,
                "date": str(row["date"])[:10],
                "eps_actual": row.get("epsActual"),
                "eps_estimated": row.get("epsEstimated"),
                "revenue_actual": row.get("revenueActual"),
                "revenue_estimated": row.get("revenueEstimated"),
            }
        )
    if not records:
        return pd.DataFrame(
            columns=["symbol", "date", "eps_actual", "eps_estimated", "revenue_actual", "revenue_estimated"]
        )
    frame = pd.DataFrame(records)
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("eps_actual", "eps_estimated", "revenue_actual", "revenue_estimated"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("date").reset_index(drop=True)


def normalize_estimates(payload, symbol: str) -> pd.DataFrame:
    """Keep a publish date only when the payload actually carries one.

    FMP's period ``date`` is the fiscal date being estimated. Using it as a
    publication time would look ahead, so those rows are stored with
    ``published`` empty and ``asof_safe`` false.
    """
    rows = payload if isinstance(payload, list) else []
    records = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        published = row.get("publishedDate") or row.get("lastUpdated")
        records.append(
            {
                "symbol": symbol,
                "period_end": str(row.get("date") or "")[:10] or None,
                "published": str(published)[:10] if published else None,
                "eps_avg": row.get("estimatedEpsAvg", row.get("epsAvg")),
                "revenue_avg": row.get("estimatedRevenueAvg", row.get("revenueAvg")),
                "asof_safe": bool(published),
            }
        )
    if not records:
        return pd.DataFrame(columns=["symbol", "period_end", "published", "eps_avg", "revenue_avg", "asof_safe"])
    frame = pd.DataFrame(records)
    frame["period_end"] = pd.to_datetime(frame["period_end"], errors="coerce")
    frame["published"] = pd.to_datetime(frame["published"], errors="coerce")
    frame["eps_avg"] = pd.to_numeric(frame["eps_avg"], errors="coerce")
    frame["revenue_avg"] = pd.to_numeric(frame["revenue_avg"], errors="coerce")
    return frame


def normalize_executives(payload, symbol: str) -> pd.DataFrame:
    rows = payload if isinstance(payload, list) else []
    records = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("name") or row.get("executive")
        title = row.get("title") or row.get("titleSince") or ""
        if not name:
            continue
        records.append({"symbol": symbol, "name": str(name), "title": str(title)})
    if not records:
        return pd.DataFrame(columns=["symbol", "name", "title"])
    return pd.DataFrame(records)


def normalize_profile(payload, symbol: str) -> dict:
    row = payload[0] if isinstance(payload, list) and payload else payload
    if not isinstance(row, dict):
        return {"symbol": symbol, "price": None, "market_cap": None, "sector": None, "avg_volume": None}
    return {
        "symbol": symbol,
        "price": _num(row.get("price")),
        "market_cap": _num(row.get("marketCap", row.get("mktCap"))),
        "sector": row.get("sector"),
        "avg_volume": _num(row.get("averageVolume", row.get("volAvg"))),
    }


def executive_roles(frame: pd.DataFrame) -> dict[str, str]:
    """Map a last name to ``ceo`` or ``cfo``. Later rows do not overwrite a match."""
    roles: dict[str, str] = {}
    if frame is None or frame.empty:
        return roles
    for row in frame.itertuples(index=False):
        title = str(getattr(row, "title", "")).lower()
        name = str(getattr(row, "name", "")).strip()
        if not name:
            continue
        last = name.split()[-1].lower()
        if "chief executive" in title or title.strip() in {"ceo", "chief executive officer"}:
            roles.setdefault(last, "ceo")
        elif "chief financial" in title or title.strip() in {"cfo", "chief financial officer"}:
            roles.setdefault(last, "cfo")
    return roles


def _num(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


class FMPClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE,
        statement_limit: int = 40,
        min_interval_s: float = 0.08,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.statement_limit = statement_limit
        self.session = requests.Session()
        self.pace = _Pace(min_interval_s)
        self.stopped = threading.Event()
        self.skipped: list[str] = []

    @classmethod
    def from_config(cls, cfg, env_path: Path | None = None) -> FMPClient:
        key = fmp_api_key(env_path or (PROJECT_ROOT / ".env"))
        if not key:
            raise FMPPlanError("FMP_API_KEY is not set. Add it to .env in the project root.")
        fmp = cfg.fmp if hasattr(cfg, "fmp") else cfg.get_path("data.fmp")
        return cls(
            api_key=key,
            base_url=fmp.get("base_url", DEFAULT_BASE) if isinstance(fmp, dict) else DEFAULT_BASE,
            statement_limit=int(fmp.get("statement_limit", 40)) if isinstance(fmp, dict) else 40,
            min_interval_s=float(fmp.get("min_interval_s", 0.08)) if isinstance(fmp, dict) else 0.08,
        )

    def transcript_dates(self, symbol: str) -> list:
        return self._list("earning-call-transcript-dates", {"symbol": symbol})

    def transcript(self, symbol: str, year: int, quarter: int) -> dict | None:
        payload = self._get("earning-call-transcript", {"symbol": symbol, "year": year, "quarter": quarter})
        return normalize_transcript(payload, symbol, year, quarter)

    def statements(self, symbol: str) -> pd.DataFrame:
        try:
            income = self._list("income-statement", {"symbol": symbol, "period": "quarter", "limit": self.statement_limit})
            balance = self._list(
                "balance-sheet-statement",
                {"symbol": symbol, "period": "quarter", "limit": self.statement_limit},
            )
            cash = self._list(
                "cash-flow-statement",
                {"symbol": symbol, "period": "quarter", "limit": self.statement_limit},
            )
        except FMPSymbolError:
            if symbol not in self.skipped:
                self.skipped.append(symbol)
            return pd.DataFrame()
        return statements_frame(income, balance, cash, symbol)

    def earnings(self, symbol: str) -> pd.DataFrame:
        return normalize_earnings(self._list("earnings", {"symbol": symbol, "limit": self.statement_limit}), symbol)

    def estimates(self, symbol: str) -> pd.DataFrame:
        return normalize_estimates(
            self._list("analyst-estimates", {"symbol": symbol, "period": "quarter", "limit": self.statement_limit}),
            symbol,
        )

    def prices(self, symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
        params = {"symbol": symbol, "from": start}
        if end:
            params["to"] = end
        return normalize_prices(self._get("historical-price-eod/full", params), symbol)

    def executives(self, symbol: str) -> pd.DataFrame:
        return normalize_executives(self._list("key-executives", {"symbol": symbol}), symbol)

    def profile(self, symbol: str) -> dict:
        return normalize_profile(self._get("profile", {"symbol": symbol}), symbol)

    def guidance(self, symbol: str, path: str) -> list:
        if not path:
            return []
        payload = self._get(path.lstrip("/"), {"symbol": symbol})
        return payload if isinstance(payload, list) else []

    def _list(self, path: str, params: dict) -> list:
        payload = self._get(path, params)
        return payload if isinstance(payload, list) else []

    def _get(self, path: str, params: dict):
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_error: Exception | None = None
        for attempt in range(4):
            if self.stopped.is_set():
                return []
            self.pace.wait()
            try:
                response = self.session.get(url, params={**params, "apikey": self.api_key}, timeout=45)
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(0.5 * (attempt + 1))
                continue
            if response.status_code == 429 or response.status_code >= 500:
                message = redact(response.text[:300], self.api_key)
                if hard_limit_message(message):
                    self.stopped.set()
                    raise FMPPlanError(f"HTTP {response.status_code}: {message}")
                last_error = FMPPlanError(f"HTTP {response.status_code}: {message}")
                time.sleep(1.0 * (attempt + 1))
                continue
            if response.status_code in (402, 403):
                message = redact(response.text[:300], self.api_key)
                if "symbol" in message.lower():
                    raise FMPSymbolError(f"HTTP {response.status_code}: {message}")
                self.stopped.set()
                raise FMPPlanError(f"HTTP {response.status_code}: {message}")
            if response.status_code == 404:
                return []
            try:
                payload = response.json()
            except ValueError as exc:
                last_error = exc
                continue
            if isinstance(payload, dict):
                message = str(payload.get("Error Message") or payload.get("message") or payload.get("error") or "")
                if message:
                    clean = redact(message, self.api_key)
                    lowered = clean.lower()
                    if "limit" in lowered or "upgrade" in lowered or "restricted" in lowered:
                        self.stopped.set()
                        raise FMPPlanError(clean)
                    log.debug("FMP %s: %s", params.get("symbol"), clean)
                    return []
            return payload
        if last_error:
            log.debug("FMP request failed: %s", redact(str(last_error), self.api_key))
        return []
