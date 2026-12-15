"""Point-in-time slices. A row is usable only on or after its publication timestamp."""

from __future__ import annotations

import pandas as pd


def available(frame: pd.DataFrame, symbol: str, asof, date_col: str, symbol_col: str = "symbol") -> pd.DataFrame:
    """Rows for ``symbol`` whose ``date_col`` is on or before ``asof``."""
    if frame is None or frame.empty or date_col not in frame.columns:
        return pd.DataFrame(columns=[] if frame is None else frame.columns)
    dates = pd.to_datetime(frame[date_col])
    mask = (frame[symbol_col] == symbol) & (dates <= pd.Timestamp(asof))
    return frame.loc[mask].sort_values(date_col)


def last_on_or_before(series: pd.Series, asof) -> pd.Timestamp | None:
    """Last index value on or before ``asof``. ``series`` is indexed by date."""
    if series is None or series.empty:
        return None
    index = pd.to_datetime(series.index)
    eligible = index[index <= pd.Timestamp(asof)]
    if len(eligible) == 0:
        return None
    return pd.Timestamp(eligible.max())


def first_after(series: pd.Series, asof) -> pd.Timestamp | None:
    """First index value strictly after ``asof``."""
    if series is None or series.empty:
        return None
    index = pd.to_datetime(series.index)
    eligible = index[index > pd.Timestamp(asof)]
    if len(eligible) == 0:
        return None
    return pd.Timestamp(eligible.min())
