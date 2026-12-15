"""Parquet store helpers. Writes are append-and-dedupe so a run can resume."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def write_table(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def replace_symbols(path: Path, frame: pd.DataFrame, symbols: list[str], symbol_col: str = "symbol") -> pd.DataFrame:
    """Drop stored rows for ``symbols`` and append ``frame``."""
    existing = read_table(path)
    if not existing.empty and symbol_col in existing.columns:
        existing = existing.loc[~existing[symbol_col].isin(symbols)]
    parts = [part for part in (existing, frame) if part is not None and not part.empty]
    combined = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    write_table(path, combined)
    return combined


def upsert(path: Path, frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Replace rows that share ``keys`` and keep the rest."""
    if frame is None or frame.empty:
        return read_table(path)
    existing = read_table(path)
    if existing.empty:
        combined = frame.copy()
    else:
        key_frame = frame[keys].drop_duplicates()
        merged = existing.merge(key_frame.assign(_drop=1), on=keys, how="left")
        kept = merged[merged["_drop"].isna()].drop(columns=["_drop"])
        combined = pd.concat([kept, frame], ignore_index=True)
    combined = combined.drop_duplicates(keys, keep="last")
    write_table(path, combined)
    return combined
