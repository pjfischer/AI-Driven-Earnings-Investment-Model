"""Persisted book. Execution updates shares; the rebalance writes targets only."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def empty_state(nav: float, as_of=None) -> dict:
    return {
        "as_of": None if as_of is None else str(pd.Timestamp(as_of).date()),
        "nav": float(nav),
        "positions": [],
    }


def load_state(path: Path, nav: float) -> dict:
    if not path.exists():
        return empty_state(nav)
    return json.loads(path.read_text())


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2))


def weight_series(state: dict) -> pd.Series:
    positions = state.get("positions") or []
    if not positions:
        return pd.Series(dtype=float)
    return pd.Series({item["symbol"]: float(item.get("weight", 0.0)) for item in positions})
