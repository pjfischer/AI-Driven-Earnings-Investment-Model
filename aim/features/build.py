"""Rebuild the feature panel from the stored scores, filings, and prices."""

from __future__ import annotations

import pandas as pd

from aim.data.loader import data_root
from aim.data.store import read_table, write_table
from aim.features.panel import build_panel
from aim.labels.returns import attach_labels


def rebuild_features(cfg) -> int:
    """One row per scored call. Returns the number of rows written."""
    root = data_root(cfg)
    eligible = read_table(root / "universe" / "eligible.parquet")
    if eligible.empty or "sector" not in eligible.columns:
        sectors = pd.Series(dtype=object)
    else:
        frame = eligible.set_index("ticker") if "ticker" in eligible.columns else eligible
        sectors = frame["sector"]
    panel = build_panel(
        read_table(root / "nlp" / "scores.parquet"),
        read_table(root / "fundamentals" / "statements.parquet"),
        read_table(root / "fundamentals" / "surprises.parquet"),
        read_table(root / "prices" / "eod.parquet"),
        sectors,
        dict(cfg.composite),
        momentum_days=int(cfg.features.momentum_days),
        vol_window=int(cfg.risk.vol_window),
        new_information_delta=float(cfg.features.new_information_delta),
    )
    panel = attach_labels(
        panel,
        read_table(root / "prices" / "eod.parquet"),
        list(cfg.labels.horizons),
        str(cfg.data.benchmark),
    )
    write_table(root / "features" / "panel.parquet", panel)
    return len(panel)
