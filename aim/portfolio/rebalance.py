"""Weekly rebalance shared by the report and the backtest."""

from __future__ import annotations

import pandas as pd

from aim.portfolio.optimize import allocate, locked_symbols, passes_risk
from aim.portfolio.state import weight_series


def latest_candidates(panel: pd.DataFrame, as_of, score_col: str, max_age_days: int = 120) -> pd.DataFrame:
    frame = panel.copy()
    frame["call_date"] = pd.to_datetime(frame["call_date"])
    as_of = pd.Timestamp(as_of)
    fresh = frame[(frame["call_date"] <= as_of) & (frame["call_date"] >= as_of - pd.Timedelta(days=max_age_days))]
    if fresh.empty:
        return fresh
    return fresh.sort_values("call_date").groupby("symbol", as_index=False).tail(1)


def build_targets(panel: pd.DataFrame, state: dict, as_of, cfg, score_col: str = "predicted") -> dict:
    candidates = latest_candidates(panel, as_of, score_col)
    if score_col not in candidates.columns:
        score_col = "hand_composite"
    kept = []
    hard_exits = set()
    for record in candidates.itertuples(index=False):
        row = record._asdict()
        if passes_risk(row, float(cfg.risk.max_annual_vol), float(cfg.risk.max_leverage), bool(cfg.risk.require_positive_fcf)):
            kept.append(row)
        else:
            hard_exits.add(row["symbol"])
    book = pd.DataFrame(kept) if kept else pd.DataFrame(columns=["symbol"])
    current = weight_series(state)
    locked = locked_symbols(state.get("positions") or [], as_of, int(cfg.rebalance.min_hold_days), hard_exits)
    if book.empty and not locked:
        weights = pd.Series(dtype=float)
    else:
        scores = book.set_index("symbol")[score_col] if not book.empty and score_col in book.columns else pd.Series(dtype=float)
        for symbol in locked:
            if symbol not in scores.index:
                scores.loc[symbol] = 0.0
        sectors = book.set_index("symbol")["sector"] if not book.empty and "sector" in book.columns else pd.Series(dtype=object)
        for symbol in locked:
            if symbol not in sectors.index:
                sectors.loc[symbol] = "Unknown"
        volatility = book.set_index("symbol")["annual_vol"] if not book.empty and "annual_vol" in book.columns else pd.Series(dtype=float)
        weights = allocate(
            scores.astype(float),
            sectors,
            volatility,
            current,
            locked,
            int(cfg.optimizer.min_names),
            int(cfg.optimizer.max_names),
            float(cfg.optimizer.min_weight),
            float(cfg.optimizer.max_weight),
            float(cfg.optimizer.sector_cap),
            float(cfg.optimizer.risk_aversion),
            float(cfg.optimizer.transaction_cost_bps) / 10000.0,
            float(cfg.optimizer.max_one_way_turnover),
            float(cfg.rebalance.min_weight_change),
            int(cfg.optimizer.horizon_days),
            float(cfg.optimizer.min_position),
        )
    trades = _trades(current, weights)
    one_way = 0.5 * float(trades["delta"].abs().sum()) if not trades.empty else 0.0
    nav = float(state.get("nav") or cfg.execution.initial_nav)
    return {
        "as_of": str(pd.Timestamp(as_of).date()),
        "weights": weights,
        "trades": trades,
        "locked": locked,
        "hard_exits": sorted(hard_exits),
        "one_way_turnover": one_way,
        "estimated_cost": one_way * nav * float(cfg.optimizer.transaction_cost_bps) / 10000.0,
        "nav": nav,
    }


def _trades(current: pd.Series, target: pd.Series) -> pd.DataFrame:
    names = sorted(set(current.index) | set(target.index))
    rows = []
    for name in names:
        old = float(current.get(name, 0.0) or 0.0)
        new = float(target.get(name, 0.0) or 0.0)
        if abs(new - old) < 1e-6:
            continue
        side = "buy" if new > old else "sell"
        rows.append({"symbol": name, "current_weight": old, "target_weight": new, "delta": new - old, "side": side})
    return pd.DataFrame(rows, columns=["symbol", "current_weight", "target_weight", "delta", "side"])
