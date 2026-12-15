"""Trade list for the weekly rebalance. Orders are not sent from this module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_recommendations(path: Path, decision: dict) -> str:
    weights: pd.Series = decision["weights"]
    trades: pd.DataFrame = decision["trades"]
    lines = [
        f"# Recommendations {decision['as_of']}",
        "",
        f"Estimated one-way turnover: {decision['one_way_turnover']:.1%}",
        f"Estimated cost: ${decision['estimated_cost']:,.0f}",
        f"Locked by the holding period: {', '.join(decision['locked']) or 'none'}",
        f"Hard risk exits: {', '.join(decision['hard_exits']) or 'none'}",
        "",
        "## Target weights",
        "",
    ]
    if weights.empty:
        lines.append("No eligible names.")
    else:
        for symbol, weight in weights.items():
            lines.append(f"- {symbol}: {weight:.1%}")
    lines.extend(["", "## Trades", ""])
    if trades.empty:
        lines.append("No trades.")
    else:
        for record in trades.itertuples(index=False):
            lines.append(
                f"- {record.side} {record.symbol}: {record.current_weight:.1%} -> {record.target_weight:.1%}"
            )
    lines.append("")
    text = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if not trades.empty:
        trades.to_csv(path.with_name("trades.csv"), index=False)
    return text


def order_intents(decision: dict, prices: dict[str, float], band: float) -> list[dict]:
    """Share counts and limit prices. Buys pay up to the band; sells cross down to the band."""
    nav = float(decision["nav"])
    orders = []
    trades = decision["trades"]
    if trades is None or trades.empty:
        return orders
    for record in trades.itertuples(index=False):
        price = prices.get(record.symbol)
        if not price or price <= 0:
            continue
        target_dollars = record.target_weight * nav
        current_dollars = record.current_weight * nav
        shares = int((target_dollars - current_dollars) / price)
        if shares == 0:
            continue
        action = "BUY" if shares > 0 else "SELL"
        limit = price * (1 + band) if shares > 0 else price * (1 - band)
        orders.append(
            {
                "symbol": record.symbol,
                "action": action,
                "quantity": abs(shares),
                "limit_price": round(limit, 2),
                "reference_price": price,
            }
        )
    return orders
