"""Portfolio and prediction diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from aim.features.definitions import TRANSCRIPT_FEATURES
from aim.models.train import quintile_spread, rank_ic


def performance_stats(
    equity: pd.Series,
    benchmark: pd.Series | None = None,
    turnover: float = 0.0,
    cost: float = 0.0,
    rf: float = 0.02,
) -> dict:
    """CAGR, volatility, drawdown, and Sharpe from an equity curve indexed by date."""
    series = equity.dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "volatility": float("nan"), "max_drawdown": float("nan"), "sharpe": float("nan"), "turnover": turnover, "cost": cost}
    returns = series.pct_change().dropna()
    years = max(len(returns) / 252.0, 1 / 252)
    cagr = (float(series.iloc[-1]) / float(series.iloc[0])) ** (1 / years) - 1
    volatility = float(returns.std(ddof=0) * math.sqrt(252))
    sharpe = ((float(returns.mean()) * 252) - rf) / volatility if volatility else float("nan")
    drawdown = float((series / series.cummax() - 1).min())
    relative = float("nan")
    if benchmark is not None and len(benchmark.dropna()) >= 2:
        bench = benchmark.dropna().astype(float)
        bench_cagr = (float(bench.iloc[-1]) / float(bench.iloc[0])) ** (1 / max(len(bench.pct_change().dropna()) / 252.0, 1 / 252)) - 1
        relative = cagr - bench_cagr
    return {
        "cagr": cagr,
        "volatility": volatility,
        "max_drawdown": drawdown,
        "sharpe": sharpe,
        "excess_cagr_vs_benchmark": relative,
        "turnover": turnover,
        "cost": cost,
    }


def prediction_quality(predicted: pd.Series, actual: pd.Series) -> dict:
    return {"rank_ic": rank_ic(predicted, actual), "quintile_spread": quintile_spread(predicted, actual)}


def feature_effectiveness(panel: pd.DataFrame, target: str = "ex_sector_20") -> pd.DataFrame:
    """Correlation of each transcript feature with the target, overall and by sector.

    Also compares the absolute correlation of the sentiment change with the
    absolute correlation of the sentiment level.
    """
    rows = []
    groups = [("all", panel)]
    if "sector" in panel.columns:
        for sector, group in panel.groupby("sector"):
            groups.append((str(sector), group))
    for label, group in groups:
        actual = pd.to_numeric(group[target], errors="coerce") if target in group.columns else pd.Series(dtype=float)
        for feature in TRANSCRIPT_FEATURES:
            if feature not in group.columns:
                continue
            values = pd.to_numeric(group[feature], errors="coerce")
            aligned = pd.DataFrame({"feature": values, "target": actual}).dropna()
            corr = float(aligned["feature"].corr(aligned["target"])) if len(aligned) >= 5 else float("nan")
            rows.append({"sector": label, "feature": feature, "correlation": corr, "n": len(aligned)})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    level = _corr(panel, "management_sentiment", target)
    change = _corr(panel, "sentiment_change", target)
    table.attrs["sentiment_level_corr"] = level
    table.attrs["sentiment_change_corr"] = change
    table.attrs["change_beats_level"] = bool(
        change == change and level == level and abs(change) > abs(level)
    )
    return table


def _corr(frame: pd.DataFrame, feature: str, target: str) -> float:
    if feature not in frame.columns or target not in frame.columns:
        return float("nan")
    aligned = pd.DataFrame(
        {
            "feature": pd.to_numeric(frame[feature], errors="coerce"),
            "target": pd.to_numeric(frame[target], errors="coerce"),
        }
    ).dropna()
    if len(aligned) < 5:
        return float("nan")
    return float(aligned["feature"].corr(aligned["target"]))


def should_promote(challenger: dict, incumbent: dict | None) -> bool:
    """Replace the production model only when rank quality and the replay both improve.

    The first model is promoted when there is no incumbent. A later model must
    beat the incumbent's rank IC and match or beat its replay Sharpe.
    """
    if incumbent is None:
        return True
    challenger_ic = challenger.get("rank_ic")
    incumbent_ic = incumbent.get("rank_ic")
    challenger_sharpe = challenger.get("replay_sharpe")
    incumbent_sharpe = incumbent.get("replay_sharpe")
    if not _finite(challenger_ic) or not _finite(incumbent_ic):
        return False
    if not _finite(challenger_sharpe) or not _finite(incumbent_sharpe):
        return False
    return float(challenger_ic) > float(incumbent_ic) and float(challenger_sharpe) >= float(incumbent_sharpe)


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value)) and not (isinstance(value, float) and np.isnan(value))
    except (TypeError, ValueError):
        return False


def write_report(path, stats: dict, quality: dict, effectiveness: pd.DataFrame, gate: dict | None = None) -> str:
    lines = [
        "# Performance",
        "",
        f"- CAGR: {_fmt(stats.get('cagr'))}",
        f"- Volatility: {_fmt(stats.get('volatility'))}",
        f"- Max drawdown: {_fmt(stats.get('max_drawdown'))}",
        f"- Sharpe: {_num(stats.get('sharpe'))}",
        f"- Excess CAGR vs benchmark: {_fmt(stats.get('excess_cagr_vs_benchmark'))}",
        f"- Turnover: {_num(stats.get('turnover'))}",
        f"- Cost: {_num(stats.get('cost'))}",
        "",
        "# Predictions",
        "",
        f"- Rank IC: {_num(quality.get('rank_ic'))}",
        f"- Quintile spread: {_num(quality.get('quintile_spread'))}",
        "",
        "# Transcript features",
        "",
    ]
    if effectiveness is None or effectiveness.empty:
        lines.append("No feature correlations yet.")
    else:
        overall = effectiveness[effectiveness["sector"] == "all"].sort_values("correlation", key=lambda s: s.abs(), ascending=False)
        for record in overall.head(10).itertuples(index=False):
            lines.append(f"- {record.feature}: {_num(record.correlation)} (n={record.n})")
        change = effectiveness.attrs.get("sentiment_change_corr")
        level = effectiveness.attrs.get("sentiment_level_corr")
        lines.extend(
            [
                "",
                f"Sentiment change correlation {_num(change)}; sentiment level correlation {_num(level)}.",
            ]
        )
    if gate:
        lines.extend(["", "# Retrain gate", "", f"- Promoted: {gate.get('promoted')}", f"- Reason: {gate.get('reason')}"])
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def _fmt(value) -> str:
    if not _finite(value):
        return "n/a"
    return f"{float(value):.1%}"


def _num(value) -> str:
    if not _finite(value):
        return "n/a"
    return f"{float(value):.3f}"
