"""Quarterly challenger. Promotion requires a better held-out rank IC and replay Sharpe."""

from __future__ import annotations

from aim.models.train import fit_production, load_model, save_model
from aim.monitor.performance import should_promote
from aim.portfolio.backtest import run_backtest


def replay_sharpe(panel, prices, cfg) -> float:
    if prices is None or prices.empty or panel is None or panel.empty:
        return float("nan")
    start = panel["call_date"].min()
    end = prices["date"].max() if "date" in prices.columns else panel["call_date"].max()
    result = run_backtest(panel, prices, cfg, start, end, score_col="predicted")
    equity = result["equity"]
    if equity.empty or len(equity) < 2:
        return float("nan")
    from aim.monitor.performance import performance_stats

    stats = performance_stats(equity.set_index("date")["equity"], rf=float(cfg.backtest.rf))
    return float(stats["sharpe"])


def retrain(panel, prices, cfg) -> dict:
    """Fit a challenger on the latest holdout and promote it only when it wins."""
    artifact = fit_production(panel, cfg)
    artifact["metrics"]["replay_sharpe"] = replay_sharpe(
        _with_predictions(panel, artifact),
        prices,
        cfg,
    )
    challenger_path = cfg.resolve(cfg.paths.challenger_file)
    production_path = cfg.resolve(cfg.paths.model_file)
    save_model(challenger_path, artifact)
    incumbent_artifact = load_model(production_path) if production_path.exists() else None
    incumbent = incumbent_artifact["metrics"] if incumbent_artifact and _same_spec(incumbent_artifact, artifact) else None
    promoted = should_promote(artifact["metrics"], incumbent)
    if promoted:
        save_model(production_path, artifact)
        reason = "first model" if incumbent is None else "held-out rank IC and replay Sharpe beat the incumbent"
    else:
        reason = "held-out result did not beat the production model"
    return {"promoted": promoted, "reason": reason, "metrics": artifact["metrics"]}


def _same_spec(incumbent: dict, challenger: dict) -> bool:
    """Rank IC is comparable only when the label and the feature scale match."""
    return incumbent.get("target") == challenger.get("target") and incumbent.get("standardize") == challenger.get("standardize")


def _with_predictions(panel, artifact):
    from aim.models.train import predict_frame

    frame = panel.copy()
    frame["predicted"] = predict_frame(artifact, frame)
    return frame
