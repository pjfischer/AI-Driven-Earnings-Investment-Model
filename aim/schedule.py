"""Operating cadence. Retraining and rebalancing are different jobs.

Earnings calls are processed as they arrive. The five call signals are refreshed
for those names. Predictions and the portfolio are produced once a month from
the model already in production. The histogram gradient-boosted tree is fit
once a quarter and does not place trades. Performance is marked every day.
"""

from __future__ import annotations

SIGNAL_NAMES = ("sentiment", "guidance", "fundamentals", "revisions", "valuation")


def signal_names(cfg) -> list[str]:
    schedule = cfg.get("schedule") if isinstance(cfg, dict) else None
    configured = list(schedule.get("signals") or []) if isinstance(schedule, dict) else []
    return [str(name) for name in configured] or list(SIGNAL_NAMES)


def retrain_booster(cfg) -> str:
    if isinstance(cfg, dict) and isinstance(cfg.get("schedule"), dict):
        name = cfg["schedule"].get("retrain_booster")
        if name:
            return str(name)
    return "hist_gbdt"


def run_monthly(predict, rebalance) -> dict:
    """Predictions, then target weights. The model is not fit."""
    predicted = predict()
    report = rebalance()
    return {"trained": False, "predicted": predicted, "rebalance": report}


def run_quarterly(cfg, train) -> dict:
    """Fit the quarterly model. The portfolio is left unchanged."""
    cfg["model"]["booster"] = retrain_booster(cfg)
    result = train()
    return {"retrained": True, "rebalanced": False, "booster": str(cfg["model"]["booster"]), "result": result}
