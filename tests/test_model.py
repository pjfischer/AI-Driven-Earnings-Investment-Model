"""Walk-forward training does not leak, and the retrain gate is strict."""

import numpy as np
import pandas as pd

from aim.config import load_config
from aim.features.definitions import MODEL_FEATURES
from aim.models.train import fit_quarterly_models, rank_ic, walk_forward
from aim.monitor.performance import should_promote


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for quarter in range(8):
        call = pd.Timestamp("2022-01-20") + pd.DateOffset(months=3 * quarter)
        for name in range(12):
            signal = float(rng.normal())
            row = {feature: float(rng.normal() * 0.01) for feature in MODEL_FEATURES}
            row["management_sentiment"] = signal
            row["symbol"] = f"S{name:02d}"
            row["call_date"] = call
            row["ex_sector_20"] = signal
            row["ex_sector_60"] = signal
            row["hand_composite"] = signal
            row["sector"] = "Information Technology"
            rows.append(row)
    return pd.DataFrame(rows)


def test_walk_forward_uses_only_earlier_quarters():
    cfg = load_config()
    cfg["labels"]["primary_target"] = "ex_sector_20"
    cfg["model"]["n_estimators"] = 25
    cfg["model"]["min_train_quarters"] = 4
    cfg["model"]["min_test_names"] = 8
    predicted, metrics = walk_forward(_panel(), cfg)
    assert not predicted.empty
    assert (metrics["model"] == "hist_gbdt").all()
    assert rank_ic(predicted["predicted"], predicted["ex_sector_20"]) > 0.3
    assert metrics["rank_ic"].notna().any()
    for quarter, group in predicted.groupby("quarter"):
        assert (pd.to_datetime(group["call_date"]).dt.to_period("Q").astype(str) == quarter).all()


def test_quarterly_models_use_the_calendar_quarter():
    cfg = load_config()
    cfg["labels"]["primary_target"] = "ex_sector_60"
    cfg["model"]["n_estimators"] = 10
    cfg["model"]["min_train_quarters"] = 4
    cfg["model"]["min_test_names"] = 8
    panel = _panel()
    panel["quarter"] = 1
    models, _columns = fit_quarterly_models(panel, cfg)
    assert models
    assert all("Q" in key for key in models)
    assert "1" not in models


def test_promotion_requires_both_rank_ic_and_replay_sharpe():
    incumbent = {"rank_ic": 0.10, "replay_sharpe": 0.80}
    assert should_promote({"rank_ic": 0.20, "replay_sharpe": 0.80}, incumbent)
    assert not should_promote({"rank_ic": 0.20, "replay_sharpe": 0.70}, incumbent)
    assert not should_promote({"rank_ic": 0.05, "replay_sharpe": 1.20}, incumbent)
    assert should_promote({"rank_ic": 0.10, "replay_sharpe": 0.40}, None)
