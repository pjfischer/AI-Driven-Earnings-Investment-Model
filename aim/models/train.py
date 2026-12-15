"""Walk-forward elastic net and gradient-boosted trees.

Splits follow the call calendar. A test quarter is never mixed into its training
rows. The neural net is fit only when it beats boosting on the last training
quarter by a configured margin.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from aim.features.definitions import (
    FUNDAMENTAL_FEATURES,
    MODEL_FEATURES,
    MOMENTUM_FEATURES,
    REVISION_FEATURES,
    TRANSCRIPT_FEATURES,
)


def rank_ic(predicted: pd.Series, actual: pd.Series) -> float:
    frame = pd.DataFrame({"predicted": predicted, "actual": actual}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 3 or frame["predicted"].nunique() < 2 or frame["actual"].nunique() < 2:
        return float("nan")
    return float(frame["predicted"].corr(frame["actual"], method="spearman"))


def quintile_spread(predicted: pd.Series, actual: pd.Series) -> float:
    frame = pd.DataFrame({"predicted": predicted, "actual": actual}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 5:
        return float("nan")
    try:
        buckets = pd.qcut(frame["predicted"], 5, labels=False, duplicates="drop")
    except ValueError:
        return float("nan")
    if buckets.nunique() < 2:
        return float("nan")
    means = frame.groupby(buckets)["actual"].mean()
    return float(means.iloc[-1] - means.iloc[0])


def _booster(cfg) -> object:
    name = str(cfg.model.booster)
    if name == "lightgbm":
        try:
            import lightgbm as lgb

            return lgb.LGBMRegressor(
                n_estimators=int(cfg.model.n_estimators),
                learning_rate=float(cfg.model.learning_rate),
                max_depth=int(cfg.model.max_depth),
                random_state=int(cfg.model.random_state),
                verbosity=-1,
            )
        except ImportError:
            pass
    return HistGradientBoostingRegressor(
        max_iter=int(cfg.model.n_estimators),
        learning_rate=float(cfg.model.learning_rate),
        max_depth=int(cfg.model.max_depth),
        min_samples_leaf=5,
        random_state=int(cfg.model.random_state),
    )


def _finite_numbers(values):
    return np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)


def _elastic(cfg) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("fill", FunctionTransformer(_finite_numbers)),
            ("scale", StandardScaler()),
            (
                "model",
                ElasticNet(
                    alpha=float(cfg.model.elastic_alpha),
                    l1_ratio=float(cfg.model.elastic_l1_ratio),
                    max_iter=5000,
                    random_state=int(cfg.model.random_state),
                ),
            ),
        ]
    )


def _mlp(cfg) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("fill", FunctionTransformer(_finite_numbers)),
            ("scale", StandardScaler()),
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=(16,),
                    max_iter=200,
                    random_state=int(cfg.model.random_state),
                ),
            ),
        ]
    )


def _matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    present = [column for column in columns if column in frame.columns]
    values = frame[present].apply(pd.to_numeric, errors="coerce")
    for column in columns:
        if column not in values.columns:
            values[column] = np.nan
    return values[columns]


def fit_predict(model, train: pd.DataFrame, test: pd.DataFrame, columns: list[str], target: str) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(_matrix(train, columns), pd.to_numeric(train[target], errors="coerce"))
    return np.asarray(model.predict(_matrix(test, columns)), dtype=float)


def walk_forward(panel: pd.DataFrame, cfg, target: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Expanding-window evaluation. Each test quarter starts after the training rows."""
    target = target or str(cfg.labels.primary_target)
    frame = panel.dropna(subset=[target]).copy()
    frame["call_date"] = pd.to_datetime(frame["call_date"])
    frame["quarter"] = frame["call_date"].dt.to_period("Q").astype(str)
    quarters = sorted(frame["quarter"].unique())
    minimum = int(cfg.model.min_train_quarters)
    predictions = []
    metrics = []
    columns = [column for column in MODEL_FEATURES if column in frame.columns]
    for index, quarter in enumerate(quarters):
        if index < minimum:
            continue
        train = frame[frame["quarter"] < quarter]
        test = frame[frame["quarter"] == quarter]
        if train.empty or test.empty or len(train) < 8:
            continue
        if pd.Timestamp(train["call_date"].max()) >= pd.Timestamp(test["call_date"].min()):
            raise RuntimeError("walk-forward leak: a training call is not before the test quarter")
        chosen, predicted, detail = _predict_fold(cfg, train, test, columns, target)
        block = test[["symbol", "call_date", "quarter", target]].copy()
        block["predicted"] = predicted
        block["model"] = chosen
        predictions.append(block)
        metrics.append(
            {
                "quarter": quarter,
                "model": chosen,
                "n_train": len(train),
                "n_test": len(test),
                "rank_ic": rank_ic(block["predicted"], block[target]),
                "quintile_spread": quintile_spread(block["predicted"], block[target]),
                **detail,
            }
        )
    predicted_frame = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    return predicted_frame, pd.DataFrame(metrics)


def _predict_fold(cfg, train, test, columns, target):
    """Pick elastic net, boosting, or a small net using the last training quarter."""
    train_quarters = sorted(train["quarter"].unique())
    detail = {"elastic_rank_ic": float("nan"), "boost_rank_ic": float("nan"), "mlp_rank_ic": float("nan"), "transcript_lift": float("nan")}
    if len(train_quarters) < 2:
        model = _booster(cfg)
        return "hist_gbdt", fit_predict(model, train, test, columns, target), detail
    val_quarter = train_quarters[-1]
    fit_rows = train[train["quarter"] < val_quarter]
    val_rows = train[train["quarter"] == val_quarter]
    if len(fit_rows) < 8 or val_rows.empty:
        model = _booster(cfg)
        return "hist_gbdt", fit_predict(model, train, test, columns, target), detail
    elastic_val = fit_predict(_elastic(cfg), fit_rows, val_rows, columns, target)
    boost_val = fit_predict(_booster(cfg), fit_rows, val_rows, columns, target)
    detail["elastic_rank_ic"] = rank_ic(pd.Series(elastic_val), val_rows[target].reset_index(drop=True))
    detail["boost_rank_ic"] = rank_ic(pd.Series(boost_val), val_rows[target].reset_index(drop=True))
    chosen = "hist_gbdt"
    best = detail["boost_rank_ic"]
    use_mlp = False
    if _better(detail["elastic_rank_ic"], best):
        chosen = "elastic_net"
        best = detail["elastic_rank_ic"]
    mlp_val = fit_predict(_mlp(cfg), fit_rows, val_rows, columns, target)
    detail["mlp_rank_ic"] = rank_ic(pd.Series(mlp_val), val_rows[target].reset_index(drop=True))
    margin = float(cfg.model.mlp_margin)
    if _better(detail["mlp_rank_ic"], (best if best == best else -1) + margin):
        use_mlp = True
        chosen = "mlp"
    detail["transcript_lift"] = _transcript_lift(cfg, fit_rows, val_rows, target)
    if use_mlp:
        predicted = fit_predict(_mlp(cfg), train, test, columns, target)
    elif chosen == "elastic_net":
        predicted = fit_predict(_elastic(cfg), train, test, columns, target)
    else:
        predicted = fit_predict(_booster(cfg), train, test, columns, target)
    return chosen, predicted, detail


def _better(candidate: float, baseline: float) -> bool:
    if candidate != candidate:
        return False
    if baseline != baseline:
        return True
    return candidate > baseline


def _transcript_lift(cfg, train, test, target) -> float:
    """Rank IC of the full model minus rank IC without transcript features."""
    base_columns = [column for column in FUNDAMENTAL_FEATURES + REVISION_FEATURES + MOMENTUM_FEATURES if column in train.columns]
    full_columns = [column for column in TRANSCRIPT_FEATURES + base_columns if column in train.columns]
    if not base_columns or not any(column in train.columns for column in TRANSCRIPT_FEATURES):
        return float("nan")
    base = fit_predict(_booster(cfg), train, test, base_columns, target)
    full = fit_predict(_booster(cfg), train, test, full_columns, target)
    actual = test[target].reset_index(drop=True)
    full_ic = rank_ic(pd.Series(full), actual)
    base_ic = rank_ic(pd.Series(base), actual)
    if full_ic != full_ic or base_ic != base_ic:
        return float("nan")
    return full_ic - base_ic


def baseline_report(panel: pd.DataFrame, predictions: pd.DataFrame, cfg) -> pd.DataFrame:
    """Compare the trained forecast with momentum, fundamentals, and the hand composite."""
    target = str(cfg.labels.primary_target)
    if predictions.empty:
        return pd.DataFrame()
    merged = predictions.merge(
        panel[["symbol", "call_date", "momentum_126d", "hand_composite", *FUNDAMENTAL_FEATURES]],
        on=["symbol", "call_date"],
        how="left",
        suffixes=("", "_panel"),
    )
    rows = []
    for quarter, group in merged.groupby("quarter"):
        actual = group[target]
        fundamental = group[FUNDAMENTAL_FEATURES].mean(axis=1, skipna=True)
        rows.append(
            {
                "quarter": quarter,
                "model_rank_ic": rank_ic(group["predicted"], actual),
                "momentum_rank_ic": rank_ic(group["momentum_126d"], actual),
                "fundamental_rank_ic": rank_ic(fundamental, actual),
                "hand_composite_rank_ic": rank_ic(group["hand_composite"], actual),
                "model_quintile_spread": quintile_spread(group["predicted"], actual),
            }
        )
    return pd.DataFrame(rows)


def feature_importance(panel: pd.DataFrame, cfg, target: str | None = None) -> pd.DataFrame:
    """Boosting importances on the latest training window, excluding the last quarter."""
    target = target or str(cfg.labels.primary_target)
    frame = panel.dropna(subset=[target]).copy()
    frame["quarter"] = pd.to_datetime(frame["call_date"]).dt.to_period("Q").astype(str)
    quarters = sorted(frame["quarter"].unique())
    if len(quarters) < 2:
        return pd.DataFrame(columns=["feature", "importance"])
    train = frame[frame["quarter"] < quarters[-1]]
    model = _booster(cfg)
    columns = [column for column in MODEL_FEATURES if column in train.columns]
    model.fit(_matrix(train, columns), pd.to_numeric(train[target], errors="coerce"))
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.zeros(len(columns))
    table = pd.DataFrame({"feature": columns, "importance": values}).sort_values("importance", ascending=False)
    return table.reset_index(drop=True)


def fit_production(panel: pd.DataFrame, cfg, target: str | None = None) -> dict:
    """Fit on every quarter except the last one, and score that last quarter."""
    target = target or str(cfg.labels.primary_target)
    frame = panel.dropna(subset=[target]).copy()
    frame["quarter"] = pd.to_datetime(frame["call_date"]).dt.to_period("Q").astype(str)
    quarters = sorted(frame["quarter"].unique())
    if len(quarters) < int(cfg.model.min_train_quarters) + 1:
        raise ValueError("not enough quarters to hold out a test window")
    test_quarter = quarters[-1]
    train = frame[frame["quarter"] < test_quarter]
    test = frame[frame["quarter"] == test_quarter]
    columns = [column for column in MODEL_FEATURES if column in frame.columns]
    chosen, predicted, detail = _predict_fold(cfg, train, test, columns, target)
    if chosen == "mlp":
        model = _mlp(cfg)
    elif chosen == "elastic_net":
        model = _elastic(cfg)
    else:
        model = _booster(cfg)
        chosen = "hist_gbdt"
    model.fit(_matrix(train, columns), pd.to_numeric(train[target], errors="coerce"))
    scored = test[["symbol", "call_date"]].copy()
    scored["predicted"] = model.predict(_matrix(test, columns))
    scored["actual"] = test[target].to_numpy()
    metrics = {
        "quarter": test_quarter,
        "model": chosen,
        "rank_ic": rank_ic(scored["predicted"], scored["actual"]),
        "quintile_spread": quintile_spread(scored["predicted"], scored["actual"]),
        **detail,
    }
    return {"model": model, "features": columns, "target": target, "metrics": metrics, "chosen": chosen}


def save_model(path: Path, artifact: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(artifact, handle)


def load_model(path: Path) -> dict:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def predict_frame(artifact: dict, frame: pd.DataFrame) -> pd.Series:
    values = artifact["model"].predict(_matrix(frame, artifact["features"]))
    return pd.Series(values, index=frame.index, name="predicted")
