"""Walk-forward gradient-boosted trees.

Splits follow the call calendar. A test quarter is never mixed into its training
rows. Features are z-scored within the quarter, and every fold uses the tree model.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingRegressor

from aim.features.composite import cross_section_z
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
        except ImportError as exc:
            raise RuntimeError(
                "LightGBM is not installed. The scheduled retrain uses the histogram gradient-boosted tree. "
                "Install the extra with: uv pip install -e '.[boost]'"
            ) from exc
    return HistGradientBoostingRegressor(
        max_iter=int(cfg.model.n_estimators),
        learning_rate=float(cfg.model.learning_rate),
        max_depth=int(cfg.model.max_depth),
        min_samples_leaf=5,
        random_state=int(cfg.model.random_state),
    )


def _matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    present = [column for column in columns if column in frame.columns]
    values = frame[present].apply(pd.to_numeric, errors="coerce")
    for column in columns:
        if column not in values.columns:
            values[column] = np.nan
    return values[columns]


def _model_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Replace model columns with a within-quarter z-score, clipped at 3 sigma."""
    out = frame.copy()
    if "call_date" in out.columns:
        out["call_date"] = pd.to_datetime(out["call_date"])
    if "quarter" not in out.columns:
        if "call_quarter" in out.columns:
            out["quarter"] = out["call_quarter"].astype(str)
        elif "call_date" in out.columns:
            out["quarter"] = out["call_date"].dt.to_period("Q").astype(str)
    scored = cross_section_z(out, columns, by="quarter")
    for column in columns:
        if column in scored.columns:
            out[column] = scored[column]
    return out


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
    columns = [column for column in MODEL_FEATURES if column in frame.columns]
    frame = _model_frame(frame, columns)
    minimum = int(cfg.model.min_train_quarters)
    minimum_names = int(cfg.model.min_test_names)
    counts = frame.groupby("quarter").size()
    quarters = [quarter for quarter in sorted(frame["quarter"].unique()) if int(counts.get(quarter, 0)) >= minimum_names]
    frame = frame[frame["quarter"].isin(quarters)].copy()
    predictions = []
    metrics = []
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
    """Fit the tree model. Model choice does not switch on a single validation quarter."""
    detail = {"elastic_rank_ic": float("nan"), "boost_rank_ic": float("nan"), "mlp_rank_ic": float("nan"), "transcript_lift": float("nan")}
    predicted = fit_predict(_booster(cfg), train, test, columns, target)
    train_quarters = sorted(train["quarter"].unique())
    if len(train_quarters) >= 2:
        val_quarter = train_quarters[-1]
        fit_rows = train[train["quarter"] < val_quarter]
        val_rows = train[train["quarter"] == val_quarter]
        if len(fit_rows) >= 8 and not val_rows.empty:
            detail["boost_rank_ic"] = rank_ic(
                pd.Series(fit_predict(_booster(cfg), fit_rows, val_rows, columns, target)),
                val_rows[target].reset_index(drop=True),
            )
            detail["transcript_lift"] = _transcript_lift(cfg, fit_rows, val_rows, target)
    return "hist_gbdt", predicted, detail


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
    columns = [column for column in MODEL_FEATURES if column in frame.columns]
    frame = _model_frame(frame, columns)
    quarters = sorted(frame["quarter"].unique())
    if len(quarters) < 2:
        return pd.DataFrame(columns=["feature", "importance"])
    train = frame[frame["quarter"] < quarters[-1]]
    model = _booster(cfg)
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
    columns = [column for column in MODEL_FEATURES if column in frame.columns]
    frame = _model_frame(frame, columns)
    quarters = sorted(frame["quarter"].unique())
    minimum_names = int(cfg.model.min_test_names)
    counts = frame.groupby("quarter").size()
    usable = [quarter for quarter in quarters if int(counts.get(quarter, 0)) >= minimum_names]
    if len(usable) < int(cfg.model.min_train_quarters) + 1:
        raise ValueError("not enough quarters to hold out a test window")
    test_quarter = usable[-1]
    train = frame[frame["quarter"].isin(usable) & (frame["quarter"] < test_quarter)]
    test = frame[frame["quarter"] == test_quarter]
    chosen, predicted, detail = _predict_fold(cfg, train, test, columns, target)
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
    return {
        "model": model,
        "features": columns,
        "target": target,
        "standardize": "quarter_z",
        "metrics": metrics,
        "chosen": chosen,
    }


def fit_quarterly_models(panel: pd.DataFrame, cfg) -> tuple[dict[str, object], list[str]]:
    """Fit one tree per quarter using only earlier quarters.

    The dictionary key is the quarter that tree is allowed to score. A call in
    that quarter is not in the training rows.
    """
    target = str(cfg.labels.primary_target)
    if panel is None or panel.empty or target not in panel.columns:
        return {}, []
    frame = panel.dropna(subset=[target]).copy()
    frame["call_date"] = pd.to_datetime(frame["call_date"])
    columns = [column for column in MODEL_FEATURES if column in frame.columns]
    if not columns or frame.empty:
        return {}, columns
    # The panel's quarter column is the fiscal quarter number. The model splits on the calendar quarter.
    frame["quarter"] = frame["call_date"].dt.to_period("Q").astype(str)
    frame = _model_frame(frame, columns)
    minimum = int(cfg.model.min_train_quarters)
    minimum_names = int(cfg.model.min_test_names)
    counts = frame.groupby("quarter").size()
    quarters = [quarter for quarter in sorted(frame["quarter"].unique()) if int(counts.get(quarter, 0)) >= minimum_names]
    models: dict[str, object] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for index, quarter in enumerate(quarters):
            if index < minimum:
                continue
            train = frame[frame["quarter"] < quarter]
            if len(train) < 8:
                continue
            model = _booster(cfg)
            model.fit(_matrix(train, columns), pd.to_numeric(train[target], errors="coerce"))
            models[quarter] = model
        if len(quarters) > minimum:
            train = frame[frame["quarter"].isin(quarters)]
            if len(train) >= 8:
                model = _booster(cfg)
                model.fit(_matrix(train, columns), pd.to_numeric(train[target], errors="coerce"))
                models[str(pd.Period(quarters[-1], freq="Q") + 1)] = model
    return models, columns


def score_available(model, rows: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Score this cross-section. Z-scores use only the rows passed in."""
    frame = rows.copy()
    frame["asof"] = "asof"
    scored = cross_section_z(frame, columns, by="asof")
    for column in columns:
        if column in scored.columns:
            frame[column] = scored[column]
    return np.asarray(model.predict(_matrix(frame, columns)), dtype=float)


def model_for_date(models: dict[str, object], day) -> object | None:
    """The tree whose training quarter closed before this date."""
    if not models:
        return None
    quarter = str(pd.Timestamp(day).to_period("Q"))
    if quarter in models:
        return models[quarter]
    earlier = [key for key in models if key < quarter]
    if not earlier:
        return None
    return models[max(earlier)]


def save_model(path: Path, artifact: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(artifact, handle)


def load_model(path: Path) -> dict:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def predict_frame(artifact: dict, frame: pd.DataFrame) -> pd.Series:
    columns = list(artifact["features"])
    scored = _model_frame(frame, columns) if artifact.get("standardize") == "quarter_z" else frame
    values = artifact["model"].predict(_matrix(scored, columns))
    return pd.Series(values, index=frame.index, name="predicted")
