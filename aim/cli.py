"""Command line for the earnings-call model."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import typer

from aim.config import load_config
from aim.data.batch import cached_calls, min_cached_calls, prompt_version, run_batches, training_ready
from aim.data.env import env_value
from aim.data.fmp import FMPClient, FMPPlanError
from aim.data.loader import data_root, update_all
from aim.data.nightly import run_nightly
from aim.nlp.llm import LLMConnectionError
from aim.data.store import read_table, write_table
from aim.execution.ibkr import ExecutionError, execute_orders, reconcile
from aim.execution.recommendations import order_intents, write_recommendations
from aim.features.build import rebuild_features
from aim.models.train import (
    baseline_report,
    feature_importance,
    fit_production,
    fit_quarterly_models,
    load_model,
    predict_frame,
    save_model,
    walk_forward,
)
from aim.monitor.daily import record_daily, save_targets
from aim.monitor.mail import send_daily_report
from aim.monitor.performance import (
    feature_effectiveness,
    performance_stats,
    prediction_quality,
    write_report,
)
from aim.monitor.retrain import retrain
from aim.nlp.llm import LLMClient
from aim.nlp.schema import PROMPT_VERSION
from aim.nlp.score import score_calls
from aim.nlp.segment import parse_frame
from aim.nlp.sentiment import FinBERTScorer
from aim.portfolio.backtest import run_backtest
from aim.portfolio.rebalance import build_targets
from aim.schedule import run_monthly, run_quarterly
from aim.portfolio.state import load_state, save_state

app = typer.Typer(add_completion=False, help="Earnings-call investment model")


def _config(path: Path | None):
    return load_config(path)


def _panel_with_scores(root: Path) -> pd.DataFrame:
    panel = read_table(root / "features" / "panel.parquet")
    latest = read_table(root / "features" / "latest_predictions.parquet")
    if latest.empty or panel.empty:
        return panel if "predicted" in panel.columns or latest.empty else latest
    columns = ["symbol", "call_date", "predicted"]
    extra = latest[[column for column in columns if column in latest.columns]]
    merged = panel.drop(columns=["predicted"], errors="ignore").merge(extra, on=["symbol", "call_date"], how="left")
    return merged


@app.command("update-data")
def update_data(
    config: Path | None = typer.Option(None, "--config"),
    symbols: str = typer.Option("", help="Comma-separated tickers. Empty uses the config list or the full universe."),
    max_symbols: int = typer.Option(-1, help="Cap the download. -1 uses the config value."),
) -> None:
    """Download constituents, prices, statements, estimates, and transcripts."""
    cfg = _config(config)
    try:
        client = FMPClient.from_config(cfg)
    except FMPPlanError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    explicit = [item.strip().upper() for item in symbols.split(",") if item.strip()] or None
    cap = None if max_symbols < 0 else max_symbols
    summary = update_all(cfg, client, symbols=explicit, max_symbols=cap)
    typer.echo(json.dumps(summary))


@app.command()
def parse(config: Path | None = typer.Option(None, "--config")) -> None:
    """Split transcripts into speakers and prepared remarks versus Q&A."""
    cfg = _config(config)
    root = data_root(cfg)
    transcripts = read_table(root / "transcripts" / "raw.parquet")
    executives = read_table(root / "fundamentals" / "executives.parquet")
    segments = parse_frame(transcripts, executives)
    write_table(root / "nlp" / "segments.parquet", segments)
    typer.echo(f"wrote {len(segments)} turns")


@app.command()
def score(config: Path | None = typer.Option(None, "--config")) -> None:
    """Score turns with FinBERT and the local instruction model."""
    cfg = _config(config)
    root = data_root(cfg)
    segments = read_table(root / "nlp" / "segments.parquet")
    transcripts = read_table(root / "transcripts" / "raw.parquet")
    client = LLMClient(
        base_url=env_value("LLM_BASE_URL", str(cfg.nlp.base_url)),
        model=env_value("LLM_MODEL", str(cfg.nlp.model)),
        cache_dir=root / "nlp" / "cache",
        prompt_version=str(cfg.nlp.prompt_version or PROMPT_VERSION),
        timeout_s=float(cfg.nlp.timeout_s),
    )
    existing = read_table(root / "nlp" / "scores.parquet")
    frame = score_calls(
        segments,
        FinBERTScorer().score,
        client,
        transcripts,
        max_chars=int(cfg.nlp.max_chars),
        existing=existing,
    )
    write_table(root / "nlp" / "scores.parquet", frame)
    typer.echo(f"scored {len(frame)} calls")


@app.command()
def nightly(config: Path | None = typer.Option(None, "--config")) -> None:
    """Refresh prices, download new transcripts, score them, and write today's report."""
    cfg = _config(config)
    root = data_root(cfg)
    _configure_batch_log(root)
    try:
        client = FMPClient.from_config(cfg)
    except FMPPlanError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    summary = run_nightly(cfg, client)
    typer.echo(json.dumps({key: summary[key] for key in ("report", "prices", "transcripts", "symbols", "stopped", "score_note")}))


@app.command("build-features")
def build_features(config: Path | None = typer.Option(None, "--config")) -> None:
    """Build the point-in-time feature panel and forward-return labels."""
    count = rebuild_features(_config(config))
    typer.echo(f"wrote {count} feature rows")


@app.command()
def batch(
    config: Path | None = typer.Option(None, "--config"),
    size: int = typer.Option(0, help="Names in this batch. 0 uses batch.size from config."),
    until_cached: int = typer.Option(0, help="Keep going until this many transcripts are cached. 0 runs one batch."),
    retry_incomplete: bool = typer.Option(False, "--retry-incomplete", help="Score names whose last pass left calls uncached."),
) -> None:
    """Download, parse, and score the next few dozen names. Does not train."""
    cfg = _config(config)
    root = data_root(cfg)
    _configure_batch_log(root)
    try:
        client = FMPClient.from_config(cfg)
    except FMPPlanError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    try:
        summary = run_batches(
            cfg,
            client,
            until_cached=until_cached,
            max_batches=0 if until_cached else 1,
            size=size,
            retry_incomplete=retry_incomplete,
        )
    except (LLMConnectionError, RuntimeError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(summary))


@app.command()
def train(config: Path | None = typer.Option(None, "--config")) -> None:
    """Fit the model. Does not rebalance the portfolio."""
    cfg = _config(config)
    typer.echo(json.dumps(_train(cfg)))


def _train(cfg) -> dict:
    root = data_root(cfg)
    if not training_ready(root, cfg):
        count = cached_calls(root, prompt_version(cfg))
        typer.echo(
            f"Cached transcripts: {count}. Training waits until {min_cached_calls(cfg)} calls are cached."
        )
        raise typer.Exit(code=0)
    panel = read_table(root / "features" / "panel.parquet")
    predicted, metrics = walk_forward(panel, cfg)
    baselines = baseline_report(panel, predicted, cfg)
    importance = feature_importance(panel, cfg)
    report_dir = cfg.resolve(cfg.paths.reports_dir) / "train"
    report_dir.mkdir(parents=True, exist_ok=True)
    if not predicted.empty:
        write_table(root / "features" / "walkforward.parquet", predicted)
    metrics.to_csv(report_dir / "folds.csv", index=False)
    baselines.to_csv(report_dir / "baselines.csv", index=False)
    importance.to_csv(report_dir / "importance.csv", index=False)
    try:
        result = retrain(panel, read_table(root / "prices" / "eod.parquet"), cfg)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    payload = {"promoted": result["promoted"], "reason": result["reason"], "metrics": _plain(result["metrics"])}
    return payload


@app.command()
def predict(config: Path | None = typer.Option(None, "--config")) -> None:
    """Score the latest call for each symbol with the production model. Does not train or rebalance."""
    count = _predict(_config(config))
    typer.echo(f"predicted {count} names")


def _predict(cfg) -> int:
    root = data_root(cfg)
    path = cfg.resolve(cfg.paths.model_file)
    if not path.exists():
        typer.echo("No production model. Run aim train first.")
        raise typer.Exit(code=1)
    panel = read_table(root / "features" / "panel.parquet")
    latest = panel.sort_values("call_date").groupby("symbol", as_index=False).tail(1).copy()
    artifact = load_model(path)
    latest["predicted"] = predict_frame(artifact, latest).to_numpy()
    write_table(root / "features" / "latest_predictions.parquet", latest)
    return len(latest)


@app.command()
def backtest(
    config: Path | None = typer.Option(None, "--config"),
    start: str = typer.Option("2025-01-01"),
    end: str = typer.Option("2029-12-31"),
) -> None:
    """Walk each trading day from 2025-01-01 for five years, using only calls known that day."""
    cfg = _config(config)
    root = data_root(cfg)
    panel = read_table(root / "features" / "panel.parquet")
    models, columns = fit_quarterly_models(panel, cfg)
    score_col = "predicted" if models else "hand_composite"
    result = run_backtest(
        panel,
        read_table(root / "prices" / "eod.parquet"),
        cfg,
        start,
        end,
        score_col=score_col,
        models=models,
        feature_columns=columns,
    )
    report_dir = cfg.resolve(cfg.paths.reports_dir) / f"backtest_{start}_{end}"
    report_dir.mkdir(parents=True, exist_ok=True)
    result["equity"].to_csv(report_dir / "equity.csv", index=False)
    result["benchmark"].to_csv(report_dir / "benchmark.csv", index=False)
    result["holdings"].to_csv(report_dir / "holdings.csv", index=False)
    stats = {}
    if not result["equity"].empty:
        stats = performance_stats(
            result["equity"].set_index("date")["equity"],
            result["benchmark"].set_index("date")["equity"],
            turnover=result["turnover"],
            cost=result["cost"],
            rf=float(cfg.backtest.rf),
        )
    stats["start"] = result["start"]
    stats["end"] = result["end"]
    stats["trading_days"] = result["trading_days"]
    stats["rebalances"] = result["rebalances"]
    stats["models"] = len(models)
    (report_dir / "metrics.json").write_text(json.dumps(_plain(stats), indent=2))
    typer.echo(json.dumps(_plain(stats)))


@app.command()
def rebalance(config: Path | None = typer.Option(None, "--config")) -> None:
    """Write the monthly target weights and trade list. Does not train or send orders."""
    report = _rebalance(_config(config))
    typer.echo(f"wrote {report}")


def _rebalance(cfg) -> str:
    root = data_root(cfg)
    latest = read_table(root / "features" / "latest_predictions.parquet")
    panel = latest if not latest.empty else read_table(root / "features" / "panel.parquet")
    state = load_state(cfg.resolve(cfg.paths.state_file), float(cfg.execution.initial_nav))
    as_of = pd.Timestamp.today().normalize()
    if not panel.empty and "call_date" in panel.columns:
        as_of = max(as_of, pd.to_datetime(panel["call_date"]).max())
    decision = build_targets(panel, state, as_of, cfg)
    report = cfg.resolve(cfg.paths.reports_dir) / decision["as_of"] / "recommendations.md"
    write_recommendations(report, decision)
    save_targets(cfg, decision)
    return str(report)


@app.command()
def daily(config: Path | None = typer.Option(None, "--config")) -> None:
    """Mark the book, then email the nightly note, recommendations, trades, and performance."""
    cfg = _config(config)
    mark = record_daily(cfg)
    try:
        mailed = send_daily_report(cfg, mark)
    except (RuntimeError, OSError, TimeoutError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(_plain({**mark, **mailed})))


@app.command()
def monthly(config: Path | None = typer.Option(None, "--config")) -> None:
    """Generate predictions and rebalance. Does not retrain the model."""
    cfg = _config(config)
    summary = run_monthly(lambda: _predict(cfg), lambda: _rebalance(cfg))
    typer.echo(json.dumps(_plain(summary)))


@app.command()
def quarterly(config: Path | None = typer.Option(None, "--config")) -> None:
    """Retrain the histogram gradient-boosted tree. Does not rebalance the portfolio."""
    cfg = _config(config)
    try:
        summary = run_quarterly(cfg, lambda: _train(cfg))
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(_plain(summary)))


@app.command()
def execute(config: Path | None = typer.Option(None, "--config")) -> None:
    """Submit paper orders. Live mode stays locked unless allow_live is set."""
    cfg = _config(config)
    root = data_root(cfg)
    latest = read_table(root / "features" / "latest_predictions.parquet")
    panel = latest if not latest.empty else read_table(root / "features" / "panel.parquet")
    state_path = cfg.resolve(cfg.paths.state_file)
    state = load_state(state_path, float(cfg.execution.initial_nav))
    as_of = pd.Timestamp.today().normalize()
    decision = build_targets(panel, state, as_of, cfg)
    prices = _last_prices(read_table(root / "prices" / "eod.parquet"))
    try:
        fills = execute_orders(decision, prices, cfg)
    except ExecutionError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    updated = reconcile(state, fills, prices, str(as_of.date()))
    save_state(state_path, updated)
    typer.echo(json.dumps({"orders": len(fills), "nav": updated["nav"]}))


@app.command()
def report(config: Path | None = typer.Option(None, "--config")) -> None:
    """Write performance, prediction quality, and feature-effectiveness notes."""
    cfg = _config(config)
    root = data_root(cfg)
    panel = _panel_with_scores(root)
    target = str(cfg.labels.primary_target)
    quality = {}
    if not panel.empty and "predicted" in panel.columns and target in panel.columns:
        quality = prediction_quality(panel["predicted"], panel[target])
    effectiveness = feature_effectiveness(panel, target) if not panel.empty and target in panel.columns else pd.DataFrame()
    equity_path = _latest_equity(cfg.resolve(cfg.paths.reports_dir))
    stats = {}
    if equity_path is not None:
        equity = pd.read_csv(equity_path, parse_dates=["date"]).set_index("date")["equity"]
        bench_path = equity_path.with_name("benchmark.csv")
        benchmark = pd.read_csv(bench_path, parse_dates=["date"]).set_index("date")["equity"] if bench_path.exists() else None
        stats = performance_stats(equity, benchmark, rf=float(cfg.backtest.rf))
    path = cfg.resolve(cfg.paths.reports_dir) / "performance.md"
    write_report(path, stats, quality, effectiveness)
    typer.echo(f"wrote {path}")


def _last_prices(prices: pd.DataFrame) -> dict[str, float]:
    if prices.empty:
        return {}
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    last = frame.sort_values("date").groupby("symbol").tail(1)
    return dict(zip(last["symbol"], last["close"].astype(float), strict=False))


def _latest_equity(report_dir: Path) -> Path | None:
    matches = sorted(report_dir.glob("backtest_*/equity.csv"))
    return matches[-1] if matches else None


def _configure_batch_log(root: Path) -> None:
    path = root / "state" / "batch.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(path), logging.StreamHandler()],
        force=True,
    )


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, float) and value != value:
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


if __name__ == "__main__":
    app()
