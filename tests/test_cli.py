"""The command list matches the operating pipeline."""

from typer.testing import CliRunner

from aim.cli import app

runner = CliRunner()


def test_help_lists_every_stage():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in [
        "update-data",
        "parse",
        "score",
        "batch",
        "nightly",
        "build-features",
        "train",
        "predict",
        "backtest",
        "rebalance",
        "daily",
        "monthly",
        "quarterly",
        "execute",
        "report",
    ]:
        assert name in result.stdout
