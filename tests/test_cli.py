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
        "build-features",
        "train",
        "predict",
        "backtest",
        "rebalance",
        "execute",
        "report",
    ]:
        assert name in result.stdout
