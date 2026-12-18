# AI-Driven Earnings Investment Model

The model reads earnings-call transcripts and the financial statements that were already public on the call date, turns them into a fixed set of scores, and ranks a 10-name portfolio. The hand-built weights below are a baseline. The trained model produces the live ranking, and a new model replaces it only when a later walk-forward window beats the one already in use.

Language models run on this machine. FinBERT scores tone. A local OpenAI-compatible server extracts guidance, demand, risks, and whether an answer was direct. Each extraction is cached by the transcript text and the prompt version.

This project does not import Spark Portfolio Manager. It uses the same universe filters: S&P 500 and Nasdaq 100 names, price above $10, 60-day average dollar volume above $10 million, and market cap above $2 billion. Names that fail are written to `data/universe/exclusions.parquet` with the reason.

## Setup

```bash
cd ~/AI_Driven_Investment_model
uv venv --python 3.12
uv pip install -e ".[dev,nlp]"
cp .env.example .env
# put the Financial Modeling Prep Ultimate key in FMP_API_KEY
```

The notebook on this Spark calls the instruction model at `http://127.0.0.1:8000/v1` (`nlp.base_url`, or `LLM_BASE_URL` in `.env`). From another computer on the tailnet, use `http://100.79.207.114:8000/v1`. The model name in `config/default.yaml` (`nlp.model`) must match the server. FinBERT (`ProsusAI/finbert`) downloads on the first `aim score` run.

The same pipeline runs in Jupyter:

```bash
uv pip install -e ".[notebook]"
.venv/bin/python -m ipykernel install --user --name aim --display-name "Python (aim)"
```

Open `notebooks/run_app.ipynb` and select the **Python (aim)** kernel. It runs the same nightly, daily, monthly, and quarterly jobs as the schedule below. The backtest cell walks the trailing two years one trading day at a time. Leave the vLLM container running.

A full historical catch-up, before those jobs have anything to update, is:

```bash
aim batch --until-cached 2000
```

That downloads and scores about 36 names at a time (`batch.size`) and stops without fitting a model. `aim train` waits until `batch.min_cached_calls` (2000) transcripts are in the local cache. Run the same command again if FMP or the model server stops the job; finished calls are not scored twice. `aim batch --retry-incomplete` puts names with a failed extraction back on the queue.

`aim nightly` refreshes end-of-day prices for the eligible universe, SPY, and the sector ETFs, then downloads any transcript that is not already stored and scores those names. A cron job runs it at 11:00pm Eastern:

```bash
0 23 * * * cd ~/AI_Driven_Investment_model && .venv/bin/aim nightly >> data/state/nightly.log 2>&1
30 6 * * * cd ~/AI_Driven_Investment_model && .venv/bin/aim daily >> data/state/daily.log 2>&1
0 8 1 * * cd ~/AI_Driven_Investment_model && .venv/bin/aim monthly >> data/state/monthly.log 2>&1
0 7 1 1,4,7,10 * cd ~/AI_Driven_Investment_model && .venv/bin/aim quarterly >> data/state/quarterly.log 2>&1
```

The day's new calls are written to `reports/<date>/nightly.md`. Cached transcripts are not scored again. After a new call is scored, the five call signals are rebuilt: sentiment, guidance, fundamentals, revisions, and valuation. Leave the local model server running so a new call can be scored that night.

Retraining and rebalancing are separate jobs:

| Activity | When | Command |
|---|---|---|
| New earnings calls and prices | 11:00pm every day | `aim nightly` |
| Five call signals | After each new call, inside the nightly run | `aim nightly` |
| Stock predictions and the portfolio | 8:00am on the first day of the month | `aim monthly` |
| Histogram gradient-boosted tree retrain | 7:00am on the first day of January, April, July, and October | `aim quarterly` |
| Portfolio performance versus SPY | 6:30am every day | `aim daily` |

`aim monthly` never fits a model. `aim quarterly` never writes a trade list. The quarterly fit uses the histogram gradient-boosted tree already in production. The daily mark uses the target weights saved by the last rebalance and appends `reports/performance/daily.csv`. `aim backtest` walks every trading day and compounds the close-to-close return.

Interactive Brokers is optional:

```bash
uv pip install -e ".[broker]"
```

`execution.mode` defaults to `off`. Paper trading uses port 7497. Live trading also requires `execution.allow_live: true`, which ships as false.

## Pipeline

| Command | What it does |
|---|---|
| `aim batch` | Next few dozen names: download, parse, and score. `--until-cached 2000` repeats until that many transcripts are cached. Does not train. |
| `aim update-data` | Constituents, prices, statements, estimates, surprises, executives, and five years of transcripts. Resumes after a rate limit. |
| `aim parse` | Splits each transcript into speakers and into prepared remarks versus Q&A. |
| `aim score` | FinBERT tone for the CEO, CFO, and analysts, plus the cached instruction-model extraction. |
| `aim build-features` | One row per call, using only filings and prices known at the call, and forward residual returns. |
| `aim train` | Fits the model. Does not rebalance. |
| `aim predict` | Scores the latest call for each name with the production model. Does not train. |
| `aim monthly` | Predictions, then the monthly rebalance. Does not train. |
| `aim quarterly` | Retrains the histogram gradient-boosted tree. Does not rebalance. |
| `aim daily` | One-day return of the target book versus SPY. |
| `aim backtest` | Walks each trading day from 2025-01-01 through five years. Uses only calls known that day and compounds daily returns. |
| `aim rebalance` | Writes `recommendations.md` and `trades.csv`. Does not train or send orders. |
| `aim execute` | Paper orders through Interactive Brokers, then reconciles fills. |
| `aim report` | CAGR, drawdown, Sharpe, rank IC, and which transcript features still correlate with returns. |

`aim update-data --symbols AAPL,MSFT --max-symbols 2` limits a first pull.

A full universe refresh is paced. If FMP stops the run, start the same command again; symbols whose newest stored date is inside `data.fmp.stale_days` are skipped.

## What is known at the call

- Statement figures use the filing date, not the quarter end. A filing dated after the call is ignored.
- Feature prices are the last close on or before the call date.
- Labels enter at the first close after the call date, so a same-day transcript cannot use that session's close. Horizons are 10, 20, 40, and 60 sessions. The model is fit on the 60-session return minus the sector ETF. The other horizons are stored.
- Analyst surprises use the earnings history dated on or before the call. An estimate row with no publication date is stored but not used as a feature.
- A call is marked as not new information when guidance is unchanged and the demand, revenue, margin, and capex outlooks all moved by less than 0.15. Phrase lists are ignored, because the extractor emits them on nearly every call.

## Scores

Each transcript feature has a fixed scale, documented in `aim/features/definitions.py`.

The hand-built composite, used only as a benchmark, is:

| Group | Weight |
|---|---|
| Sentiment and its change versus the prior call | 20% |
| Forward guidance | 20% |
| Fundamental performance | 25% |
| Estimate revisions | 15% |
| Valuation (earnings yield) | 10% |
| Price momentum | 10% |

A missing group is dropped and the remaining weights are renormalized. Fundamental, revision, valuation, and momentum inputs are z-scored inside the call's calendar quarter and clipped at three standard deviations.

## Portfolio

The optimizer holds 5 to 10 names. Weights stay between 5% and 25%. One sector is capped at 40%. Cash left by the turnover cap is invested in the selected names until the book reaches 100% or a position or sector cap stops it. A new position cannot be sold for 14 days unless volatility, leverage, or free cash flow breaks the risk screen. Weight changes below 3% are not traded. A holding under 3% that is not in the recommended book is sold, and that weight is added to the recommended names. One-way turnover above 40% is scaled back, and the uninvested remainder stays in cash rather than forcing extra trades. Transaction costs are 10 basis points per side inside the objective.

The live book is rebalanced monthly. `aim backtest` starts on 1 January 2025 and walks every trading day through 31 December 2029, stopping early if prices run out. On each day it keeps only earnings calls that have already happened, refreshes scores when a new call arrives, and changes holdings on the rebalance interval. The equity curve is the compounded daily close-to-close return, and `holdings.csv` records the weight, execution price, and shares. `aim rebalance` saves target weights for the daily mark and does not change `data/state/portfolio.json`. `aim execute` updates that file from fills.

## Training

Walk-forward splits follow the call calendar. Each test quarter starts after every training call, and a quarter is skipped until it has `model.min_test_names` labeled calls. Features are z-scored inside that quarter and clipped at three standard deviations before the tree model is fit. Every fold uses the histogram gradient-boosted tree. The report compares the model with momentum, fundamentals, and the hand-built composite, and records whether the transcript block improves rank IC after fundamentals, revisions, and momentum are already in the model.

`aim quarterly` fits the same histogram gradient-boosted tree as `aim train`. Set `schedule.retrain_booster` to `lightgbm` after `uv pip install -e ".[boost]"` only if a later comparison shows it beats this tree on the same 60-session target.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests use synthetic transcripts and never call FMP, FinBERT, or a broker.
