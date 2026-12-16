# Calibrated directional forecasting for S&P 500 stocks, with selective trading

Will an S&P 500 stock be higher 5 trading days from now? The model should output a **calibrated probability**, not just up/down, so that the strategy can trade **selectively**: only when it is confident enough. The final test is whether it beats simply holding SPY (the S&P 500 index fund) after trading costs. AI companies are studied as a subtheme.

Current stage: **Midterm 1** (data collection, cleaning and EDA). Modelling comes next (see [Roadmap](#roadmap)).

| | |
|---|---|
| Universe | every company that was in the S&P 500 at any point in the period, counted only on the days it was a member (point-in-time, no survivorship bias): 630 companies |
| Subtheme | AI companies vs the rest of the index |
| Period | 2020-01-02 → 2026-12-08. Prices run from 2019-10 (warm-up for rolling windows) to 2026-12-15; the table ends 5 trading days earlier because every row needs its 5-day future |
| Data | Alpaca Market Data API: daily bars (SIP, adjusted and as traded), 30-min bars (IEX); Cboe VIX; S&P 500 membership history |
| Table | `data/processed/daily_panel.parquet`: 875,201 rows (1 row = 1 company on 1 day), 21 numeric features + 3 categories (sector, AI or not, AI layer) |
| Main target | `y_up_5d` = 1 if the close 5 trading days later is higher than today's close |

## Notebooks (Midterm 1)

Open them in order. Each one starts with a short explanation and explains how to read every chart.

| Notebook | Content |
|---|---|
| [01_data_collection](notebooks/01_data_collection.ipynb) | sources, glossary (ticker, security, GICS, SIP vs IEX), why there are more than 500 tickers, renamed companies, coverage |
| [02_cleaning_and_features](notebooks/02_cleaning_and_features.ipynb) | dataset overview, how the market works, halts, big moves checked against news, splits, cleaning funnel, the 21 features, targets, leakage check |
| [03_eda_sp500](notebooks/03_eda_sp500.ipynb) | base rate, SPY benchmark, return distributions, market periods and VIX, big crashes ("buy the dip?"), autocorrelation, feature signal, correlations |
| [04_eda_ai_subtheme](notebooks/04_eda_ai_subtheme.ipynb) | AI companies vs the rest, event study with NVDA, panic weeks of the biggest companies (does the fall spread to AI and the market, and did the stock recover?) |

Figures are saved to [reports/figures/midterm1/](reports/figures/midterm1/).

## Setup

### 1. Requirements

- Python 3.11 or newer
- Git
- The data archive `ai-stock-direction-data.tar.gz` (shared privately inside the team), **or** Alpaca API keys to download everything yourself

### 2. Clone and create the environment

Linux / macOS:

```bash
git clone https://github.com/ceban-vasile/ai-stock-direction.git
cd ai-stock-direction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/ceban-vasile/ai-stock-direction.git
cd ai-stock-direction
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

`requirements.txt` pins exact versions and installs this package in editable mode (`-e .`), so `import ai_stock_direction` works from the notebooks. With [uv](https://docs.astral.sh/uv/) you can instead run `uv sync --extra dev --extra notebooks`.

### 3. Register the Jupyter kernel

The notebooks use a kernel called `ai-stock-direction`:

```bash
python -m ipykernel install --user --name ai-stock-direction --display-name "Python (ai-stock-direction)"
```

In VS Code you can instead pick the `.venv` interpreter as the kernel.

### 4. Get the data

`data/` is not in Git: Alpaca's terms do not allow redistributing market data.

**From the shared archive (recommended, about 1 minute).** Put `ai-stock-direction-data.tar.gz` in the repository root and run, in a terminal or in PowerShell (Windows 10 and later include `tar`):

```bash
tar -xzf ai-stock-direction-data.tar.gz
```

Or copy an already unpacked `data/` folder into the repository root. Either way, you should end up with `data/raw/` and `data/processed/`. [data/README.md](data/README.md) lists every file.

**From scratch (needs Alpaca keys, several hours).** See the next step, then [Rebuild the data](#rebuild-the-data).

### 5. Alpaca keys (only for downloading)

The notebooks only read `data/`, so they don't need keys. Keys are needed only to download data.

```bash
cp .env.example .env          # Windows: copy .env.example .env
```

Then fill in the two values from the Alpaca dashboard (Paper Trading → API Keys; a free account is enough):

```dotenv
APCA_API_KEY_ID=your-key-id
APCA_API_SECRET_KEY=your-secret-key
```

`.env` is in `.gitignore`. Never commit it.

### 6. Run

```bash
jupyter lab notebooks/
```

Run each notebook top to bottom. Notebook 02 rebuilds `data/processed/daily_panel.parquet` from `data/raw/`.

## Rebuild the data

Each step writes into `data/raw/`:

```bash
python -m ai_stock_direction.membership                  # S&P 500 membership history + company names/sectors (~10 min)
python -m ai_stock_direction.macro                       # Cboe VIX
python -m ai_stock_direction.collect_bars --timeframes 1Day   # daily bars, adjusted and as traded (SIP)
python -m ai_stock_direction.intraday                    # 30-min bars (IEX), extends files already on disk
```

The 30-min download is slow: Alpaca returns about 3 weeks of one stock per request. The bar downloads only fetch the days after the last bar on disk, so running the same commands again adds the newest days, and they can be stopped and started again.

## Tests and lint

```bash
pytest -q
ruff check .
```

The tests use small synthetic series, so they need neither network access nor the data. CI (`.github/workflows/ci.yml`) runs both on every push and pull request.

## Project structure

```
ai-stock-direction/
├── notebooks/                 Midterm 1 notebooks 01–04
├── src/ai_stock_direction/
│   ├── alpaca.py              Alpaca API client (paging, retries, keys from .env)
│   ├── membership.py          point-in-time S&P 500 membership and company info
│   ├── macro.py               VIX download
│   ├── collect_bars.py        daily bars (SIP), adjusted and as traded
│   ├── intraday.py            30-min bars (IEX)
│   ├── cleaning.py            data checks: untraded days, frozen prices, wrong adjustments
│   ├── panel.py               the modelling table: renames, features, targets, crashes, benchmark
│   ├── stats.py               clustered confidence intervals
│   ├── config.py              paths and thresholds
│   └── sp500.py, collect.py, features.py, eda.py, charts.py, report.py, universe.py
│                              first AI-only version of the pipeline (see docs/)
├── tests/                     unit tests (offline)
├── reports/figures/midterm1/  figures from the notebooks
├── docs/                      methodology and data notes of the first AI-only version
├── data/                      local only (see data/README.md)
├── .env.example               template for the Alpaca keys
├── requirements.txt           pinned environment
└── pyproject.toml             package, ruff and pytest settings
```

## Roadmap

- [x] Data collection: point-in-time S&P 500, daily SIP bars, 30-min IEX bars, VIX
- [x] Cleaning, 21 numeric + 3 category features, targets, leakage check, EDA (Midterm 1)
- [ ] Walk-forward validation: logistic regression baseline vs gradient boosting
- [ ] Probability calibration (reliability curves, Brier score)
- [ ] Selective trading: act only above a probability threshold; coverage vs accuracy; compare with holding SPY after costs
- [ ] Alpaca paper trading of the selected strategy

## Authors

- **Ceban Vasile**
- **Negai Marin**

Master's project in Machine Learning and Data Mining. No license has been chosen yet, so all rights are reserved by the authors.
