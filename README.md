# AI Stock Direction

Will a US-listed AI stock be higher five trading days from now?

This project predicts the direction of AI-related stocks over a one-week horizon. It aims to produce **calibrated probabilities**, not just up/down labels, so it can trade **selectively**: only when the model is confident enough. The strategy is then checked by **Alpaca paper trading**.

The current stage is data collection, cleaning and exploratory analysis. Modelling comes next (see [Roadmap](#roadmap)).

| | |
|---|---|
| Companies | 64 AI companies in five layers (chips, hardware & networking, software & services, power & cooling, data centers) |
| Comparison group | 459 other S&P 500 stocks, plus SPY for the market |
| Period | January 2016 – December 2026, daily bars |
| Data source | Alpaca Market Data API v2 (SIP feed) |
| Rows after cleaning | 148,567 company-days (AI) · 1,189,767 (others) |
| Target | `y_up_5d` = 1 if the close 5 trading days later is higher |

## Key findings so far

![Share of weeks that went up, by company](reports/figures/eda2_by_company.png)

- **The base rate is 55.1%.** AI stocks rose over a 5-day window 55.1% of the time, against 54.5% for the other S&P 500 stocks. Any model must beat "always up" to be useful.
- **AI stocks move more.** The standard deviation of 5-day returns is 7.1%, against 4.7% for the others. Since late 2022, 40% of AI weeks moved more than ±5%, against 19% for the others.
- **The layers differ, but not much.** Power & cooling went up 56.6% of the time and data centers 51.8%, and most of the 95% intervals overlap.
- **Single features carry a weak signal.** The largest gap in P(up) between feature quintiles is 3.5 points. The AI-peer return and the market return are strongly correlated (0.85).

The full numbers are in [reports/eda_summary.md](reports/eda_summary.md), and the reasoning is in [docs/methodology.md](docs/methodology.md).

## How to run the project

### 1. Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) (recommended), or plain `pip`
- A free [Alpaca](https://alpaca.markets/) account, for the market data API keys

### 2. Get the code and install it

```bash
git clone https://github.com/ceban-vasile/ai-stock-direction.git
cd ai-stock-direction
uv sync --extra dev
```

Without uv:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

The examples below use `uv run …`. If you installed with pip and activated the venv, drop the `uv run` prefix.

### 3. Add your Alpaca keys

Copy the template and fill in the two values from the Alpaca dashboard (Paper Trading → API Keys):

```bash
cp .env.example .env
```

```dotenv
APCA_API_KEY_ID=your-key-id
APCA_API_SECRET_KEY=your-secret-key
```

`.env` is in `.gitignore`. Never commit it.

### 4. Run the pipeline

Run the three steps in order. Each one writes into `data/`, which is not committed (see [docs/data.md](docs/data.md)).

```bash
# 1) S&P 500 members from Wikipedia: the comparison group      (~5 s)
uv run python -m ai_stock_direction.sp500

# 2) Daily bars from Alpaca: AI companies, SPY and the S&P 500 (several minutes, ~180 MB)
uv run python -m ai_stock_direction.collect --extra-symbols data/raw/other_sp500.txt

# 3) Cleaning, features, target and EDA                        (~15 s)
uv run python -m ai_stock_direction.eda
```

The same steps are also installed as commands: `ai-stocks-sp500`, `ai-stocks-collect` and `ai-stocks-eda`.

What each step produces:

| Step | Output |
|---|---|
| `sp500` | `data/raw/sp500_constituents.csv`, `data/raw/other_sp500.txt` |
| `collect` | `data/raw/bars_adjusted.csv`, `bars_raw.csv`, `companies.csv`, `collection_log.json` |
| `eda` | `data/processed/dataset.csv` (the modelling table), plus `reports/eda_summary.md` / `.json`, `reports/big_moves.csv`, `reports/split_check.csv` and `reports/figures/*.png` |

Useful options for `collect`:

```bash
uv run python -m ai_stock_direction.collect --help
#   --start 2016-01-01      first day
#   --end   2026-12-14      first day NOT included (default: today, UTC)
#   --feed  sip | iex       sip = all US exchanges (default), iex = one exchange
#   --extra-symbols FILE    more tickers, one per line
#   --out   DIR             output folder (default data/raw)
```

To collect only the AI companies and SPY (faster, but EDA 1 then has no comparison group), leave out `--extra-symbols`.

### 5. Run the tests and the linter

```bash
uv run pytest -q
uv run ruff check .
```

The tests use small synthetic series. They need neither network access nor the data files. CI runs the same two commands on every push.

## Project structure

```
ai-stock-direction/
├── src/ai_stock_direction/
│   ├── config.py        paths, horizon, cleaning thresholds, feature list
│   ├── universe.py      the 64 AI companies and their layers
│   ├── alpaca.py        Alpaca API client (paging, retries, auth)
│   ├── collect.py       step 2: download daily bars
│   ├── sp500.py         step 1: S&P 500 members from Wikipedia
│   ├── cleaning.py      data checks, untraded days, adjustment errors
│   ├── features.py      8 features, target, AI-peer average
│   ├── stats.py         clustered confidence intervals, return summaries
│   ├── charts.py        EDA figures
│   ├── report.py        writes eda_summary.md
│   └── eda.py           step 3: the whole cleaning + EDA run
├── tests/               unit tests (no network, no data)
├── reports/             EDA results that are committed (figures, summary)
├── docs/
│   ├── methodology.md   universe, target, features, cleaning, statistics
│   └── data.md          sources, columns, what is and isn't committed
├── data/                local only, created by the pipeline
├── .env.example         template for the Alpaca keys
└── pyproject.toml
```

## Data and licensing

Market data comes from the Alpaca Market Data API, and its terms do not allow redistribution. That is why `data/` is not in the repository: you rebuild it with your own keys in about ten minutes. Company descriptions come from Yahoo Finance profiles. S&P 500 membership and GICS sectors come from Wikipedia's "List of S&P 500 companies". Details are in [docs/data.md](docs/data.md).

No license has been chosen yet, so all rights are reserved by the authors.

## Roadmap

- [x] Data collection (Alpaca, 2016–2026, adjusted + raw bars)
- [x] Cleaning, features, target, EDA, with clustered confidence intervals
- [ ] Walk-forward validation: logistic regression baseline vs gradient boosting
- [ ] Probability calibration (reliability curves, Brier score)
- [ ] Selective trading: act only above a probability threshold; coverage vs accuracy
- [ ] Alpaca paper trading of the selected strategy

## Authors

- **Ceban Vasile**
- **Negai Marin**

This is a master's project in Machine Learning and Data Mining.
