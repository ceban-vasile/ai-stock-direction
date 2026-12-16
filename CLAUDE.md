# CLAUDE.md

Guidance for Claude Code (and other coding agents) working in this repository.

## Project

Theme (use this exact name): **"Calibrated directional forecasting for S&P 500 stocks, with selective trading."** AI companies are a subtheme. Master's project (Machine Learning and Data Mining), authors Ceban Vasile and Negai Marin. Current stage: Midterm 1 (collection, cleaning, EDA) in `notebooks/01`–`04`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt                         # pinned; installs the package with -e .
python -m ipykernel install --user --name ai-stock-direction --display-name "Python (ai-stock-direction)"
cp .env.example .env                                    # only needed to download data; fill APCA_API_KEY_ID / APCA_API_SECRET_KEY
```

Data: unpack the shared `ai-stock-direction-data.tar.gz` in the repo root (`tar -xzf ...`), which creates `data/raw` and `data/processed`. See `data/README.md`.

## Commands

```bash
pytest -q                 # offline unit tests on synthetic data
ruff check .              # lint (line length 120; notebooks allow ; and long lines)
jupyter lab notebooks/    # Midterm 1 notebooks, run top to bottom in order

python -m ai_stock_direction.membership                  # data/raw/membership
python -m ai_stock_direction.macro                       # data/raw/vix.parquet
python -m ai_stock_direction.collect_bars --timeframes 1Day   # data/raw/bars/1Day_all, 1Day_raw
python -m ai_stock_direction.intraday                    # data/raw/bars/30Min_iex (slow, resumable)
```

## Layout

- `src/ai_stock_direction/panel.py` builds the modelling table `data/processed/daily_panel.parquet`: renames, cleaning, the 21 numeric features in `FEATURE_GROUPS` (plus the categories `gics_sector`, `is_ai`, `ai_layer`; `period` and `block` are never inputs), targets `y_up_1d`, `y_up_5d`, `y_beat_median_5d`, crash events, yearly benchmark. Notebook 02 calls `build_daily_panel` / `save_panel`.
- `cleaning.py`: untraded days (zero volume, non-positive or frozen price), wrong adjustments, history restarts (`segment`).
- `alpaca.py`: HTTP client (standard library only); `collect_bars.py`, `intraday.py`, `membership.py`, `macro.py`: downloaders.
- `config.py`: paths (`AI_STOCK_DIRECTION_HOME` overrides the root) and thresholds.
- `sp500.py`, `collect.py`, `features.py`, `eda.py`, `charts.py`, `report.py`, `universe.py` and `docs/`: the first AI-only version of the pipeline; kept for reference, not used by the notebooks.

## Rules

- Never commit `data/` (Alpaca's terms forbid redistribution) or `.env`. Never print the API keys.
- Do not re-download data that already exists in `data/raw`; the downloaders extend what is on disk.
- No look-ahead: every feature on day *t* uses only information known at the close of *t*. Anything starting with `fwd_` or `y_` is future information and never a feature. Notebook 02 has a leakage check (rebuild on truncated data, difference must be 0); keep it passing when adding features.
- Point-in-time universe: a company counts only on days it was an S&P 500 member.
- Tests must stay offline (synthetic series via `tests/conftest.py` fixtures).
- Code should be self-explanatory; avoid comments. Type hints in new code.
- Notebook text: short, simple, define every financial term, explain how to read each chart, returns in %, integer ticks for counts, no log axes. Check big price moves against news before explaining them.
- Commits: Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `build:`, `refactor:`). Work on a branch and open a pull request; do not push to `main` directly.
