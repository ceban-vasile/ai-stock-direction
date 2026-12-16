# data/

Not committed (Alpaca's terms do not allow redistributing market data). Share the archive privately inside the team.

## Use the shared archive (recommended)

Put `ai-stock-direction-data.tar.gz` in the repository root and unpack it there:

```bash
tar -xzf ai-stock-direction-data.tar.gz
```

This creates:

```
data/
├── raw/
│   ├── bars/1Day_all/, 1Day_raw/     daily bars (Alpaca SIP), adjusted and as traded, 669 symbols
│   ├── bars/30Min_iex/                30-min bars (Alpaca IEX), one file per symbol
│   ├── bars/symbols.csv, 30Min_iex_summary.csv, collection_log.json
│   ├── bars_renamed/                  daily bars of the old symbols of renamed companies
│   ├── membership/                    point-in-time S&P 500 membership, companies, Wikipedia rows
│   └── vix.parquet                    Cboe VIX
└── processed/
    ├── daily_panel.parquet            the modelling table (notebook 02 rebuilds it)
    ├── sources.parquet                which symbol holds each company's prices
    └── panel_meta.json                row funnel
```

Then set up the environment and open the notebooks in order (`notebooks/01` → `04`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ai-stock-direction --display-name "Python (ai-stock-direction)"
jupyter lab notebooks/
```

## Rebuild from scratch (needs Alpaca keys in .env)

```bash
python -m ai_stock_direction.membership      # membership + companies (~10 min, Wikipedia is rate-limited)
python -m ai_stock_direction.macro           # VIX
python -m ai_stock_direction.collect_bars --timeframes 1Day
python -m ai_stock_direction.intraday        # 30-min bars (IEX); extends the files already in data/raw/bars/30Min_iex
```

To add the newest days later, run the same commands again: they only download the days after the last bar on disk.

Downloading all 30-min bars from scratch takes many hours (Alpaca returns ~3 weeks of one stock per request).
