# Data

## Sources

| What | Source | Used for |
|---|---|---|
| Daily bars (open, high, low, close, volume) | [Alpaca Market Data API v2](https://docs.alpaca.markets/reference/stockbars), `GET /v2/stocks/bars`, SIP feed | prices, volumes, target |
| S&P 500 members and GICS sectors | Wikipedia, [List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies) | comparison group; the rule that picks the first 26 AI companies |
| Business descriptions | Yahoo Finance company profiles | the "mentions AI" rule |

### Alpaca settings

- `timeframe=1Day`, `feed=sip` (all US exchanges), `limit=10000`, following `next_page_token`, 50 symbols per request.
- Two downloads: `adjustment=all` (splits and dividends) for the features, and `adjustment=raw` (as traded) to check the adjustments.
- Dates are sent as midnight UTC. The free plan does not allow the most recent 15 minutes of SIP data, and an end date of "today 00:00 UTC" always stays clear of that.
- Requests are retried on HTTP 429, 5xx and network errors.

## Files (all under `data/`, local only)

| File | Written by | Content |
|---|---|---|
| `raw/sp500_constituents.csv` | `sp500` | symbol, security, GICS sector and sub-industry, date added |
| `raw/other_sp500.txt` | `sp500` | S&P 500 members that are not in the AI list |
| `raw/bars_adjusted.csv` | `collect` | ticker, date, open, high, low, close, volume (adjusted) |
| `raw/bars_raw.csv` | `collect` | the same, as traded |
| `raw/companies.csv` | `collect` | ticker, group (`ai` / `market` / `other`), AI layer |
| `raw/collection_log.json` | `collect` | settings, time of collection, rows and first/last day per ticker |
| `processed/dataset.csv` | `eda` | the modelling table, see below |

### `processed/dataset.csv`

One row per AI company per trading day: 148,567 rows.

| Column | Meaning |
|---|---|
| `ticker`, `date` | company and trading day *t* |
| `ai_layer` | supply-chain layer |
| `ret_5d`, `ret_20d`, `dist_ma50`, `vol_20d`, `volume_ratio_20d`, `mkt_ret_5d`, `ai_peer_ret_5d` | features, known at the close of *t* (see [methodology](methodology.md#4-features)) |
| `fwd_ret_5d` | return from *t* to *t+5*: **future information, never a feature** |
| `y_up_5d` | target: `fwd_ret_5d > 0` |
| `block` | index of the 5-trading-day block, for clustered intervals and grouped validation |

## Why the data is not in the repository

Alpaca's market data terms do not allow redistributing the data, and the files are about 180 MB anyway. Anyone with a free Alpaca account can rebuild them exactly with the three commands in the [README](../README.md#4-run-the-pipeline). `collection_log.json` records the settings and the date of each download.

What *is* committed are the derived results in `reports/`: aggregate statistics and charts, with no price series.

A download on another day returns a few more recent bars. Alpaca may also occasionally revise its adjustments, so numbers can shift slightly between downloads. The figures in the docs come from the download of 2026-12-14.
