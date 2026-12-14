"""Download daily bars for the AI companies, SPY and optional extra symbols from Alpaca.

    python -m ai_stock_direction.collect --extra-symbols data/raw/other_sp500.txt

Every bar is downloaded twice: adjusted for splits and dividends (used for features
and the target) and raw, as traded (used only to check the adjustment).

Writes to data/raw/: bars_adjusted.csv, bars_raw.csv, companies.csv, collection_log.json.
"""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from .alpaca import BARS_URL, auth_headers, fetch_bars
from .config import DATA_RAW, ENV_FILE
from .universe import AI_COMPANIES, MARKET

FIELDS = ["ticker", "date", "open", "high", "low", "close", "volume", "trade_count", "vwap"]


def parse_args(argv=None):
    today = datetime.now(UTC).date().isoformat()
    parser = argparse.ArgumentParser(description="Collect daily bars from the Alpaca Market Data API.")
    parser.add_argument("--start", default="2016-01-01", help="first day, YYYY-MM-DD (default 2016-01-01)")
    parser.add_argument("--end", default=today, help="first day NOT included, YYYY-MM-DD (default today, UTC)")
    parser.add_argument("--feed", default="sip", choices=["sip", "iex"],
                        help="sip = all US exchanges (default); iex = one exchange only")
    parser.add_argument("--extra-symbols", help="text file with more tickers, one per line (# = comment)")
    parser.add_argument("--out", default=str(DATA_RAW), help="output folder (default data/raw)")
    return parser.parse_args(argv)


def read_symbol_file(path):
    with open(path, encoding="utf-8") as file:
        return [s for s in (line.strip().upper() for line in file) if s and not s.startswith("#")]


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    """Rows, first date and last date for each ticker."""
    summary = {}
    for row in rows:
        entry = summary.setdefault(row["ticker"], {"rows": 0, "first": row["date"], "last": row["date"]})
        entry["rows"] += 1
        entry["first"] = min(entry["first"], row["date"])
        entry["last"] = max(entry["last"], row["date"])
    return summary


def main(argv=None):
    args = parse_args(argv)
    headers = auth_headers(ENV_FILE)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    extra = read_symbol_file(args.extra_symbols) if args.extra_symbols else []
    extra = [s for s in dict.fromkeys(extra) if s not in AI_COMPANIES and s != MARKET]
    symbols = list(AI_COMPANIES) + [MARKET] + extra
    print(f"Collecting {len(symbols)} symbols, {args.start} up to (not including) {args.end}, feed={args.feed}")

    summaries = {}
    for adjustment, file_name in (("all", "bars_adjusted.csv"), ("raw", "bars_raw.csv")):
        rows = fetch_bars(symbols, args.start, args.end, adjustment, args.feed, headers)
        write_csv(out / file_name, rows, FIELDS)
        summaries[adjustment] = summarize(rows)
        print(f"Saved {len(rows)} rows to {out / file_name}")

    companies = [{"ticker": t, "group": "ai", "ai_layer": layer} for t, layer in AI_COMPANIES.items()]
    companies.append({"ticker": MARKET, "group": "market", "ai_layer": ""})
    companies += [{"ticker": t, "group": "other", "ai_layer": ""} for t in extra]
    write_csv(out / "companies.csv", companies, ["ticker", "group", "ai_layer"])

    log = {
        "collected_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": BARS_URL,
        "settings": {"timeframe": "1Day", "start": args.start, "end_not_included": args.end,
                     "feed": args.feed, "adjustments": ["all", "raw"]},
        "symbols_asked": len(symbols),
        "per_ticker_adjusted": summaries["all"],
        "per_ticker_raw": summaries["raw"],
    }
    with open(out / "collection_log.json", "w", encoding="utf-8") as file:
        json.dump(log, file, indent=2)

    adjusted = summaries["all"]
    print(f"\n{'ticker':<7}{'layer':<24}{'rows':>6}  {'first':<11}{'last':<11}")
    for ticker in list(AI_COMPANIES) + [MARKET]:
        layer = AI_COMPANIES.get(ticker, "market")
        info = adjusted.get(ticker)
        if info:
            print(f"{ticker:<7}{layer:<24}{info['rows']:>6}  {info['first']:<11}{info['last']:<11}")
        else:
            print(f"{ticker:<7}{layer:<24}{'none':>6}  <- no bars came back")
    if extra:
        print(f"Other symbols: {sum(1 for t in extra if t in adjusted)} of {len(extra)} returned bars")
        missing = [t for t in extra if t not in adjusted]
        if missing:
            print("  none for: " + ", ".join(missing))
    only_one = set(summaries["raw"]) ^ set(adjusted)
    if only_one:
        print("Tickers present in only one of the two downloads: " + ", ".join(sorted(only_one)))
    print(f"\nLog written to {out / 'collection_log.json'}")


if __name__ == "__main__":
    main()
