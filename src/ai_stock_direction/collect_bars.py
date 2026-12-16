import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .alpaca import BARS_URL, PAGE_LIMIT, SYMBOLS_PER_REQUEST, as_midnight_utc, auth_headers, get_json
from .config import DATA_RAW, ENV_FILE
from .membership import OUT as MEMBERSHIP_DIR
from .universe import AI_COMPANIES, MARKET

ETFS = ["QQQ", "SMH", "IGV", "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
BAR_COLUMNS = ["ticker", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]
REQUEST_PAUSE = 0.35
OUT = DATA_RAW / "bars"

Getter = Callable[[dict, dict], dict]


def symbols_to_collect(companies: pd.DataFrame) -> pd.DataFrame:
    rows = [{"symbol": s, "group": "sp500"} for s in sorted(companies["download_symbol"].unique())]
    known = {r["symbol"] for r in rows}
    rows += [{"symbol": s, "group": "ai_outside_sp500"} for s in sorted(AI_COMPANIES) if s not in known]
    rows += [{"symbol": s, "group": "etf"} for s in [MARKET, *ETFS]]
    return pd.DataFrame(rows).drop_duplicates("symbol", ignore_index=True)


def fetch_chunk(symbols: list[str], start: str, end: str, timeframe: str, adjustment: str, feed: str,
                headers: dict, get: Getter = get_json, pause: float = REQUEST_PAUSE) -> pd.DataFrame:
    params = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": as_midnight_utc(start),
              "end": as_midnight_utc(end), "adjustment": adjustment, "feed": feed, "limit": PAGE_LIMIT,
              "sort": "asc"}
    columns: dict[str, list] = {name: [] for name in BAR_COLUMNS}
    while True:
        data = get(params, headers)
        for ticker, bars in (data.get("bars") or {}).items():
            for bar in bars or []:
                columns["ticker"].append(ticker)
                columns["timestamp"].append(bar["t"])
                columns["open"].append(bar["o"])
                columns["high"].append(bar["h"])
                columns["low"].append(bar["l"])
                columns["close"].append(bar["c"])
                columns["volume"].append(bar["v"])
                columns["trade_count"].append(bar.get("n"))
                columns["vwap"].append(bar.get("vw"))
        token = data.get("next_page_token")
        if pause:
            time.sleep(pause)
        if not token:
            break
        params = {**params, "page_token": token}
    frame = pd.DataFrame(columns)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values(["ticker", "timestamp"], ignore_index=True)


def next_start(frame: pd.DataFrame, timeframe: str) -> str:
    last = frame["timestamp"].max().tz_convert("America/New_York")
    return (last.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if timeframe == "1Day" else (
        (last + pd.Timedelta(minutes=30)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))


def collect(symbols: list[str], start: str, end: str, timeframe: str, adjustment: str, feed: str,
            headers: dict, out: Path, get: Getter = get_json, pause: float = REQUEST_PAUSE) -> dict:
    folder = out / f"{timeframe}_{adjustment}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = {}
    chunks = [symbols[i:i + SYMBOLS_PER_REQUEST] for i in range(0, len(symbols), SYMBOLS_PER_REQUEST)]
    for number, chunk in enumerate(chunks, start=1):
        path = folder / f"part-{number:03d}.parquet"
        if path.exists() and set(pd.read_parquet(path, columns=["ticker"])["ticker"]) <= set(chunk):
            frame = pd.read_parquet(path)
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
            resume = next_start(frame, timeframe)
            state = "cached"
            if resume < end:
                fresh = fetch_chunk(chunk, resume, end, timeframe, adjustment, feed, headers, get, pause)
                frame = (pd.concat([frame, fresh], ignore_index=True)
                         .drop_duplicates(["ticker", "timestamp"], keep="last")
                         .sort_values(["ticker", "timestamp"], ignore_index=True))
                frame.to_parquet(path, index=False)
                state = f"extended by {len(fresh):,} bars from {resume}"
        else:
            frame = fetch_chunk(chunk, start, end, timeframe, adjustment, feed, headers, get, pause)
            frame.to_parquet(path, index=False)
            state = "downloaded"
        print(f"  {timeframe} {adjustment} part {number}/{len(chunks)}: {len(frame):,} bars ({state})")
        for ticker, times in frame.groupby("ticker")["timestamp"]:
            summary[ticker] = {"bars": int(len(times)), "first": times.min().isoformat(),
                               "last": times.max().isoformat()}
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    today = datetime.now(UTC).date().isoformat()
    parser = argparse.ArgumentParser(description="Collect daily and 30-minute bars for every S&P 500 member.")
    parser.add_argument("--start", default="2019-10-01")
    parser.add_argument("--end", default=today, help="first day NOT included")
    parser.add_argument("--feed", default="sip", choices=["sip", "iex"])
    parser.add_argument("--timeframes", default="1Day,30Min")
    parser.add_argument("--out", default=str(OUT))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    headers = auth_headers(ENV_FILE)
    universe = symbols_to_collect(pd.read_parquet(MEMBERSHIP_DIR / "companies.parquet"))
    universe.to_csv(out / "symbols.csv", index=False)
    symbols = universe["symbol"].tolist()
    print(f"{len(symbols)} symbols: {universe['group'].value_counts().to_dict()}")

    jobs = []
    for timeframe in args.timeframes.split(","):
        jobs.append((timeframe, "all"))
        if timeframe == "1Day":
            jobs.append((timeframe, "raw"))

    log = {"collected_at_utc": datetime.now(UTC).isoformat(timespec="seconds"), "source": BARS_URL,
           "start": args.start, "end_not_included": args.end, "feed": args.feed, "jobs": {}}
    for timeframe, adjustment in jobs:
        summary = collect(symbols, args.start, args.end, timeframe, adjustment, args.feed, headers, out)
        missing = sorted(set(symbols) - set(summary))
        log["jobs"][f"{timeframe}_{adjustment}"] = {"tickers": len(summary), "missing": missing,
                                                     "per_ticker": summary}
        print(f"{timeframe} {adjustment}: {len(summary)} tickers, no bars for {len(missing)}: {missing[:15]}")
    with open(out / "collection_log.json", "w", encoding="utf-8") as file:
        json.dump(log, file, indent=2)
    print(f"Log written to {out / 'collection_log.json'}")


if __name__ == "__main__":
    main()
