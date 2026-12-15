import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .alpaca import auth_headers, get_json
from .collect_bars import BAR_COLUMNS, fetch_chunk
from .collect_bars import OUT as BARS_DIR
from .config import ENV_FILE

START = "2021-04-19"
FEED, ADJUSTMENT, TIMEFRAME = "iex", "split", "30Min"
REQUESTS_PER_MINUTE = 180
OUT = BARS_DIR / "30Min_iex"


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next_slot = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))


def resume_from(existing: pd.DataFrame | None, start: str = START) -> str:
    if existing is None or existing.empty:
        return start + "T00:00:00Z"
    return (existing["timestamp"].max() + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_existing(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


def build_symbol(symbol: str, start: str, end: str, headers: dict, limiter: RateLimiter, out: Path) -> dict:
    target = out / f"{symbol}.parquet"
    existing = read_existing(target)

    def limited_get(params: dict, request_headers: dict) -> dict:
        limiter.wait()
        return get_json(params, request_headers)

    fresh = fetch_chunk([symbol], resume_from(existing, start), end, TIMEFRAME, ADJUSTMENT, FEED, headers,
                        limited_get, pause=0)
    parts = [p for p in (existing, fresh) if p is not None and len(p)]
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=BAR_COLUMNS)
    frame = frame.drop_duplicates(["ticker", "timestamp"], keep="first").sort_values("timestamp", ignore_index=True)
    frame.to_parquet(target, index=False)
    first = frame["timestamp"].min() if len(frame) else pd.NaT
    last = frame["timestamp"].max() if len(frame) else pd.NaT
    return {"symbol": symbol, "bars": len(frame), "first": first, "last": last}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="30-min bars from Alpaca (IEX feed); extends files already on disk.")
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=datetime.now(UTC).date().isoformat(), help="first day NOT included")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    headers = auth_headers(ENV_FILE)
    symbols = pd.read_csv(BARS_DIR / "symbols.csv")["symbol"].tolist()
    limiter = RateLimiter(REQUESTS_PER_MINUTE)
    print(f"{len(symbols)} symbols, feed={FEED}, adjustment={ADJUSTMENT}, {args.start} -> {args.end}")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(build_symbol, s, args.start, args.end, headers, limiter, out): s for s in symbols}
        for number, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if number % 25 == 0 or number == len(symbols):
                print(f"  {number}/{len(symbols)} symbols ready")
    summary = pd.DataFrame(results).sort_values("symbol")
    summary.to_csv(out.parent / "30Min_iex_summary.csv", index=False)
    empty = summary.loc[summary["bars"] == 0, "symbol"].tolist()
    print(f"Done: {int(summary['bars'].sum()):,} bars; symbols with no bars: {len(empty)} {empty}")


if __name__ == "__main__":
    main()
