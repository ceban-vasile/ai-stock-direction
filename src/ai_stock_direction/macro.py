import argparse
from io import StringIO
from pathlib import Path

import pandas as pd

from .config import DATA_RAW
from .membership import http_get

VIX_CSV = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
OUT = DATA_RAW / "vix.parquet"


def parse_vix(csv_text: str, start: str) -> pd.DataFrame:
    frame = pd.read_csv(StringIO(csv_text))
    frame.columns = [c.strip().lower() for c in frame.columns]
    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y")
    frame = frame.rename(columns={c: f"vix_{c}" for c in ["open", "high", "low", "close"]})
    return frame[frame["date"] >= start].sort_values("date", ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the daily VIX history from Cboe.")
    parser.add_argument("--start", default="2019-10-01")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    vix = parse_vix(http_get(VIX_CSV).decode("utf-8"), args.start)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    vix.to_parquet(args.out, index=False)
    print(f"VIX: {len(vix)} days, {vix['date'].min().date()} to {vix['date'].max().date()} -> {args.out}")


if __name__ == "__main__":
    main()
