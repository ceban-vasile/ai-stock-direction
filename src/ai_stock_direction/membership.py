import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd

from .config import DATA_RAW
from .sp500 import ConstituentsTable

FJA_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
           "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGE = "List of S&P 500 companies"
USER_AGENT = "sp500-research-notebook/0.1 (academic project; Python urllib)"
OUT = DATA_RAW / "membership"

HEADER_ALIASES = {
    "symbol": "ticker", "ticker symbol": "ticker",
    "security": "security", "company": "security",
    "gics sector": "gics_sector",
    "gics sub industry": "gics_sub_industry", "gics sub-industry": "gics_sub_industry",
    "cik": "cik",
    "date first added": "date_added", "date added": "date_added",
}


MAX_TRIES = 8


def retry_wait(error: OSError, attempt: int) -> float:
    if isinstance(error, urllib.error.HTTPError) and error.code == 429:
        header = error.headers.get("Retry-After", "")
        return float(header) if header.isdigit() else min(30 * attempt, 300)
    return min(2 ** attempt, 60)


def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500 or attempt == MAX_TRIES:
                raise
            wait = retry_wait(error, attempt)
        except OSError as error:
            if attempt == MAX_TRIES:
                raise
            wait = retry_wait(error, attempt)
        print(f"    waiting {wait:.0f} s before trying again")
        time.sleep(wait)
    raise RuntimeError("unreachable")


def wiki_api(**params: str | int) -> dict:
    params = {**params, "format": "json", "formatversion": 2}
    return json.loads(http_get(WIKI_API + "?" + urllib.parse.urlencode(params)))


def normalize_ticker(symbol: str) -> str:
    return symbol.strip().upper().replace("-", ".")


def load_fja_snapshots(csv_text: str, start: str) -> pd.DataFrame:
    raw = pd.read_csv(StringIO(csv_text))
    raw["date"] = pd.to_datetime(raw["date"])
    first = raw.loc[raw["date"] <= start, "date"].max()
    kept = raw[raw["date"] >= (first if pd.notna(first) else raw["date"].min())]
    rows = [(day, normalize_ticker(t)) for day, tickers in zip(kept["date"], kept["tickers"], strict=True)
            for t in tickers.split(",") if t.strip()]
    return pd.DataFrame(rows, columns=["date", "ticker"]).assign(source="fja05680")


def parse_wiki_table(html: str) -> pd.DataFrame:
    table = ConstituentsTable()
    table.feed(html)
    if not table.rows:
        return pd.DataFrame(columns=["ticker", "security", "gics_sector", "gics_sub_industry", "cik", "date_added"])
    header, *rows = table.rows
    names = [HEADER_ALIASES.get(h.strip().lower()) for h in header]
    records = [{name: cell for name, cell in zip(names, row, strict=True) if name}
               for row in rows if len(row) == len(header)]
    frame = pd.DataFrame(records)
    for column in ["ticker", "security", "gics_sector", "gics_sub_industry", "cik", "date_added"]:
        if column not in frame:
            frame[column] = pd.NA
    frame["ticker"] = frame["ticker"].map(normalize_ticker)
    frame["cik"] = pd.to_numeric(frame["cik"], errors="coerce").astype("Int64")
    return frame[["ticker", "security", "gics_sector", "gics_sub_industry", "cik", "date_added"]]


def wiki_revision_at(moment: pd.Timestamp) -> tuple[int, pd.Timestamp] | None:
    data = wiki_api(action="query", prop="revisions", titles=WIKI_PAGE, rvlimit=1, rvdir="older",
                    rvstart=moment.strftime("%Y-%m-%dT%H:%M:%SZ"), rvprop="ids|timestamp")
    revisions = data["query"]["pages"][0].get("revisions")
    if not revisions:
        return None
    return revisions[0]["revid"], pd.Timestamp(revisions[0]["timestamp"]).tz_localize(None)


def wiki_snapshot(moment: pd.Timestamp) -> pd.DataFrame:
    found = wiki_revision_at(moment)
    if found is None:
        return pd.DataFrame()
    revid, stamp = found
    html = wiki_api(action="parse", oldid=revid, prop="text")["parse"]["text"]
    frame = parse_wiki_table(html)
    return frame.assign(date=moment.normalize(), revision_id=revid, revision_time=stamp)


def collect_wiki(moments: list[pd.Timestamp], cache: Path, pause: float = 3.0) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for moment in moments:
        path = cache / f"{moment.date()}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
        else:
            frame = wiki_snapshot(moment)
            frame.to_parquet(path, index=False)
            time.sleep(pause)
        print(f"  wikipedia {moment.date()}: {len(frame)} rows")
        if len(frame):
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def membership_intervals(snapshots: pd.DataFrame) -> pd.DataFrame:
    dates = sorted(snapshots["date"].unique())
    following = dict(zip(dates, dates[1:] + [pd.NaT], strict=True))
    present = snapshots.groupby("ticker")["date"].apply(lambda s: sorted(s.unique()))
    spells = []
    for ticker, days in present.items():
        start = previous = days[0]
        for day in days[1:]:
            if day != following[previous]:
                spells.append((ticker, start, following[previous]))
                start = day
            previous = day
        spells.append((ticker, start, following[previous]))
    return pd.DataFrame(spells, columns=["ticker", "start", "end"]).sort_values(["ticker", "start"], ignore_index=True)


def company_table(intervals: pd.DataFrame, wiki_rows: pd.DataFrame) -> pd.DataFrame:
    latest = (wiki_rows.sort_values("date").dropna(subset=["security"])
              .groupby("ticker").last()[["security", "gics_sector", "gics_sub_industry", "cik", "date"]]
              .rename(columns={"date": "wiki_last_seen"}))
    spells = intervals.groupby("ticker").agg(first_in_index=("start", "min"), last_in_index=("end", "max"),
                                             spells=("start", "size"))
    spells["in_index_now"] = intervals.groupby("ticker")["end"].apply(lambda s: s.isna().any())
    spells.loc[spells["in_index_now"], "last_in_index"] = pd.NaT
    companies = spells.join(latest, how="left").reset_index()

    last_ticker_of_cik = (companies.dropna(subset=["cik"])
                          .assign(order=lambda f: f["last_in_index"].fillna(pd.Timestamp("2262-01-01")))
                          .sort_values("order").groupby("cik")["ticker"].last())
    candidate = companies["cik"].map(last_ticker_of_cik).fillna(companies["ticker"])
    concurrent = [ticker != target and overlaps(intervals, ticker, target)
                  for ticker, target in zip(companies["ticker"], candidate, strict=True)]
    companies["download_symbol"] = candidate.where(~pd.Series(concurrent, index=companies.index), companies["ticker"])
    companies["renamed_to"] = companies["download_symbol"].where(companies["download_symbol"] != companies["ticker"])
    return companies.sort_values("ticker", ignore_index=True)


def overlaps(intervals: pd.DataFrame, first: str, second: str) -> bool:
    far = pd.Timestamp("2262-01-01")
    a = intervals[intervals["ticker"] == first]
    b = intervals[intervals["ticker"] == second]
    return any(s1 < e2 and s2 < e1
               for s1, e1 in zip(a["start"], a["end"].fillna(far), strict=True)
               for s2, e2 in zip(b["start"], b["end"].fillna(far), strict=True))


def monthly(start: str, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(start, end, freq="MS")) + [end]


def weekly(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(start + pd.Timedelta(days=7), end, freq="7D")) + [end]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build point-in-time S&P 500 membership and company table.")
    parser.add_argument("--start", default="2019-10-01", help="first day of interest, YYYY-MM-DD")
    parser.add_argument("--out", default=str(OUT))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()

    print("fja05680 snapshots")
    fja = load_fja_snapshots(http_get(FJA_URL).decode("utf-8"), args.start)
    fja_last = fja["date"].max()
    print(f"  {fja['date'].nunique()} snapshots, {fja['ticker'].nunique()} tickers, last {fja_last.date()}")

    print("Wikipedia monthly snapshots (names, sectors, CIK)")
    wiki_monthly = collect_wiki(monthly(args.start, today), out / "wiki_cache")
    print(f"Wikipedia weekly snapshots after {fja_last.date()} (membership gap)")
    wiki_gap = collect_wiki(weekly(fja_last, today), out / "wiki_cache")
    wiki_rows = pd.concat([wiki_monthly, wiki_gap], ignore_index=True).drop_duplicates(["date", "ticker"])

    boundary = wiki_rows.loc[wiki_rows["date"] == wiki_rows.loc[wiki_rows["date"] <= fja_last, "date"].max(), "ticker"]
    fja_at_last = set(fja.loc[fja["date"] == fja_last, "ticker"])
    print(f"  check at {fja_last.date()}: only fja05680 {sorted(fja_at_last - set(boundary))}, "
          f"only Wikipedia {sorted(set(boundary) - fja_at_last)}")
    gap = wiki_gap[wiki_gap["date"] > fja_last][["date", "ticker"]].assign(source="wikipedia")
    snapshots = pd.concat([fja, gap], ignore_index=True).sort_values(["date", "ticker"], ignore_index=True)
    intervals = membership_intervals(snapshots)
    companies = company_table(intervals, wiki_rows)

    snapshots.to_parquet(out / "snapshots.parquet", index=False)
    intervals.to_parquet(out / "intervals.parquet", index=False)
    wiki_rows.to_parquet(out / "wiki_rows.parquet", index=False)
    companies.to_parquet(out / "companies.parquet", index=False)

    print(f"\n{len(companies)} tickers were members at some point since {args.start}")
    print(f"  in the index now: {int(companies['in_index_now'].sum())}")
    print(f"  without a Wikipedia name: {int(companies['security'].isna().sum())}")
    print(f"  renamed (download under a newer symbol): {int(companies['renamed_to'].notna().sum())}")
    print(f"  distinct symbols to download: {companies['download_symbol'].nunique()}")
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
