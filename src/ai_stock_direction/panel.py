from pathlib import Path

import numpy as np
import pandas as pd

from .cleaning import drop_untraded_days
from .config import DATA_PROCESSED, DATA_RAW
from .features import add_price_features
from .universe import AI_COMPANIES, MARKET

NEW_YORK = "America/New_York"
BARS = DATA_RAW / "bars"
MEMBERSHIP = DATA_RAW / "membership"
START = "2020-01-01"
FAR_FUTURE = pd.Timestamp("2262-01-01")
MATCH_TOLERANCE, MATCH_SHARE = 0.01, 0.95
GAP_DAYS = 5
BAR_RENAMED = DATA_RAW / "bars_renamed"
BAD_SYMBOL_HISTORY = {"PARA": "Alpaca's PARA bars belong to another security; Paramount Global 2022-02 to 2025-08 "
                              "is not available under any symbol"}
SESSION_FIRST, SESSION_LAST = "09:30", "15:30"
CHATGPT, DEEPSEEK, SAASPOCALYPSE, ANT_IPO = "2022-11-30", "2025-01-27", "2026-02-03", "2026-11-19"
HUANG_RESIGNS = "2026-11-12"
PERIODS = [("COVID 2020", "2020-01-01", "2020-12-31"), ("Bull 2021", "2021-01-01", "2021-12-31"),
           ("Bear 2022", "2022-01-01", "2022-11-29"), ("AI boom", "2022-11-30", "2026-12-31")]

FEATURE_GROUPS = {
    "stock price": ["ret_1d", "ret_5d", "ret_20d", "ret_60d", "dist_ma50", "dist_high_60d", "rsi_14", "gap_1d",
                    "range_1d", "vol_20d"],
    "stock trading activity": ["volume_ratio_20d", "dollar_volume_20d"],
    "stock vs its sector": ["sector_rel_ret_5d", "sector_rel_ret_20d"],
    "whole market": ["mkt_ret_1d", "mkt_ret_5d", "mkt_ret_20d", "vix", "vix_change_5d", "breadth_ma50"],
    "calendar": ["day_of_week"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]
SHARE_CLASSES = {"GOOGL": "GOOG"}
CRASH_DROP, CRASH_SPACING = -0.20, 20
PANIC_DROP, PANIC_TOP, RECOVERY_LIMIT = -0.15, 20, 252
CRASH_HORIZONS = {"1 week": 5, "1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}
TARGETS = ["y_up_1d", "y_up_5d", "y_beat_median_5d"]


def load_daily(adjustment: str = "all", folder: Path = BARS) -> pd.DataFrame:
    frame = pd.concat([pd.read_parquet(p) for p in sorted((folder / f"1Day_{adjustment}").glob("*.parquet"))],
                      ignore_index=True)
    frame["date"] = frame["timestamp"].dt.tz_convert(NEW_YORK).dt.strftime("%Y-%m-%d")
    frame["ticker"] = frame["ticker"].astype(str)
    return frame.drop(columns="timestamp").sort_values(["ticker", "date"], ignore_index=True)


def load_intraday(folder: Path = BARS / "30Min_iex", symbols: list[str] | None = None) -> pd.DataFrame:
    paths = sorted(folder.glob("*.parquet"))
    if symbols is not None:
        paths = [p for p in paths if p.stem in set(symbols)]
    parts = [part for part in (pd.read_parquet(p) for p in paths) if len(part)]
    frame = pd.concat(parts, ignore_index=True)
    frame["ticker"] = frame["ticker"].astype(str)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(NEW_YORK)
    return frame.sort_values(["ticker", "timestamp"], ignore_index=True)


def load_membership(folder: Path = MEMBERSHIP) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (pd.read_parquet(folder / "companies.parquet"), pd.read_parquet(folder / "intervals.parquet"),
            pd.read_parquet(folder / "snapshots.parquet"))


def load_vix(path: Path = DATA_RAW / "vix.parquet") -> pd.DataFrame:
    vix = pd.read_parquet(path)
    vix["date"] = vix["date"].dt.strftime("%Y-%m-%d")
    return vix


def calendar_of(daily: pd.DataFrame) -> np.ndarray:
    return np.array(sorted(daily.loc[daily["ticker"] == MARKET, "date"].unique()))


def company_info(companies: pd.DataFrame) -> pd.DataFrame:
    info = companies[["ticker", "download_symbol", "security", "gics_sector", "gics_sub_industry"]].copy()
    key = info["download_symbol"].where(info["download_symbol"].isin(list(AI_COMPANIES)), info["ticker"])
    key = key.replace(SHARE_CLASSES)
    info["is_ai"] = key.isin(list(AI_COMPANIES))
    info["ai_layer"] = key.map(AI_COMPANIES)
    return info.rename(columns={"ticker": "member_ticker", "download_symbol": "company"})


def price_match(old_raw: pd.DataFrame, new_raw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    a = old_raw.set_index("date")["close"]
    b = new_raw.set_index("date")["close"]
    inside = [d for d in a.index.intersection(b.index) if start <= pd.Timestamp(d) < end]
    if not inside:
        return np.nan
    return float((np.abs(a[inside] / b[inside] - 1) < MATCH_TOLERANCE).mean())


def resolve_sources(companies: pd.DataFrame, intervals: pd.DataFrame, raw: pd.DataFrame,
                    raw_old: pd.DataFrame) -> pd.DataFrame:
    symbol_of = dict(zip(companies["ticker"], companies["download_symbol"], strict=True))
    has_old = set(raw_old["ticker"])
    rows = []
    for ticker, start, end in zip(intervals["ticker"], intervals["start"], intervals["end"], strict=True):
        new = symbol_of.get(ticker, ticker)
        stop = end if pd.notna(end) else FAR_FUTURE
        if ticker in BAD_SYMBOL_HISTORY:
            rows.append((ticker, new, start, end, None, np.nan, "dropped: " + BAD_SYMBOL_HISTORY[ticker]))
            continue
        if new == ticker:
            rows.append((ticker, new, start, end, ticker, np.nan, "own symbol"))
            continue
        old_bars = raw_old[raw_old["ticker"] == ticker]
        old_inside = pd.to_datetime(old_bars["date"]).between(start, stop, inclusive="left").sum()
        match = price_match(old_bars, raw[raw["ticker"] == new], start, stop)
        if match >= MATCH_SHARE:
            rows.append((ticker, new, start, end, new, match, "history joined under the new symbol"))
        elif ticker in has_old and old_inside > 0:
            rows.append((ticker, new, start, end, ticker, match, "new symbol is another security here: old used"))
        else:
            rows.append((ticker, new, start, end, new, match, "old symbol has no bars: new used"))
    return pd.DataFrame(rows, columns=["member_ticker", "new_symbol", "start", "end", "series", "price_match",
                                       "decision"])


def series_start(sources: pd.DataFrame) -> dict[str, pd.Timestamp]:
    split = set(sources.loc[sources["decision"].str.contains("old used"), "new_symbol"])
    own = sources[sources["series"].isin(split) & (sources["member_ticker"] == sources["series"])]
    return own.groupby("series")["start"].min().to_dict()


def member_days(sources: pd.DataFrame, calendar: np.ndarray) -> pd.DataFrame:
    days = pd.to_datetime(pd.Series(calendar))
    rows = []
    for ticker, start, end, series in sources[["member_ticker", "start", "end", "series"]].itertuples(index=False):
        if series is None or pd.isna(series):
            continue
        inside = (days >= start) & (days < (end if pd.notna(end) else FAR_FUTURE))
        rows.append(pd.DataFrame({"ticker": series, "member_ticker": ticker, "date": calendar[inside.to_numpy()]}))
    return pd.concat(rows, ignore_index=True).drop_duplicates(["ticker", "date"], ignore_index=True)


def index_size(snapshots: pd.DataFrame, intervals: pd.DataFrame, calendar: np.ndarray) -> pd.DataFrame:
    days = pd.to_datetime(pd.Series(calendar))
    size = [int(((intervals["start"] <= d) & (intervals["end"].isna() | (intervals["end"] > d))).sum()) for d in days]
    return pd.DataFrame({"date": days, "members": size})


def changes_per_year(intervals: pd.DataFrame, start: str = START) -> pd.DataFrame:
    added = intervals.loc[intervals["start"] >= start, "start"].dt.year.value_counts()
    removed = intervals.loc[intervals["end"].notna() & (intervals["end"] >= start), "end"].dt.year.value_counts()
    return pd.DataFrame({"added": added, "removed": removed}).fillna(0).astype(int).sort_index()


def peer_mean(values: pd.Series, groups: list[pd.Series]) -> pd.Series:
    total = values.groupby(groups).transform("sum")
    count = values.groupby(groups).transform("count")
    own = values.fillna(0)
    others = (count - values.notna().astype(int)).replace(0, np.nan)
    return (total - own) / others


def restart_after_gaps(bars: pd.DataFrame, calendar: np.ndarray) -> pd.Series:
    position = bars["date"].map({day: i for i, day in enumerate(calendar)})
    gap = position.groupby(bars["ticker"]).diff() > GAP_DAYS
    new_segment = gap | bars["segment"].ne(bars.groupby("ticker")["segment"].shift(1))
    return new_segment.astype(int).groupby(bars["ticker"]).cumsum()


def rolling_by(bars: pd.DataFrame, values: pd.Series, window: int, how: str) -> pd.Series:
    return values.groupby([bars["ticker"], bars["segment"]]).transform(lambda s: getattr(s.rolling(window), how)())


def add_more_price_features(bars: pd.DataFrame) -> pd.DataFrame:
    by_segment = bars.groupby(["ticker", "segment"])["close"]
    close = bars["close"]
    previous = by_segment.shift(1)
    bars["ret_60d"] = close / by_segment.shift(60) - 1
    bars["dist_high_60d"] = close / rolling_by(bars, close, 60, "max") - 1
    change = close - previous
    gain = rolling_by(bars, change.clip(lower=0), 14, "mean")
    loss = rolling_by(bars, (-change).clip(lower=0), 14, "mean")
    bars["rsi_14"] = 100 * gain / (gain + loss)
    bars["gap_1d"] = bars["open"] / previous - 1
    bars["range_1d"] = (bars["high"] - bars["low"]) / close
    bars["dollar_volume_20d"] = np.log10(rolling_by(bars, bars["traded_value"], 20, "mean"))
    return bars


def traded_value(bars: pd.DataFrame, raw: pd.DataFrame) -> np.ndarray:
    traded = raw.drop_duplicates(["ticker", "date"]).set_index(["ticker", "date"])
    value = traded["close"] * traded["volume"]
    return value.reindex(pd.MultiIndex.from_frame(bars[["ticker", "date"]])).to_numpy()


def repair_negative_adjustment(bars: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    traded = bars[["ticker", "date"]].merge(raw[["ticker", "date", "close"]].drop_duplicates(["ticker", "date"]),
                                            on=["ticker", "date"], how="left")["close"].to_numpy()
    repaired = []
    for ticker in bars.loc[bars["close"] <= 0, "ticker"].unique():
        rows = bars.index[bars["ticker"] == ticker]
        negative = rows[bars.loc[rows, "close"].to_numpy() <= 0]
        last = negative.max()
        before = rows[rows <= last]
        if len(negative) != len(before) or np.isnan(traded[last]):
            continue
        factor = bars.at[last, "close"] / traded[last]
        bars.loc[before, ["open", "high", "low", "close"]] = bars.loc[before, ["open", "high", "low", "close"]] / factor
        repaired.append(f"{ticker} before {bars.at[last, 'date']} (factor {factor:.3f})")
    return bars, repaired


def build_daily_panel(daily: pd.DataFrame, raw: pd.DataFrame, sources: pd.DataFrame, info: pd.DataFrame,
                      vix: pd.DataFrame, calendar: np.ndarray, start: str = START) -> tuple[pd.DataFrame, dict]:
    members = member_days(sources, calendar)
    tickers = set(members["ticker"]) | {MARKET}
    bars = daily[daily["ticker"].isin(tickers)].drop_duplicates(["ticker", "date"])
    funnel = {"bars downloaded for the S&P members + SPY": len(bars)}
    cut = series_start(sources)
    too_early = bars["ticker"].map(cut).notna() & (pd.to_datetime(bars["date"]) < bars["ticker"].map(cut))
    bars = bars[~too_early].sort_values(["ticker", "date"], ignore_index=True)
    funnel["after cutting another company's history under a reused symbol"] = len(bars)
    bars, repaired = repair_negative_adjustment(bars, raw)
    bars, untraded, adjustment_errors = drop_untraded_days(bars, raw, restart_after_halts=False)
    funnel["after removing untraded days (zero volume, frozen price)"] = len(bars)
    bars["segment"] = restart_after_gaps(bars, calendar)
    bars["traded_value"] = traded_value(bars, raw)

    bars = add_more_price_features(add_price_features(bars))
    bars["fwd_ret_1d"] = bars.groupby(["ticker", "segment"])["close"].shift(-1) / bars["close"] - 1
    spy = bars[bars["ticker"] == MARKET].set_index("date")
    for days in (1, 5, 20):
        bars[f"mkt_ret_{days}d"] = bars["date"].map(spy[f"ret_{days}d"])
    bars = bars[bars["ticker"] != MARKET]

    panel = bars.merge(members, on=["ticker", "date"], how="inner")
    funnel["only days while the company was in the S&P 500"] = len(panel)
    panel = panel[panel["date"] >= start]
    funnel[f"from {start}"] = len(panel)

    panel = panel.merge(info.drop(columns="gics_sub_industry"), on="member_ticker", how="left")
    panel["sector_rel_ret_5d"] = panel["ret_5d"] - peer_mean(panel["ret_5d"], [panel["date"], panel["gics_sector"]])
    panel["sector_rel_ret_20d"] = panel["ret_20d"] - peer_mean(panel["ret_20d"],
                                                                [panel["date"], panel["gics_sector"]])
    vix_by_day = vix.set_index("date")["vix_close"].astype(float)
    panel["vix"] = panel["date"].map(vix_by_day)
    panel["vix_change_5d"] = panel["date"].map(vix_by_day / vix_by_day.shift(5) - 1)
    panel["breadth_ma50"] = (panel["dist_ma50"] > 0).groupby(panel["date"]).transform("mean")
    panel["day_of_week"] = pd.to_datetime(panel["date"]).dt.dayofweek
    panel[FEATURES] = panel[FEATURES].replace([np.inf, -np.inf], np.nan)
    panel = panel.dropna(subset=FEATURES)
    funnel["with full feature history"] = len(panel)
    panel = panel.dropna(subset=["fwd_ret_5d"])
    funnel["with a known 5-day future (final)"] = len(panel)

    panel["y_up_1d"] = (panel["fwd_ret_1d"] > 0).astype(int)
    panel["y_up_5d"] = (panel["fwd_ret_5d"] > 0).astype(int)
    median = panel.groupby("date")["fwd_ret_5d"].transform("median")
    panel["y_beat_median_5d"] = (panel["fwd_ret_5d"] > median).astype(int)
    panel["block"] = panel["date"].map({day: i for i, day in enumerate(calendar)}) // 5
    panel["period"] = period_label(panel["date"])
    columns = ["ticker", "member_ticker", "company", "security", "gics_sector", "is_ai", "ai_layer", "date", "period",
               "block", *FEATURES, "fwd_ret_1d", "fwd_ret_5d", *TARGETS]
    meta = {"funnel": funnel, "untraded_days_removed": untraded, "adjustment_errors": adjustment_errors,
            "negative_adjustment_repaired": repaired}
    return panel[columns].reset_index(drop=True), meta


def build_from_disk(start: str = START) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    daily = pd.concat([load_daily("all"), load_daily("all", BAR_RENAMED)], ignore_index=True)
    raw = pd.concat([load_daily("raw"), load_daily("raw", BAR_RENAMED)], ignore_index=True)
    companies, intervals, _ = load_membership()
    calendar = calendar_of(daily)
    sources = resolve_sources(companies, intervals, raw, load_daily("raw", BAR_RENAMED))
    panel, meta = build_daily_panel(daily, raw, sources, company_info(companies), load_vix(), calendar, start)
    return panel, meta, sources


def period_label(dates: pd.Series) -> pd.Series:
    labels = pd.Series(pd.NA, index=dates.index, dtype="string")
    for name, first, last in PERIODS:
        labels[(dates >= first) & (dates <= last)] = name
    return labels


def regular_session(intraday: pd.DataFrame) -> pd.DataFrame:
    clock = intraday["timestamp"].dt.strftime("%H:%M")
    return intraday[(clock >= SESSION_FIRST) & (clock <= SESSION_LAST)].copy()


def intraday_returns(session: pd.DataFrame, minutes: int) -> pd.DataFrame:
    bars = session[["ticker", "timestamp", "open", "close"]].copy()
    bars["day"] = bars["timestamp"].dt.strftime("%Y-%m-%d")
    if minutes != 30:
        start = bars["timestamp"].dt.normalize() + pd.Timedelta(hours=9, minutes=30)
        bucket = ((bars["timestamp"] - start) // pd.Timedelta(minutes=minutes)).astype(int)
        bars = (bars.assign(bucket=bucket).groupby(["ticker", "day", "bucket"], sort=True)
                .agg(timestamp=("timestamp", "first"), close=("close", "last"), parts=("close", "size"))
                .reset_index())
        bars = bars[bars["parts"] == minutes // 30].drop(columns=["bucket", "parts"])
    bars = bars.sort_values(["ticker", "timestamp"], ignore_index=True)
    step = bars.groupby(["ticker", "day"])["timestamp"].diff()
    previous = bars.groupby(["ticker", "day"])["close"].shift(1)
    bars["ret"] = (bars["close"] / previous - 1).where(step == pd.Timedelta(minutes=minutes))
    following = bars.groupby(["ticker", "day"])["ret"].shift(-1)
    next_step = bars.groupby(["ticker", "day"])["timestamp"].diff(-1).abs()
    bars["fwd_ret"] = following.where(next_step == pd.Timedelta(minutes=minutes))
    return bars[["ticker", "day", "timestamp", "ret", "fwd_ret"]]


def non_overlapping_returns(panel: pd.DataFrame, days: int) -> pd.DataFrame:
    column = "fwd_ret_1d" if days == 1 else f"fwd_ret_{days}d"
    picked = panel if days == 1 else panel[panel["date"].isin(every_nth(panel, days))]
    frame = picked[["ticker", "date", column]].rename(columns={column: "fwd_ret"}).sort_values(["ticker", "date"])
    frame["ret"] = frame.groupby("ticker")["fwd_ret"].shift(1)
    return frame


def every_nth(panel: pd.DataFrame, days: int) -> set[str]:
    dates = sorted(panel["date"].unique())
    return set(dates[::days])


def lag1_autocorrelation(returns: pd.DataFrame, min_pairs: int = 50) -> pd.Series:
    pairs = returns.dropna(subset=["ret", "fwd_ret"])
    counts = pairs.groupby("ticker").size()
    keep = pairs[pairs["ticker"].isin(counts[counts >= min_pairs].index)]
    return keep.groupby("ticker")[["ret", "fwd_ret"]].apply(lambda g: g["ret"].corr(g["fwd_ret"]))


def average_pairwise_correlation(panel: pd.DataFrame, window: str = "ME", min_days: int = 15) -> pd.Series:
    wide = panel.pivot_table(index="date", columns="ticker", values="ret_1d")
    wide.index = pd.to_datetime(wide.index)
    result = {}
    for month, block in wide.groupby(pd.Grouper(freq=window)):
        block = block.dropna(axis=1, thresh=min_days)
        if block.shape[1] < 20:
            continue
        corr = block.corr().to_numpy()
        upper = corr[np.triu_indices_from(corr, k=1)]
        result[month] = float(np.nanmean(upper))
    return pd.Series(result, name="avg_correlation")


def save_panel(panel: pd.DataFrame, name: str = "daily_panel.parquet") -> Path:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED / name
    panel.to_parquet(path, index=False)
    return path


def member_session(panel: pd.DataFrame) -> pd.DataFrame:
    session = regular_session(load_intraday(symbols=sorted(panel["ticker"].unique())))
    session["day"] = session["timestamp"].dt.strftime("%Y-%m-%d")
    days = panel[["ticker", "date"]].drop_duplicates().rename(columns={"date": "day"})
    return session.merge(days, on=["ticker", "day"], how="inner")


def iex_vs_sip(session: pd.DataFrame, raw: pd.DataFrame, since: str = "2026-06-01") -> pd.DataFrame:
    iex = (session[session["day"] >= since].groupby(["ticker", "day"])
           .agg(iex_volume=("volume", "sum"), iex_close=("close", "last"), bars=("close", "size")).reset_index())
    sip = raw.rename(columns={"date": "day", "volume": "sip_volume", "close": "sip_close"})
    both = iex.merge(sip[["ticker", "day", "sip_volume", "sip_close"]], on=["ticker", "day"], how="inner")
    both = both[(both["bars"] == 13) & (both["sip_volume"] > 0)]
    both["volume_share"] = both["iex_volume"] / both["sip_volume"]
    both["close_gap"] = both["iex_close"] / both["sip_close"] - 1
    return both


def forward_returns(daily: pd.DataFrame, horizons: dict[str, int]) -> dict[str, pd.DataFrame]:
    wide = daily.pivot_table(index="date", columns="ticker", values="close")
    return {name: wide.shift(-days) / wide - 1 for name, days in horizons.items()}


def crash_events(panel: pd.DataFrame, drop: float = CRASH_DROP, spacing: int = CRASH_SPACING) -> pd.DataFrame:
    candidates = panel.loc[panel["ret_5d"] <= drop, ["ticker", "security", "date", "ret_5d", "mkt_ret_5d", "is_ai"]]
    position = {day: i for i, day in enumerate(sorted(panel["date"].unique()))}
    kept, last_kept = [], {}
    for row in candidates.sort_values(["ticker", "date"]).itertuples(index=False):
        here = position[row.date]
        if here - last_kept.get(row.ticker, -10**9) >= spacing:
            kept.append(row)
            last_kept[row.ticker] = here
    events = pd.DataFrame(kept)
    events["kind"] = np.where(events["mkt_ret_5d"] <= -0.10, "whole market fell", "stock fell alone")
    return events.reset_index(drop=True)


def attach_forward(events: pd.DataFrame, forward: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = events.copy()
    for name, wide in forward.items():
        stacked = wide.stack().rename(name).reset_index()
        out = out.merge(stacked, on=["date", "ticker"], how="left")
    return out


def size_rank(panel: pd.DataFrame) -> pd.Series:
    return panel.groupby("date")["dollar_volume_20d"].rank(ascending=False, method="first")


def others_mean(panel: pd.DataFrame, events: pd.DataFrame, column: str) -> pd.DataFrame:
    totals = panel.groupby(["date", "is_ai"])[column].agg(["sum", "count"]).unstack("is_ai")
    lookup = panel.set_index(["date", "ticker"])[column]
    own = lookup.reindex(pd.MultiIndex.from_frame(events[["date", "ticker"]])).fillna(0).to_numpy()
    out = pd.DataFrame(index=events.index)
    for flag, name in [(True, "AI others"), (False, "rest")]:
        total = totals[("sum", flag)].reindex(events["date"]).to_numpy()
        count = totals[("count", flag)].reindex(events["date"]).to_numpy()
        mine = (events["is_ai"] == flag).to_numpy()
        out[name] = (total - own * mine) / (count - mine)
    return out


def panic_weeks(panel: pd.DataFrame, drop: float = PANIC_DROP, top: int = PANIC_TOP) -> pd.DataFrame:
    big = panel[size_rank(panel) <= top]
    events = crash_events(big, drop=drop).drop(columns="kind")
    spill = others_mean(panel, events, "ret_5d")
    events["AI others 5d"], events["rest 5d"] = spill["AI others"], spill["rest"]
    events["kind"] = np.where(events["mkt_ret_5d"] <= -0.10, "whole market fell", "stock fell alone")
    return events


def recovery_days(daily: pd.DataFrame, events: pd.DataFrame, limit: int = RECOVERY_LIMIT) -> pd.Series:
    wide = daily.pivot_table(index="date", columns="ticker", values="close")
    position = {day: i for i, day in enumerate(wide.index)}
    days = []
    for row in events.itertuples(index=False):
        i = position[row.date]
        before = wide[row.ticker].iloc[i - 5]
        after = wide[row.ticker].iloc[i + 1: i + 1 + limit].to_numpy()
        hit = np.flatnonzero(after >= before)
        if len(hit):
            days.append(float(hit[0] + 1))
        elif len(after) < limit:
            days.append(np.nan)
        else:
            days.append(np.inf)
    return pd.Series(days, index=events.index, name="days to recover")


def recovery_label(days: pd.Series) -> pd.Series:
    bins = [0, 21, 63, 252, np.inf]
    labels = ["within 1 month", "1–3 months", "3–12 months", "not within a year"]
    label = pd.cut(days, bins=bins, labels=labels).astype(object)
    return label.where(days.notna(), "too recent to tell")


def event_paths(panel: pd.DataFrame, daily: pd.DataFrame, events: pd.DataFrame, before: int = 5,
                after: int = 60) -> pd.DataFrame:
    wide = daily.pivot_table(index="date", columns="ticker", values="close")
    dates = wide.index
    sums = panel.groupby(["date", "is_ai"])["ret_1d"].agg(["sum", "count"]).unstack("is_ai").reindex(dates)
    own_ret = panel.pivot_table(index="date", columns="ticker", values="ret_1d").reindex(dates)
    rows = []
    for number, row in enumerate(events.itertuples(index=False)):
        i = dates.get_loc(row.date)
        window = dates[i - before: i + after + 1]
        if len(window) < before + after + 1:
            continue
        rel = np.arange(-before, after + 1)
        stock = wide.loc[window, row.ticker] / wide.loc[window[0], row.ticker] - 1
        own = own_ret.loc[window, row.ticker].fillna(0).to_numpy() if row.ticker in own_ret else np.zeros(len(window))
        paths = {"stock": stock.to_numpy()}
        for flag, name in [(True, "AI others"), (False, "rest")]:
            mine = flag == row.is_ai
            daily_mean = (sums.loc[window, ("sum", flag)].to_numpy() - own * mine) / (
                sums.loc[window, ("count", flag)].to_numpy() - mine)
            daily_mean[0] = 0.0
            paths[name] = np.cumprod(1 + np.nan_to_num(daily_mean)) - 1
        for name, values in paths.items():
            rows.append(pd.DataFrame({"event": number, "day": rel, "series": name, "return": values}))
    return pd.concat(rows, ignore_index=True)


def yearly_returns(daily: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    spy = daily[daily["ticker"] == MARKET].set_index("date")["close"]
    spy_ret = spy.groupby(spy.index.str[:4]).last().pct_change()
    spy_ret = spy_ret[spy_ret.index >= panel["date"].min()[:4]]
    equal = panel.groupby("date")["ret_1d"].mean()
    equal_ret = (1 + equal).groupby(equal.index.str[:4]).prod() - 1
    return pd.DataFrame({"S&P 500 (SPY)": spy_ret, "average stock (equal weight)": equal_ret}) * 100
