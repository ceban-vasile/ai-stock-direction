"""Loading the raw bars, checking them and removing days without real trading."""

import numpy as np
import pandas as pd

from .config import ADJUSTMENT_GAP, BIG_DAILY_MOVE, DATA_RAW, FROZEN_DAYS, SPLIT_GAP
from .universe import MARKET


def load_bars(folder=DATA_RAW):
    """Adjusted bars, raw bars and the company list written by the collect step."""
    adjusted = pd.read_csv(folder / "bars_adjusted.csv", dtype={"ticker": str, "date": str})
    raw = pd.read_csv(folder / "bars_raw.csv", dtype={"ticker": str, "date": str})
    companies = pd.read_csv(folder / "companies.csv", dtype=str, keep_default_na=False)
    return adjusted, raw, companies


def trading_calendar(adjusted):
    """SPY trades every day the market is open, so its dates are the calendar."""
    return np.array(sorted(adjusted.loc[adjusted["ticker"] == MARKET, "date"].unique()))


def check_raw_bars(raw, tickers, calendar):
    """Counts of the problems a raw bar file can have, for the given tickers."""
    bars = raw[raw["ticker"].isin(tickers)]
    cal = pd.Index(calendar)
    missing, extra = {}, {}
    for ticker, group in bars.groupby("ticker"):
        days = pd.Index(group["date"].unique())
        span = cal[(cal >= group["date"].min()) & (cal <= group["date"].max())]
        if len(span.difference(days)):
            missing[ticker] = len(span.difference(days))
        if len(days.difference(cal)):
            extra[ticker] = len(days.difference(cal))
    out_of_range = (
        (bars["high"] < bars["low"])
        | (bars["open"] > bars["high"]) | (bars["open"] < bars["low"])
        | (bars["close"] > bars["high"]) | (bars["close"] < bars["low"])
    )
    return {
        "rows": len(bars),
        "duplicate_rows": int(bars.duplicated(["ticker", "date"]).sum()),
        "missing_days_inside_history": int(sum(missing.values())),
        "missing_days_by_ticker": missing,
        "days_not_in_spy_calendar": int(sum(extra.values())),
        "bars_outside_own_range": int(out_of_range.sum()),
        "zero_volume_days": int((bars["volume"] <= 0).sum()),
    }


def daily_moves(adjusted, raw, tickers):
    """Days with a daily move beyond ±20% (to check against news) and split days (raw and adjusted disagree)."""
    def with_return(frame, name):
        frame = frame[frame["ticker"].isin(tickers)].sort_values(["ticker", "date"]).copy()
        frame[name] = frame["close"] / frame.groupby("ticker")["close"].shift(1) - 1
        return frame[["ticker", "date", name]]

    moves = with_return(adjusted, "adjusted_ret_1d").merge(with_return(raw, "raw_ret_1d"), on=["ticker", "date"])
    big = moves[moves["adjusted_ret_1d"].abs() > BIG_DAILY_MOVE].copy()
    splits = moves[(moves["raw_ret_1d"] - moves["adjusted_ret_1d"]).abs() > SPLIT_GAP].copy()
    return big, splits


def adjustment_errors(bars, raw):
    """Days where Alpaca's adjusted daily move is bigger than the move as traded.

    A correct adjustment (split, dividend, spin-off) only ever makes a day's move
    smaller. Found in the comparison group only, mostly on spin-off and merger days:
    SW 2016-05-16, APTV 2017-12-05, EQT 2018-11-13, IR 2020-03-02, RTX 2020-04-03,
    IP 2026-12-07. Bars must be sorted by ticker, then date, with a default index.
    """
    traded = bars[["ticker", "date"]].merge(raw[["ticker", "date", "close"]].drop_duplicates(["ticker", "date"]),
                                            on=["ticker", "date"], how="left")["close"]
    traded.index = bars.index
    adjusted_ret = bars["close"] / bars.groupby("ticker")["close"].shift(1) - 1
    traded_ret = traded / traded.groupby(bars["ticker"]).shift(1) - 1
    return (adjusted_ret.abs() - traded_ret.abs()) > ADJUSTMENT_GAP


def drop_untraded_days(bars, raw, restart_after_halts=True):
    """Remove days without real trading and start a new stretch of history after them.

    A day is not a real trading day when
      - its volume is zero (SMCI while delisted from Nasdaq, NBIS while suspended), or
      - its close is the same 5 or more days in a row (a frozen price), or
      - its adjusted close is not positive (a broken adjustment).
    History also starts again on a day where the adjustment is wrong (see
    adjustment_errors); that day is kept, but no return reaches back across it.

    Adds a `segment` column: every feature is computed per (ticker, segment), so no
    return, average or target reaches across a gap. Bars must be sorted by ticker,
    then date, with a default index.

    With restart_after_halts=False a short halt (zero volume, price not frozen) is removed
    without a restart, so the next return is measured from the last real trade.

    Returns the kept bars, the number of days removed and the wrong-adjustment days.
    """
    same_as_before = bars["close"].eq(bars.groupby("ticker")["close"].shift(1))
    run = (~same_as_before).cumsum()
    run_length = same_as_before.groupby(run).transform("sum") + 1
    frozen = run_length >= FROZEN_DAYS
    not_positive = bars["close"] <= 0
    untraded = (bars["volume"] <= 0) | not_positive | frozen
    broken = adjustment_errors(bars, raw) & ~untraded
    restart = untraded if restart_after_halts else (not_positive | frozen)
    bars["segment"] = (restart | broken).astype(int).groupby(bars["ticker"]).cumsum()
    errors = [f"{t} {d}" for t, d in zip(bars.loc[broken, "ticker"], bars.loc[broken, "date"], strict=True)]
    return bars[~untraded].copy(), int(untraded.sum()), errors
