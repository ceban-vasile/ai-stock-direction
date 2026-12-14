"""The 8 features and the target, one row per AI stock per trading day.

All per ticker and per segment (see cleaning.drop_untraded_days), in trading-day order,
using the adjusted close:

  ret_5d            close[t] / close[t-5] - 1
  ret_20d           close[t] / close[t-20] - 1
  dist_ma50         close[t] / mean(close[t-49..t]) - 1
  vol_20d           standard deviation of the last 20 daily returns
  volume_ratio_20d  volume[t] / mean(volume[t-20..t-1])
  mkt_ret_5d        ret_5d of SPY on the same day
  ai_peer_ret_5d    mean ret_5d of the other AI stocks that trade that day
  ai_layer          the company's layer of the AI supply chain

  fwd_ret_5d        close[t+5] / close[t] - 1   (never an input; used for the target and for P&L)
  y_up_5d           1 if fwd_ret_5d > 0, else 0 (an exact zero counts as 0)
"""

import numpy as np
import pandas as pd

from .cleaning import drop_untraded_days
from .config import FEATURES, HORIZON, TARGET
from .universe import MARKET

COLUMNS = ["ticker", "date", "ai_layer", *FEATURES, "fwd_ret_5d", TARGET, "block"]


def add_price_features(bars):
    """Features from a ticker's own prices. Bars must be sorted by ticker, then date, and have `segment`."""
    by_ticker = bars.groupby(["ticker", "segment"])
    close = bars["close"]
    bars["ret_1d"] = close / by_ticker["close"].shift(1) - 1
    bars["ret_5d"] = close / by_ticker["close"].shift(5) - 1
    bars["ret_20d"] = close / by_ticker["close"].shift(20) - 1
    bars["dist_ma50"] = close / by_ticker["close"].transform(lambda s: s.rolling(50).mean()) - 1
    bars["vol_20d"] = bars.groupby(["ticker", "segment"])["ret_1d"].transform(lambda s: s.rolling(20).std())
    previous_volume = by_ticker["volume"].transform(lambda s: s.shift(1).rolling(20).mean())
    bars["volume_ratio_20d"] = bars["volume"] / previous_volume
    bars["fwd_ret_5d"] = by_ticker["close"].shift(-HORIZON) / close - 1
    return bars


def peer_mean(values, days):
    """Mean of the other rows on the same day: (day sum - own) / (day count - 1)."""
    day_sum = values.groupby(days).transform("sum")
    day_count = values.groupby(days).transform("count")
    peers = np.where(values.notna(), (day_sum - values.fillna(0)) / (day_count - 1), day_sum / day_count)
    return pd.Series(peers, index=values.index).replace([np.inf, -np.inf], np.nan)


def build_dataset(adjusted, raw, companies, calendar):
    """The modelling table, all bars with features (before the history filter) and the row funnel."""
    ai = companies[companies["group"] == "ai"]
    layer_of = dict(zip(ai["ticker"], ai["ai_layer"], strict=True))

    downloaded = adjusted[adjusted["ticker"].isin(layer_of)]
    bars = downloaded.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    funnel = {"tickers": int(downloaded["ticker"].nunique()), "downloaded": len(downloaded),
              "after_duplicates": len(bars)}
    bars, funnel["untraded_days"], funnel["adjustment_errors"] = drop_untraded_days(bars, raw)
    funnel["after_untraded"] = len(bars)

    bars = add_price_features(bars)
    bars["ai_layer"] = bars["ticker"].map(layer_of)

    spy = adjusted[adjusted["ticker"] == MARKET].sort_values("date")
    market = pd.DataFrame({"date": spy["date"].to_numpy(),
                           "mkt_ret_5d": (spy["close"] / spy["close"].shift(5) - 1).to_numpy()})
    bars = bars.merge(market, on="date", how="left")
    bars["ai_peer_ret_5d"] = peer_mean(bars["ret_5d"], bars["date"])

    bars[FEATURES] = bars[FEATURES].replace([np.inf, -np.inf], np.nan)
    has_history = bars[FEATURES].notna().all(axis=1)
    funnel["after_warmup"] = int(has_history.sum())
    with_target = has_history & bars["fwd_ret_5d"].notna()
    funnel["final"] = int(with_target.sum())

    dataset = bars[with_target].copy()
    dataset[TARGET] = (dataset["fwd_ret_5d"] > 0).astype(int)
    # Blocks of 5 trading days: the unit of the clustered intervals (stats.clustered_share).
    position = {day: i for i, day in enumerate(calendar)}
    dataset["block"] = dataset["date"].map(position) // HORIZON
    return dataset[COLUMNS].reset_index(drop=True), bars, funnel


def comparison_group(adjusted, raw, companies, start_day):
    """5-day forward returns of the stocks the AI group is compared with (the other S&P 500 stocks, else SPY)."""
    others = set(companies.loc[companies["group"] == "other", "ticker"]) & set(adjusted["ticker"])
    if others:
        bars, label = adjusted[adjusted["ticker"].isin(others)], f"Other S&P 500 stocks ({len(others)})"
    else:
        bars, label = adjusted[adjusted["ticker"] == MARKET], "SPY (the market)"
    bars = bars.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    bars, untraded, errors = drop_untraded_days(bars, raw)
    bars["fwd_ret_5d"] = bars.groupby(["ticker", "segment"])["close"].shift(-HORIZON) / bars["close"] - 1
    bars = bars[bars["fwd_ret_5d"].notna() & (bars["date"] >= start_day)]
    return bars[["ticker", "date", "fwd_ret_5d"]], label, {"untraded_days": untraded, "adjustment_errors": errors}
