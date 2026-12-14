"""Clean the bars, build the dataset and write the EDA numbers and charts.

    python -m ai_stock_direction.eda

Reads data/raw/ (written by the collect step). Writes:
  data/processed/dataset.csv  one row per AI stock per trading day: 8 features + target
  reports/eda_summary.md      every number, readable
  reports/eda_summary.json    the same numbers, for code
  reports/big_moves.csv       daily moves larger than ±20%, to check against news
  reports/split_check.csv     days where raw and adjusted prices disagree (splits)
  reports/figures/*.png       the EDA charts
"""

import json
import sys

import numpy as np
import pandas as pd

from . import charts
from .cleaning import check_raw_bars, daily_moves, load_bars, trading_calendar
from .config import DATA_PROCESSED, DATA_RAW, EXAMPLE_DAY, EXAMPLE_TICKER, FEATURES, FIGURES, HORIZON, REPORTS, TARGET
from .features import build_dataset, comparison_group
from .report import write_markdown
from .stats import clustered_share, describe_returns, move_buckets, period_of
from .universe import LAYERS


def _interval(frame):
    p, low, high = clustered_share(frame[TARGET], frame["block"])
    return {"share_up": p, "low": low, "high": high}


def by_company_and_layer(dataset):
    per_company = pd.DataFrame([
        {"ticker": ticker, "ai_layer": group["ai_layer"].iloc[0], "rows": len(group), **_interval(group)}
        for ticker, group in dataset.groupby("ticker")
    ]).sort_values("share_up", ascending=False)
    per_layer = {}
    for layer in LAYERS:
        group = dataset[dataset["ai_layer"] == layer]
        per_layer[layer] = {"companies": int(group["ticker"].nunique()), "rows": len(group), **_interval(group)}
    return per_company, per_layer


def by_quintile(dataset, features=("ret_5d", "ai_peer_ret_5d", "vol_20d")):
    """P(up) in 5 equal-size groups of each feature."""
    result = {}
    for feature in features:
        groups = pd.qcut(dataset[feature], 5, labels=False)
        result[feature] = [{"quintile": q + 1, "rows": int((groups == q).sum()), **_interval(dataset[groups == q])}
                           for q in range(5)]
    return result


def by_period(frames, last_year):
    rows = []
    for name, frame in frames:
        periods, labels = period_of(frame["date"], last_year)
        for label in labels:
            buckets = move_buckets(frame.loc[periods == label, "fwd_ret_5d"])
            rows.append({"group": name, "period": label, "rows": int((periods == label).sum()), "buckets": buckets,
                         "big_moves": buckets["<= -5%"] + buckets["> +5%"]})
    return rows


def worked_example(dataset, raw, calendar):
    example = dataset[(dataset["ticker"] == EXAMPLE_TICKER) & (dataset["date"] == EXAMPLE_DAY)]
    if not len(example):
        return {}
    raw_bar = raw[(raw["ticker"] == EXAMPLE_TICKER) & (raw["date"] == EXAMPLE_DAY)]
    position = int(np.searchsorted(calendar, EXAMPLE_DAY))
    return {
        "features": {f: float(example[f].iloc[0]) for f in FEATURES},
        "fwd_ret_5d": float(example["fwd_ret_5d"].iloc[0]),
        "y_up_5d": int(example[TARGET].iloc[0]),
        "label_day": str(calendar[position + HORIZON]),
        "raw_bar": raw_bar[["open", "high", "low", "close", "volume"]].iloc[0].to_dict() if len(raw_bar) else {},
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console cannot print → or ± otherwise
    for folder in (DATA_PROCESSED, REPORTS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    adjusted, raw, companies = load_bars(DATA_RAW)
    calendar = trading_calendar(adjusted)
    ai_tickers = set(companies.loc[companies["group"] == "ai", "ticker"])

    checks = check_raw_bars(raw, ai_tickers, calendar)
    big, splits = daily_moves(adjusted, raw, ai_tickers)
    big.to_csv(REPORTS / "big_moves.csv", index=False)
    splits.to_csv(REPORTS / "split_check.csv", index=False)

    dataset, all_rows, funnel = build_dataset(adjusted, raw, companies, calendar)
    dataset.to_csv(DATA_PROCESSED / "dataset.csv", index=False)
    other, other_label, other_cleaning = comparison_group(adjusted, raw, companies, dataset["date"].min())
    base_rate = dataset[TARGET].mean()

    eda1 = {"ai": describe_returns(dataset["fwd_ret_5d"]), "others": describe_returns(other["fwd_ret_5d"]),
            "others_label": other_label, "exact_zeros": int((dataset["fwd_ret_5d"] == 0).sum())}
    charts.target_distribution(dataset["fwd_ret_5d"], other["fwd_ret_5d"], other_label,
                               FIGURES / "eda1_target_distribution.png")

    per_company, per_layer = by_company_and_layer(dataset)
    charts.by_company(per_company, base_rate, FIGURES / "eda2_by_company.png")

    quintiles = by_quintile(dataset)
    largest_gap = max(max(r["share_up"] for r in rows) - min(r["share_up"] for r in rows)
                      for rows in quintiles.values())
    corr = dataset[FEATURES].corr()
    charts.quintiles(quintiles, base_rate, FIGURES / "eda3_quintiles.png")
    charts.correlation(corr, FIGURES / "eda3_correlation.png")

    other_name = "Others" if other_label != "SPY (the market)" else "SPY"
    period_rows = by_period((("AI", dataset), (other_name, other)), dataset["date"].max()[:4])
    charts.periods(period_rows, FIGURES / "eda4_periods.png")

    summary = {
        "last_trading_day": dataset["date"].max() if len(all_rows) else None,
        "last_bar_day": str(calendar[-1]),
        "funnel": funnel, "checks": checks, "comparison_cleaning": other_cleaning,
        "big_daily_moves": len(big), "split_days": len(splits),
        "example": worked_example(dataset, raw, calendar), "eda1": eda1,
        "eda2": {"per_company": per_company.to_dict("records"), "per_layer": per_layer,
                 "typical_half_width": float(((per_company["high"] - per_company["low"]) / 2).median())},
        "eda3": {"quintiles": quintiles, "largest_gap": largest_gap,
                 "peer_vs_market_corr": float(corr.loc["ai_peer_ret_5d", "mkt_ret_5d"]),
                 "correlation": corr.to_dict()},
        "eda4": period_rows,
    }
    with open(REPORTS / "eda_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_markdown(summary, other_label, REPORTS / "eda_summary.md")
    print((REPORTS / "eda_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
