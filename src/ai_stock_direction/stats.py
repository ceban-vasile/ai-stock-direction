"""Summary statistics used by the EDA."""

import numpy as np
import pandas as pd

from .config import BIG_WEEK_MOVE, CHATGPT_DAY


def clustered_share(y, clusters):
    """Share of ones with a 95% interval that treats each cluster as one unit.

    Cluster-robust standard error of a mean with the G/(G-1) small-sample correction:
    SE = sqrt(sum over clusters of (sum of (y - p))^2) / N * sqrt(G / (G - 1)).
    Overlapping 5-day windows and stocks that move together are not independent,
    so a block of 5 trading days is one cluster.
    """
    y = np.asarray(y, dtype=float)
    p = y.mean()
    sums = pd.Series(y - p).groupby(np.asarray(clusters)).sum()
    g = len(sums)
    se = np.sqrt((sums ** 2).sum()) / len(y) * np.sqrt(g / (g - 1)) if g > 1 else np.nan
    return p, p - 1.96 * se, p + 1.96 * se


def describe_returns(fwd):
    return {"rows": int(len(fwd)), "share_up": float((fwd > 0).mean()), "median": float(fwd.median()),
            "std": float(fwd.std()), "min": float(fwd.min()), "max": float(fwd.max())}


def period_of(dates, last_year):
    """Before 2020, 2020 up to ChatGPT's release, and after it."""
    labels = ["2016 – 2019", "2020 – Nov 2022", f"Dec 2022 – {last_year}"]
    return pd.Series(np.select([dates < "2020-01-01", dates <= CHATGPT_DAY], labels[:2], labels[2]),
                     index=dates.index), labels


def move_buckets(fwd):
    """Share of 5-day returns in each of four buckets around 0 and ±5%."""
    return {
        "<= -5%": float((fwd <= -BIG_WEEK_MOVE).mean()),
        "-5% to 0%": float(((fwd > -BIG_WEEK_MOVE) & (fwd <= 0)).mean()),
        "0% to +5%": float(((fwd > 0) & (fwd <= BIG_WEEK_MOVE)).mean()),
        "> +5%": float((fwd > BIG_WEEK_MOVE).mean()),
    }
