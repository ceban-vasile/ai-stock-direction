import numpy as np
import pandas as pd
import pytest

from ai_stock_direction.sp500 import parse_members
from ai_stock_direction.stats import clustered_share, move_buckets


def test_clustered_interval_is_wider_when_rows_move_together():
    rng = np.random.default_rng(1)
    y_independent = rng.integers(0, 2, 2000)
    y_together = np.repeat(rng.integers(0, 2, 400), 5)   # 5 identical rows per block

    _, low_i, high_i = clustered_share(y_independent, np.arange(2000))
    _, low_t, high_t = clustered_share(y_together, np.arange(2000) // 5)

    assert (high_t - low_t) > 2 * (high_i - low_i)


def test_with_one_row_per_cluster_it_matches_the_usual_interval():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 1] * 50)
    p, low, high = clustered_share(y, np.arange(len(y)))

    usual = 1.96 * np.sqrt(p * (1 - p) / len(y))
    assert (high - low) / 2 == pytest.approx(usual, rel=0.01)


def test_move_buckets_split_every_return_once():
    fwd = pd.Series([-0.2, -0.05, -0.01, 0.0, 0.01, 0.05, 0.051])

    buckets = move_buckets(fwd)

    assert sum(buckets.values()) == pytest.approx(1)
    assert buckets["0% to +5%"] == pytest.approx(2 / 7)    # 0.01 and exactly +5%


def test_sp500_table_is_read_from_the_constituents_table_only():
    html = """
    <table id="other"><tr><th>Symbol</th></tr><tr><td>XXX</td></tr></table>
    <table id="constituents">
      <tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th><th>Date added</th></tr>
      <tr><td><a>NVDA</a></td><td>Nvidia</td><td>Information Technology</td><td>Semiconductors</td><td>2001</td></tr>
      <tr><td>BRK.B</td><td>Berkshire  Hathaway</td><td>Financials</td><td>Insurance</td><td>2010</td></tr>
    </table>"""

    members = parse_members(html)

    assert [m["symbol"] for m in members] == ["NVDA", "BRK.B"]
    assert members[1]["security"] == "Berkshire Hathaway"
    assert members[0]["gics_sector"] == "Information Technology"
