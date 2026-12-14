import numpy as np
import pandas as pd
import pytest

from ai_stock_direction.features import add_price_features, build_dataset, peer_mean


def test_returns_average_and_volume_ratio_follow_their_formulas(bars_factory):
    closes = 100 * 1.01 ** np.arange(60)
    volumes = [1000] * 59 + [2000]
    bars = bars_factory("NVDA", closes, volumes).assign(segment=0)

    out = add_price_features(bars).iloc[-1]

    assert out["ret_5d"] == pytest.approx(1.01 ** 5 - 1)
    assert out["ret_20d"] == pytest.approx(1.01 ** 20 - 1)
    assert out["dist_ma50"] == pytest.approx(closes[-1] / closes[-50:].mean() - 1)
    assert out["volume_ratio_20d"] == pytest.approx(2.0)   # today vs the 20 days BEFORE today
    assert out["vol_20d"] == pytest.approx(0, abs=1e-12)   # constant daily return: no risk


def test_target_looks_five_days_ahead_and_stops_at_the_end(bars_factory):
    bars = bars_factory("AMD", [10, 11, 12, 13, 14, 15, 9]).assign(segment=0)

    out = add_price_features(bars)

    assert out["fwd_ret_5d"].iloc[0] == pytest.approx(15 / 10 - 1)
    assert out["fwd_ret_5d"].iloc[1] == pytest.approx(9 / 11 - 1)
    assert out["fwd_ret_5d"].iloc[2:].isna().all()


def test_no_feature_reaches_across_a_gap(bars_factory):
    bars = bars_factory("SMCI", np.arange(1, 13, dtype=float)).assign(segment=[0] * 6 + [1] * 6)

    out = add_price_features(bars)

    assert out["ret_5d"].iloc[6:11].isna().all()       # the new stretch needs its own 5 days
    assert out["fwd_ret_5d"].iloc[1:6].isna().all()    # targets do not look into the next stretch


def test_peer_mean_leaves_out_the_stock_itself():
    values = pd.Series([0.1, 0.2, 0.6, np.nan])
    days = pd.Series(["d1", "d1", "d1", "d1"])

    peers = peer_mean(values, days)

    assert peers.tolist()[:3] == pytest.approx([0.4, 0.35, 0.15])
    assert peers.iloc[3] == pytest.approx(0.3)   # a stock without a value gets the mean of all others


def test_dataset_has_features_target_and_weekly_blocks(bars_factory):
    n = 80
    rng = np.random.default_rng(0)
    frames = [bars_factory(t, 100 * np.cumprod(1 + rng.normal(0, 0.01, n))) for t in ("NVDA", "MSFT", "SPY")]
    adjusted = pd.concat(frames, ignore_index=True)
    companies = pd.DataFrame({"ticker": ["NVDA", "MSFT", "SPY"], "group": ["ai", "ai", "market"],
                              "ai_layer": ["Chips", "Software & services", ""]})
    calendar = np.array(sorted(adjusted["date"].unique()))

    dataset, _, funnel = build_dataset(adjusted, adjusted, companies, calendar)

    assert funnel["final"] == len(dataset) == 2 * (n - 49 - 5)
    assert set(dataset["y_up_5d"]) <= {0, 1}
    assert (dataset["y_up_5d"] == (dataset["fwd_ret_5d"] > 0)).all()
    same_day = dataset.groupby("date")["block"].nunique()
    assert (same_day == 1).all()
    assert dataset.groupby("block")["date"].nunique().max() <= 5
