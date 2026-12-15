import numpy as np
import pandas as pd

from ai_stock_direction.cleaning import adjustment_errors, drop_untraded_days


def test_zero_volume_days_are_removed_and_history_restarts_after_them(bars_factory):
    bars = bars_factory("SMCI", np.arange(10, 20), volumes=[1000] * 4 + [0, 0] + [1000] * 4)

    kept, removed, errors = drop_untraded_days(bars.copy(), bars)

    assert removed == 2 and errors == []
    assert len(kept) == 8
    assert kept["segment"].iloc[:4].nunique() == 1
    assert kept["segment"].iloc[4] != kept["segment"].iloc[3]


def test_a_short_halt_is_removed_but_the_return_across_it_is_kept(bars_factory):
    bars = bars_factory("BIIB", [10.0, 11.0, 11.0, 15.0], volumes=[1000, 1000, 0, 1000])

    kept, removed, _ = drop_untraded_days(bars.copy(), bars, restart_after_halts=False)

    assert removed == 1
    assert kept["close"].tolist() == [10.0, 11.0, 15.0]
    assert kept["segment"].nunique() == 1


def test_frozen_price_for_five_days_is_removed_but_four_is_kept(bars_factory):
    frozen5 = bars_factory("SN", [1, 2, 3, 3, 3, 3, 3, 4])   # close 3 five days in a row
    frozen4 = bars_factory("OK", [1, 2, 3, 3, 3, 3, 4, 5])   # close 3 four days in a row

    _, removed5, _ = drop_untraded_days(frozen5.copy(), frozen5)
    _, removed4, _ = drop_untraded_days(frozen4.copy(), frozen4)

    assert removed5 == 5
    assert removed4 == 0


def test_adjusted_jump_that_the_traded_price_does_not_show_is_flagged(bars_factory):
    adjusted = bars_factory("SW", [100, 101, 15, 15.2])       # adjusted price falls 85%
    traded = bars_factory("SW", [40, 40.4, 37.6, 38.0])       # as traded it fell 7%

    flagged = adjustment_errors(adjusted, traded)

    assert flagged.tolist() == [False, False, True, False]


def test_a_split_is_not_an_adjustment_error(bars_factory):
    adjusted = bars_factory("NVDA", [120, 121, 122])          # smooth after adjustment
    traded = bars_factory("NVDA", [1200, 1210, 122])          # 10-for-1 split as traded

    assert not adjustment_errors(adjusted, traded).any()


def test_negative_adjusted_prices_are_removed(bars_factory):
    bars = bars_factory("IP", [10, 11, -5, -4, 12, 13])

    kept, removed, _ = drop_untraded_days(bars.copy(), bars)

    assert removed == 2
    assert (kept["close"] > 0).all()
    assert isinstance(kept, pd.DataFrame)
