import numpy as np
import pandas as pd

from ai_stock_direction.panel import company_info, others_mean, recovery_days, recovery_label, traded_value


def test_recovery_counts_days_until_the_price_before_the_panic_week_is_back(bars_factory):
    daily = bars_factory("X", [10, 9.5, 9, 8.5, 8, 8, 8.5, 9.5, 10.2, 11])
    events = pd.DataFrame({"ticker": ["X"], "date": [daily["date"].iloc[5]]})

    assert recovery_days(daily, events).tolist() == [3.0]


def test_recovery_is_unknown_when_too_recent_and_infinite_when_never_back(bars_factory):
    daily = bars_factory("X", [10, 9, 9, 9, 9, 8, 8.5, 9, 9.5])
    events = pd.DataFrame({"ticker": ["X"], "date": [daily["date"].iloc[5]]})

    assert np.isnan(recovery_days(daily, events, limit=10).iloc[0])
    assert np.isinf(recovery_days(daily, events, limit=3).iloc[0])


def test_recovery_label_buckets():
    days = pd.Series([3.0, 40.0, 100.0, np.inf, np.nan])

    assert recovery_label(days).tolist() == ["within 1 month", "1–3 months", "3–12 months", "not within a year",
                                             "too recent to tell"]


def test_group_average_leaves_out_the_falling_stock():
    panel = pd.DataFrame({"date": "2024-01-05", "ticker": ["A", "B", "C", "D", "E"],
                          "is_ai": [True, True, True, False, False], "ret_5d": [-0.30, -0.06, -0.04, 0.01, 0.03]})
    events = pd.DataFrame({"date": ["2024-01-05"], "ticker": ["A"], "is_ai": [True]})

    spill = others_mean(panel, events, "ret_5d")

    assert np.isclose(spill["AI others"].iloc[0], -0.05)
    assert np.isclose(spill["rest"].iloc[0], 0.02)


def test_both_alphabet_share_classes_count_as_ai():
    companies = pd.DataFrame({"ticker": ["GOOG", "GOOGL", "KO"], "download_symbol": ["GOOG", "GOOGL", "KO"],
                              "security": ["Alphabet C", "Alphabet A", "Coca-Cola"],
                              "gics_sector": ["Communication Services"] * 2 + ["Consumer Staples"],
                              "gics_sub_industry": ["Interactive Media"] * 2 + ["Soft Drinks"]})

    info = company_info(companies).set_index("member_ticker")

    assert info["is_ai"].to_dict() == {"GOOG": True, "GOOGL": True, "KO": False}
    assert info.loc["GOOGL", "ai_layer"] == info.loc["GOOG", "ai_layer"]


def test_traded_value_uses_the_price_and_volume_as_traded():
    bars = pd.DataFrame({"ticker": ["X", "X"], "date": ["2024-01-02", "2024-01-03"], "close": [9.5, 9.6]})
    raw = pd.DataFrame({"ticker": ["X", "X"], "date": ["2024-01-02", "2024-01-03"], "close": [10.0, 10.1],
                        "volume": [100.0, 200.0]})

    assert traded_value(bars, raw).tolist() == [1000.0, 2020.0]
