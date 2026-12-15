import pandas as pd

from ai_stock_direction.membership import company_table, load_fja_snapshots, membership_intervals, parse_wiki_table


def test_fja_keeps_the_snapshot_in_force_at_start_and_normalizes_tickers():
    csv_text = 'date,tickers\n2019-01-02,"AAA,BRK-B"\n2019-06-03,"AAA,BRK-B,CCC"\n2020-01-02,"AAA,CCC"\n'

    snapshots = load_fja_snapshots(csv_text, "2019-10-01")

    assert sorted(snapshots["date"].dt.strftime("%Y-%m-%d").unique()) == ["2019-06-03", "2020-01-02"]
    assert "BRK.B" in set(snapshots["ticker"])


def test_intervals_split_when_a_ticker_leaves_and_returns():
    days = pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"])
    snapshots = pd.DataFrame({"date": [days[0], days[1], days[3], days[0], days[1], days[2], days[3]],
                              "ticker": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB", "BBB"]})

    intervals = membership_intervals(snapshots)

    aaa = intervals[intervals["ticker"] == "AAA"]
    assert list(zip(aaa["start"], aaa["end"], strict=True)) == [(days[0], days[2]), (days[3], pd.NaT)]
    bbb = intervals[intervals["ticker"] == "BBB"]
    assert len(bbb) == 1 and pd.isna(bbb["end"].iloc[0])


def test_wiki_headers_from_different_years_map_to_the_same_columns():
    old = """<table id="constituents"><tr><th>Symbol</th><th>Security</th><th>SEC filings</th><th>GICS Sector</th>
    <th>GICS Sub Industry</th><th>Date first added</th><th>CIK</th></tr>
    <tr><td>BF-B</td><td>Brown-Forman</td><td>reports</td><td>Consumer Staples</td><td>Distillers</td>
    <td>1982</td><td>0000014693</td></tr></table>"""
    new = """<table id="constituents"><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th>
    <th>GICS Sub-Industry</th><th>Date added</th><th>CIK</th></tr>
    <tr><td>BF.B</td><td>Brown-Forman</td><td>Consumer Staples</td><td>Distillers</td>
    <td>1982</td><td>14693</td></tr></table>"""

    a, b = parse_wiki_table(old), parse_wiki_table(new)

    assert a.iloc[0].to_dict() == b.iloc[0].to_dict()
    assert a.iloc[0]["ticker"] == "BF.B" and a.iloc[0]["cik"] == 14693


def test_renamed_company_is_downloaded_under_its_latest_symbol():
    day = pd.to_datetime
    intervals = pd.DataFrame({"ticker": ["FB", "META", "OLD"],
                              "start": day(["2019-01-01", "2022-06-09", "2019-01-01"]),
                              "end": [day("2022-06-09"), pd.NaT, day("2021-01-01")]})
    wiki_rows = pd.DataFrame({"date": day(["2022-01-01", "2023-01-01", "2020-01-01"]),
                              "ticker": ["FB", "META", "OLD"], "security": ["Facebook", "Meta", "Old Co"],
                              "gics_sector": ["Communication Services"] * 2 + ["Energy"],
                              "gics_sub_industry": ["x", "x", "y"],
                              "cik": pd.array([1326801, 1326801, 7], dtype="Int64")})

    companies = company_table(intervals, wiki_rows).set_index("ticker")

    assert companies.loc["FB", "download_symbol"] == "META"
    assert companies.loc["FB", "renamed_to"] == "META"
    assert pd.isna(companies.loc["META", "renamed_to"])
    assert companies.loc["OLD", "download_symbol"] == "OLD" and not companies.loc["OLD", "in_index_now"]


def test_share_classes_trading_at_the_same_time_are_kept_apart():
    day = pd.to_datetime
    intervals = pd.DataFrame({"ticker": ["GOOG", "GOOGL"], "start": day(["2019-01-01", "2019-01-01"]),
                              "end": [pd.NaT, pd.NaT]})
    wiki_rows = pd.DataFrame({"date": day(["2023-01-01", "2023-01-01"]), "ticker": ["GOOG", "GOOGL"],
                              "security": ["Alphabet C", "Alphabet A"], "gics_sector": ["x", "x"],
                              "gics_sub_industry": ["y", "y"], "cik": pd.array([1652044, 1652044], dtype="Int64")})

    companies = company_table(intervals, wiki_rows).set_index("ticker")

    assert companies.loc["GOOG", "download_symbol"] == "GOOG"
    assert companies.loc["GOOGL", "download_symbol"] == "GOOGL"
    assert companies["renamed_to"].isna().all()


def test_rename_uses_old_symbol_when_new_symbol_is_another_security():
    from ai_stock_direction.panel import resolve_sources

    day = pd.to_datetime
    companies = pd.DataFrame({"ticker": ["COG", "CTRA", "FB", "META"],
                              "download_symbol": ["CTRA", "CTRA", "META", "META"]})
    intervals = pd.DataFrame({"ticker": ["COG", "CTRA", "FB", "META"],
                              "start": day(["2020-01-01", "2020-01-03", "2020-01-01", "2020-01-03"]),
                              "end": [day("2020-01-03"), pd.NaT, day("2020-01-03"), pd.NaT]})
    raw = pd.DataFrame({"ticker": ["CTRA", "CTRA", "META", "META"], "date": ["2020-01-01", "2020-01-02"] * 2,
                        "close": [50.0, 51.0, 200.0, 201.0]})
    raw_old = pd.DataFrame({"ticker": ["COG", "COG", "FB", "FB"], "date": ["2020-01-01", "2020-01-02"] * 2,
                            "close": [20.0, 21.0, 200.0, 201.0]})

    sources = resolve_sources(companies, intervals, raw, raw_old).set_index("member_ticker")

    assert sources.loc["COG", "series"] == "COG"
    assert sources.loc["FB", "series"] == "META"
    assert sources.loc["CTRA", "series"] == "CTRA"


def test_history_restarts_after_a_long_gap():
    from ai_stock_direction.panel import restart_after_gaps

    calendar = pd.bdate_range("2024-01-01", periods=30).strftime("%Y-%m-%d").to_numpy()
    bars = pd.DataFrame({"ticker": "AAA", "date": list(calendar[:5]) + list(calendar[20:25]), "segment": 0})

    segments = restart_after_gaps(bars, calendar)

    assert segments.tolist() == [1] * 5 + [2] * 5


def test_intraday_returns_never_cross_the_night_or_a_missing_bar():
    from ai_stock_direction.panel import intraday_returns

    times = pd.to_datetime(["2024-01-02 15:00", "2024-01-02 15:30", "2024-01-03 09:30", "2024-01-03 10:00",
                            "2024-01-03 11:00"]).tz_localize("America/New_York")
    session = pd.DataFrame({"ticker": "AAA", "timestamp": times, "open": 1.0, "close": [10, 11, 20, 22, 23.0]})

    returns = intraday_returns(session, 30)

    assert returns["ret"].isna().tolist() == [True, False, True, False, True]
    assert abs(returns.loc[1, "ret"] - 0.1) < 1e-12
    assert returns["fwd_ret"].isna().tolist() == [False, True, False, True, True]


def test_a_negative_adjustment_factor_is_divided_out():
    from ai_stock_direction.panel import repair_negative_adjustment

    adjusted = pd.DataFrame({"ticker": "IP", "date": ["d1", "d2", "d3"], "open": [-26.0, -39.0, 32.0],
                             "high": [-26.0, -39.0, 32.0], "low": [-26.0, -39.0, 32.0], "close": [-26.0, -39.0, 32.0]})
    raw = pd.DataFrame({"ticker": "IP", "date": ["d1", "d2", "d3"], "close": [20.0, 30.0, 32.0]})

    fixed, repaired = repair_negative_adjustment(adjusted, raw)

    assert fixed["close"].tolist() == [20.0, 30.0, 32.0]
    assert len(repaired) == 1
