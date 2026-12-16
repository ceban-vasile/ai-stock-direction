import pandas as pd

from ai_stock_direction.collect_bars import collect, fetch_chunk, symbols_to_collect


def bar(t, c=1.0):
    return {"t": t, "o": c, "h": c, "l": c, "c": c, "v": 10, "n": 2, "vw": c}


def test_chunk_follows_pages_and_keeps_intraday_timestamps():
    pages = [{"bars": {"AAA": [bar("2024-01-02T14:30:00Z"), bar("2024-01-02T15:00:00Z")]}, "next_page_token": "x"},
             {"bars": {"AAA": [bar("2024-01-02T15:30:00Z")], "BBB": [bar("2024-01-02T14:30:00Z")]},
              "next_page_token": None}]
    calls = []

    def fake_get(params, headers):
        calls.append(params)
        return pages[len(calls) - 1]

    frame = fetch_chunk(["AAA", "BBB"], "2024-01-02", "2024-01-03", "30Min", "all", "sip", {}, fake_get, pause=0)

    assert len(frame) == 4 and calls[1]["page_token"] == "x"
    assert frame["timestamp"].dt.tz is not None
    assert frame.loc[frame["ticker"] == "AAA", "timestamp"].dt.strftime("%H:%M").tolist() == ["14:30", "15:00", "15:30"]


def test_collect_reuses_parts_on_disk_and_only_fetches_the_new_days(tmp_path):
    calls = []
    days = {"2024-01-01T00:00:00Z": "2024-01-02T05:00:00Z", "2024-01-03T00:00:00Z": "2024-01-03T05:00:00Z"}

    def fake_get(params, headers):
        calls.append(params)
        return {"bars": {s: [bar(days[params["start"]])] for s in params["symbols"].split(",")}}

    collect(["AAA", "BBB"], "2024-01-01", "2024-01-03", "1Day", "all", "sip", {}, tmp_path, fake_get, pause=0)
    extended = collect(["AAA", "BBB"], "2024-01-01", "2024-01-04", "1Day", "all", "sip", {}, tmp_path, fake_get,
                       pause=0)
    unchanged = collect(["AAA", "BBB"], "2024-01-01", "2024-01-04", "1Day", "all", "sip", {}, tmp_path, fake_get,
                        pause=0)

    assert [c["start"] for c in calls] == ["2024-01-01T00:00:00Z", "2024-01-03T00:00:00Z"]
    assert extended["AAA"]["bars"] == 2 and extended == unchanged


def test_renamed_companies_are_downloaded_once_and_etfs_added():
    companies = pd.DataFrame({"download_symbol": ["META", "META", "AAPL"]})

    universe = symbols_to_collect(companies)

    assert universe["symbol"].is_unique
    assert {"META", "AAPL", "SPY", "QQQ"} <= set(universe["symbol"])
    assert set(universe.loc[universe["symbol"] == "SPY", "group"]) == {"etf"}



def test_vix_dates_are_parsed_and_filtered():
    from ai_stock_direction.macro import parse_vix

    csv_text = "DATE,OPEN,HIGH,LOW,CLOSE\n09/30/2019,16,17,15,16.2\n10/01/2019,16,19,15,18.6\n"

    vix = parse_vix(csv_text, "2019-10-01")

    assert vix["date"].dt.strftime("%Y-%m-%d").tolist() == ["2019-10-01"]
    assert vix["vix_close"].iloc[0] == 18.6
