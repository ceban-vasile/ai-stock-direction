import os

from ai_stock_direction.alpaca import as_midnight_utc, fetch_bars, load_env_file


def test_bare_date_becomes_midnight_utc_and_a_full_time_is_kept():
    assert as_midnight_utc("2016-01-01") == "2016-01-01T00:00:00Z"
    assert as_midnight_utc("2016-01-01T14:30:00Z") == "2016-01-01T14:30:00Z"


def test_env_file_fills_missing_variables_without_overwriting(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nexport APCA_API_KEY_ID="from-file"\nAPCA_API_SECRET_KEY=\'secret\'\n', encoding="utf-8")
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.setenv("APCA_API_SECRET_KEY", "already-set")

    load_env_file(env)

    assert os.environ["APCA_API_KEY_ID"] == "from-file"
    assert os.environ["APCA_API_SECRET_KEY"] == "already-set"


def test_fetch_follows_pages_and_returns_trading_days_sorted():
    bar = {"o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}
    pages = [
        {"bars": {"MSFT": [{**bar, "t": "2024-01-03T05:00:00Z"}], "AMD": [{**bar, "t": "2024-01-02T05:00:00Z"}]},
         "next_page_token": "next"},
        {"bars": {"AMD": [{**bar, "t": "2024-01-03T05:00:00Z"}]}, "next_page_token": None},
    ]
    calls = []

    def fake_get(params, headers):
        calls.append(params)
        return pages[len(calls) - 1]

    rows = fetch_bars(["AMD", "MSFT"], "2024-01-01", "2024-01-05", "all", "sip", {}, get=fake_get)

    assert [(r["ticker"], r["date"]) for r in rows] == [
        ("AMD", "2024-01-02"), ("AMD", "2024-01-03"), ("MSFT", "2024-01-03")]
    assert "page_token" not in calls[0] and calls[1]["page_token"] == "next"
    assert calls[0]["start"] == "2024-01-01T00:00:00Z" and calls[0]["end"] == "2024-01-05T00:00:00Z"
