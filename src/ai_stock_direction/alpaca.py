"""A small client for the Alpaca Market Data API (historical stock bars), standard library only."""

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
PAGE_LIMIT = 10000          # the most bars Alpaca returns in one page
SYMBOLS_PER_REQUEST = 50    # keeps the URL short when many symbols are asked for
MAX_TRIES = 6               # attempts per page before giving up


def load_env_file(path):
    """Read KEY=VALUE lines from a .env file into the environment, without overwriting what is set."""
    if not path.exists():
        return
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            if name.startswith("export "):
                name = name[len("export "):].strip()
            os.environ.setdefault(name, value.strip().strip('"').strip("'"))


def auth_headers(env_file):
    """Request headers with the API keys, from the environment or the .env file."""
    load_env_file(env_file)
    key_id = os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("APCA_API_SECRET_KEY")
    if not key_id or not secret:
        sys.exit("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY (see .env.example).")
    return {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret, "Accept": "application/json"}


def get_json(params, headers):
    """One GET request, retried when Alpaca is busy (429), has a server error (5xx) or the network fails."""
    url = BARS_URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(1, MAX_TRIES + 1):
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")
            if error.code == 429 or error.code >= 500:
                wait = min(2 ** attempt, 60)
                print(f"    Alpaca answered {error.code}; waiting {wait} s, then trying again")
                time.sleep(wait)
                continue
            # 401/403: wrong keys. 422: a wrong parameter. Retrying cannot fix these.
            sys.exit(f"Alpaca refused the request ({error.code}): {body}")
        except (urllib.error.URLError, TimeoutError) as error:
            wait = min(2 ** attempt, 60)
            print(f"    Network problem ({error}); waiting {wait} s, then trying again")
            time.sleep(wait)
    sys.exit(f"Gave up after {MAX_TRIES} attempts.")


def as_midnight_utc(day):
    """2016-01-01 -> 2016-01-01T00:00:00Z; a value that already has a time is kept."""
    return day + "T00:00:00Z" if len(day) == 10 else day


def fetch_bars(symbols, start, end, adjustment, feed, headers, get=get_json):
    """All daily bars for the symbols, following next_page_token until the last page.

    `end` is the first day not included. Returns dicts sorted by ticker, then date.
    """
    # A bare date is read by Alpaca as the whole of that day, which reaches into the
    # last 15 minutes that the free plan may not query. Midnight UTC is unambiguous.
    start, end = as_midnight_utc(start), as_midnight_utc(end)
    rows = []
    for first in range(0, len(symbols), SYMBOLS_PER_REQUEST):
        chunk = symbols[first:first + SYMBOLS_PER_REQUEST]
        params = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": start, "end": end,
                  "adjustment": adjustment, "feed": feed, "limit": PAGE_LIMIT, "sort": "asc"}
        page = 0
        while True:
            page += 1
            data = get(params, headers)
            count = 0
            for ticker, bars in (data.get("bars") or {}).items():
                for bar in bars or []:
                    rows.append({
                        "ticker": ticker,
                        # A daily bar is stamped at midnight New York time, written in UTC
                        # (04:00Z or 05:00Z), so its first 10 characters are the trading day.
                        "date": bar["t"][:10],
                        "open": bar["o"], "high": bar["h"], "low": bar["l"], "close": bar["c"],
                        "volume": bar["v"], "trade_count": bar.get("n"), "vwap": bar.get("vw"),
                    })
                    count += 1
            print(f"  adjustment={adjustment}  symbols {first + 1}-{first + len(chunk)}  page {page}: {count} bars")
            token = data.get("next_page_token")
            if not token:
                break
            params = {**params, "page_token": token}
    rows.sort(key=lambda row: (row["ticker"], row["date"]))
    return rows
