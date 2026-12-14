"""Download today's S&P 500 members and their GICS sectors from Wikipedia.

    python -m ai_stock_direction.sp500

Writes to data/raw/:
  sp500_constituents.csv  symbol, security, gics_sector, gics_sub_industry, date_added
  other_sp500.txt         members that are not AI companies: the comparison group, ready for
                          python -m ai_stock_direction.collect --extra-symbols data/raw/other_sp500.txt

This is the list as it is today: companies that left the index since 2016 are missing
(survivorship bias). Wikipedia writes class shares with a dot (BRK.B), as Alpaca does.
"""

import csv
import urllib.request
from datetime import UTC, datetime
from html.parser import HTMLParser

from .config import DATA_RAW
from .universe import AI_COMPANIES, MARKET

URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
USER_AGENT = "ai-stock-direction/0.1 (research project; Python urllib)"
MIN_MEMBERS = 490  # fewer than this means the page layout changed


class ConstituentsTable(HTMLParser):
    """Collects the cell texts of the table with id="constituents"."""

    def __init__(self):
        super().__init__()
        self.depth = 0  # table nesting depth inside the constituents table
        self.rows, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table" and (self.depth or dict(attrs).get("id") == "constituents"):
            self.depth += 1
        elif self.depth == 1 and tag == "tr":
            self.row = []
        elif self.depth == 1 and tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
        elif self.depth == 1 and tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif self.depth == 1 and tag == "tr" and self.row:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def parse_members(html):
    """The constituents table as a list of dicts."""
    table = ConstituentsTable()
    table.feed(html)
    header, *rows = table.rows
    column = {name: i for i, name in enumerate(header)}
    return [{
        "symbol": row[column["Symbol"]],
        "security": row[column["Security"]],
        "gics_sector": row[column["GICS Sector"]],
        "gics_sub_industry": row[column["GICS Sub-Industry"]],
        "date_added": row[column["Date added"]],
    } for row in rows if len(row) == len(header)]


def main():
    request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        members = parse_members(response.read().decode("utf-8"))
    if len(members) < MIN_MEMBERS:
        raise SystemExit(f"Only {len(members)} members read: the page layout may have changed.")

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    with open(DATA_RAW / "sp500_constituents.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(members[0]))
        writer.writeheader()
        writer.writerows(members)
    others = [m["symbol"] for m in members if m["symbol"] not in AI_COMPANIES and m["symbol"] != MARKET]
    stamp = datetime.now(UTC).date().isoformat()
    with open(DATA_RAW / "other_sp500.txt", "w", encoding="utf-8") as file:
        file.write(f"# S&P 500 members on {stamp} (Wikipedia) that are not AI companies\n")
        file.write("\n".join(others) + "\n")

    in_index = {m["symbol"] for m in members}
    outside = [t for t in AI_COMPANIES if t not in in_index]
    print(f"{len(members)} members read; {len(others)} written to other_sp500.txt")
    print(f"AI companies in the index today: {len(AI_COMPANIES) - len(outside)} of {len(AI_COMPANIES)}")


if __name__ == "__main__":
    main()
