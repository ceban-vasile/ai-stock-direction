import pandas as pd

from ai_stock_direction.intraday import resume_from


def test_download_resumes_after_the_last_bar_on_disk_or_starts_at_the_start_date():
    existing = pd.DataFrame({"timestamp": pd.to_datetime(["2026-04-17T19:30:00Z", "2026-04-17T20:00:00Z"], utc=True)})

    assert resume_from(existing) == "2026-04-17T20:30:00Z"
    assert resume_from(None) == "2021-04-19T00:00:00Z"
