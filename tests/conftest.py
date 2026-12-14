import numpy as np
import pandas as pd
import pytest


def make_bars(ticker, closes, volumes=None, start="2024-01-01"):
    """Daily bars on consecutive business days for one ticker."""
    dates = pd.bdate_range(start, periods=len(closes)).strftime("%Y-%m-%d")
    closes = np.asarray(closes, dtype=float)
    volumes = np.full(len(closes), 1000.0) if volumes is None else np.asarray(volumes, dtype=float)
    return pd.DataFrame({"ticker": ticker, "date": dates, "open": closes, "high": closes * 1.01,
                         "low": closes * 0.99, "close": closes, "volume": volumes})


@pytest.fixture
def bars_factory():
    return make_bars
