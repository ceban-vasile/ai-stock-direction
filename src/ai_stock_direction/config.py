"""Paths and constants shared by every step of the pipeline."""

import os
from pathlib import Path

# The repository root. Set AI_STOCK_DIRECTION_HOME to keep data and reports somewhere else.
ROOT = Path(os.environ.get("AI_STOCK_DIRECTION_HOME", Path(__file__).resolve().parents[2]))
ENV_FILE = ROOT / ".env"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

HORIZON = 5                 # trading days ahead for the target
BIG_DAILY_MOVE = 0.20       # daily moves beyond this are listed for checking against news
BIG_WEEK_MOVE = 0.05        # a "big move" over 5 days, for the period comparison
SPLIT_GAP = 0.10            # raw and adjusted daily returns this far apart = a split day
FROZEN_DAYS = 5             # this many identical closes in a row = a frozen price, not trading
ADJUSTMENT_GAP = 0.10       # adjusted move bigger than the traded move by this much = a wrong adjustment
CHATGPT_DAY = "2022-11-30"  # start of the third period in the EDA

FEATURES = ["ret_5d", "ret_20d", "dist_ma50", "vol_20d", "volume_ratio_20d", "mkt_ret_5d", "ai_peer_ret_5d"]
TARGET = "y_up_5d"

# The worked example shown in the reports (one real row of the dataset).
EXAMPLE_TICKER, EXAMPLE_DAY = "NVDA", "2024-09-17"
