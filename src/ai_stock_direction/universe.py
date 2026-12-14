"""Which stocks count as AI companies, and their layer of the AI supply chain.

Two sources, kept apart so they can be compared later:

RULE_PICKED (26)
    S&P 500 members whose GICS sector is Information Technology or Communication
    Services and whose business description (Yahoo Finance profile) mentions AI,
    artificial intelligence, machine learning, large language or GPU, plus Microsoft,
    Amazon and Meta added by hand (their short descriptions never say "AI").

LIST_ADDED (39)
    US-listed companies the authors added to cover the parts of the supply chain the
    description rule cannot see: chip equipment and memory, servers and optics, power
    and cooling, data centers and GPU clouds, and foreign AI companies listed as ADRs.

Both lists are chosen today, so they hold companies that became AI winners
(hindsight bias). See docs/methodology.md.
"""

MARKET = "SPY"  # fund that follows the S&P 500; used for mkt_ret_5d

CHIPS = "Chips"
HARDWARE = "Hardware & networking"
SOFTWARE = "Software & services"
POWER = "Power & cooling"
DATA_CENTERS = "Data centers"
LAYERS = [CHIPS, HARDWARE, SOFTWARE, POWER, DATA_CENTERS]

RULE_PICKED = {
    "NVDA": CHIPS, "AMD": CHIPS, "INTC": CHIPS, "QCOM": CHIPS, "MPWR": CHIPS,
    "ANET": HARDWARE, "DELL": HARDWARE, "HPE": HARDWARE, "WDC": HARDWARE,
    "SMCI": HARDWARE, "TEL": HARDWARE, "JNPR": HARDWARE,
    "MSFT": SOFTWARE, "AMZN": SOFTWARE, "META": SOFTWARE, "GOOG": SOFTWARE,
    "CRM": SOFTWARE, "FTNT": SOFTWARE, "NOW": SOFTWARE, "PLTR": SOFTWARE,
    "PANW": SOFTWARE, "CRWD": SOFTWARE, "IBM": SOFTWARE, "ACN": SOFTWARE,
    "CTSH": SOFTWARE, "EPAM": SOFTWARE,
}

LIST_ADDED = {
    # Chips here also holds foundries, chip equipment and memory.
    "AVGO": CHIPS, "MRVL": CHIPS, "ARM": CHIPS, "ALAB": CHIPS, "CRDO": CHIPS,
    "TSM": CHIPS, "ASML": CHIPS, "AMAT": CHIPS, "LRCX": CHIPS, "KLAC": CHIPS, "MU": CHIPS,
    "PSTG": HARDWARE, "STX": HARDWARE, "CSCO": HARDWARE, "CLS": HARDWARE, "COHR": HARDWARE, "LITE": HARDWARE,
    "ANT": SOFTWARE, "BABA": SOFTWARE, "BIDU": SOFTWARE, "SNOW": SOFTWARE, "AI": SOFTWARE, "ORCL": SOFTWARE,
    "VRT": POWER, "ETN": POWER, "GEV": POWER, "PWR": POWER, "FIX": POWER, "TT": POWER, "MOD": POWER, "NVT": POWER,
    "CRWV": DATA_CENTERS, "NBIS": DATA_CENTERS, "IREN": DATA_CENTERS, "APLD": DATA_CENTERS,
    "WULF": DATA_CENTERS, "HUT": DATA_CENTERS, "EQIX": DATA_CENTERS, "DLR": DATA_CENTERS,
}

AI_COMPANIES = {**RULE_PICKED, **LIST_ADDED}
