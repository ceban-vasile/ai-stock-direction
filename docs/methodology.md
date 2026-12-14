# Methodology

This document explains what is predicted, from which data, how the data is cleaned, and how the results so far should be read. The code for each part is named in brackets.

## 1. The question

For an AI stock on trading day *t*: will its adjusted close on day *t+5* be higher than on day *t*?

```
fwd_ret_5d = close[t+5] / close[t] - 1
y_up_5d    = 1 if fwd_ret_5d > 0 else 0
```

Five trading days is one market week. That is short enough to trade on and long enough to smooth out some daily noise. A return of exactly 0 counts as "not up"; this happened in 365 rows.

The model has to output a **probability**, not just a label. That probability is used to trade only when it is far enough from 50% (selective trading), so it has to be calibrated: of the weeks given 60%, about 60% should actually go up.

## 2. Why classification, not regression or ARIMA

The data is a time series, but the task is **binary classification on time-series data**:

- **The decision is binary.** A trade is either taken or not. A regression on the size of the return would spend its capacity on the extreme weeks (−62% to +198%), which matter least for the decision.
- **Classifiers give probabilities directly.** Calibration and a confidence threshold are natural on P(up). A regression's point forecast says nothing about how sure it is.
- **ARIMA/GARCH model one series at a time** from its own past. Here the useful information is *across* stocks: the market and the AI peers on the same day. ARIMA also predicts the mean of returns, which for weekly returns is close to zero and close to unpredictable.

The time order is still respected everywhere. Features only use data up to day *t*. Validation will be walk-forward (train on the past, test on the next period), never a random split. Confidence intervals are clustered by week, because rows from the same week are not independent (§6).

## 3. The universe

Defined in [`universe.py`](../src/ai_stock_direction/universe.py).

**26 companies chosen by a rule.** These are S&P 500 members (Wikipedia list) in the GICS sectors Information Technology or Communication Services whose Yahoo Finance business description mentions *AI, artificial intelligence, machine learning, large language* or *GPU*. Microsoft, Amazon and Meta were added by hand: their short descriptions never say "AI".

**39 companies added from a list.** The rule only sees companies that describe themselves as AI. It misses the rest of the supply chain: chip equipment and memory, servers and optics, power and cooling, data centers and GPU clouds, and foreign AI companies listed in the US as ADRs. These were added by the authors.

That makes 65 tickers. ANT has only 16 daily bars, so it is excluded, which leaves **64 companies**. Each one belongs to one of five layers: Chips, Hardware & networking, Software & services, Power & cooling, Data centers.

**Comparison group:** the other 459 S&P 500 members that are not in the AI list. **Market:** SPY.

**Known bias.** Both lists were chosen in 2026, so they hold companies that became AI winners (hindsight / survivorship bias). Results describe *these* companies and should not be read as "what an investor in 2016 would have picked". The comparison group is affected too: it is today's S&P 500.

## 4. Features

Defined in [`features.py`](../src/ai_stock_direction/features.py). All price features use the adjusted close and are computed per ticker and per *segment* (§5), so no window reaches across a gap in trading.

| Feature | Formula | Idea |
|---|---|---|
| `ret_5d` | close[t] / close[t−5] − 1 | last week's move: momentum or reversal |
| `ret_20d` | close[t] / close[t−20] − 1 | last month's move |
| `dist_ma50` | close[t] / mean(close[t−49..t]) − 1 | distance from the 50-day average: trend |
| `vol_20d` | std of the last 20 daily returns | risk level |
| `volume_ratio_20d` | volume[t] / mean(volume[t−20..t−1]) | unusual trading activity |
| `mkt_ret_5d` | `ret_5d` of SPY | the market's last week |
| `ai_peer_ret_5d` | mean `ret_5d` of the *other* AI stocks that day | the AI theme's last week |
| `ai_layer` | category | position in the supply chain |

`ai_peer_ret_5d` leaves the stock itself out, as (day sum − own value) / (day count − 1). Otherwise the feature would partly contain the stock's own return.

A row needs 50 days of history (for `dist_ma50`) and 5 days of future (for the target). Rows without them are dropped.

## 5. Cleaning

Defined in [`cleaning.py`](../src/ai_stock_direction/cleaning.py). Both the split- and dividend-adjusted bars (`adjustment=all`) and the bars as traded (`adjustment=raw`) are downloaded, so the adjustments can be checked.

**Checks (reported, nothing removed):** missing trading days against SPY's calendar (43, all NBIS), zero-volume days (1,292), daily moves beyond ±20% (276, kept: checked against the news, they are real), and split days where the raw and adjusted series disagree (21, all known splits).

**Untraded days (removed).** A day is untraded when the volume is ≤ 0, the close is ≤ 0, or the close repeats for 5 or more days in a row. Examples are SMCI during its delisting from Nasdaq, NBIS (formerly Yandex) during its 2022–2024 suspension, and a few frozen or negative prices in the comparison group. After removed days, the history starts a new **segment**, so no return is computed across the gap.

**Adjustment errors (segment restarted, day kept).** In a few cases Alpaca's adjusted series moves much more than the stock did as traded, for example −85% adjusted on a day it fell 7%. The rule is |adjusted daily return| − |raw daily return| > 10 points. The day starts a new segment, so the wrong jump never enters a feature or a target. All six cases found are in the comparison group: SW 2016-05-16, APTV 2017-12-05, EQT 2018-11-13, IR 2020-03-02, RTX 2020-04-03, IP 2026-12-07.

**Row funnel (AI companies):**

| Step | Rows |
|---|---|
| Downloaded | 154,740 |
| After removing untraded days (NBIS 623, SMCI 355, WULF 317, VRT 26) | 153,419 |
| With 50 days of history | 148,909 |
| With a 5-day target → **final dataset** | **148,567** |

## 6. Statistics: clustered confidence intervals

Defined in [`stats.py`](../src/ai_stock_direction/stats.py).

Rows are not independent. On the same day, the AI stocks move together. Neighbouring days also share 4 of their 5 target days. A usual binomial interval would therefore be far too narrow.

Rows are grouped into blocks of 5 consecutive trading days (`block = trading-day index // 5`), and a cluster-robust standard error is used:

```
SE = sqrt( Σ_g (Σ_{i in g} (y_i − p))² ) / N · sqrt(G / (G − 1))
95% interval = p ± 1.96 · SE
```

When every row is its own block, this reduces to the usual interval. A test checks that.

## 7. Findings so far

| | AI (64) | Others (459) |
|---|---|---|
| Went up over 5 days (base rate) | 55.1% | 54.5% |
| Standard deviation of 5-day return | 7.1% | 4.7% |
| Smallest / largest | −62% (NBIS) / +198% (APLD) | −73% / +437% |
| Weeks beyond ±5%, Dec 2022 – 2026 | 40% | 19% |

- **By layer:** Power & cooling 56.6%, Chips 55.7%, Hardware 55.3%, Software 54.8%, Data centers 51.8%. By company, the highest is GEV (59.9%) and the lowest is C3.ai (45.8%).
- **Features:** after the biggest falls of the last week (`ret_5d` Q1), 55.6% went up; after the biggest rises (Q5), 52.7%. That is a mild reversal. The largest quintile gap of any feature is 3.5 points.
- **Market vs AI peers:** the correlation between `mkt_ret_5d` and `ai_peer_ret_5d` is 0.85. The model will need both, or a difference between them.

What this means for modelling: the signal is weak and the base rate is above 50%. A model must be judged against "always up" and on calibration, not on raw accuracy.

## 8. Limitations

- Hindsight bias in the universe (§3).
- Daily bars only: no intraday data, earnings dates or news.
- The comparison group is today's S&P 500, not the index as it was in each year.
- Alpaca's adjusted series has occasional errors. The rule in §5 catches large ones; small ones may remain.
- PSTG's data ends on 2026-04-16; the reason has not been checked.

## 9. Next steps

1. Walk-forward validation by year, with a purge gap of 5 days between train and test so the targets cannot overlap.
2. Logistic regression as the baseline, then gradient boosting. Compare both against "always up".
3. Calibration: reliability curves, Brier score, isotonic or Platt scaling.
4. Selective trading: trade only when P(up) is far from 50%, and report coverage against accuracy.
5. Paper trading through the Alpaca trading API.
