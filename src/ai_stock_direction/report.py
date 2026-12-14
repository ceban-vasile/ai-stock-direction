"""The EDA summary as Markdown: every number in one readable file."""

from .config import EXAMPLE_DAY, EXAMPLE_TICKER


def pct(x, digits=1, sign=False):
    return f"{x * 100:+.{digits}f}%" if sign else f"{x * 100:.{digits}f}%"


def _cleaning(s):
    f, c, other = s["funnel"], s["checks"], s["comparison_cleaning"]
    return [
        "## Data and cleaning",
        f"- Last bar: {s['last_bar_day']}",
        f"- Daily bars downloaded, {f['tickers']} AI tickers: {f['downloaded']:,}",
        f"- After duplicate (date, ticker) rows removed: {f['after_duplicates']:,}",
        f"- After days without real trading removed (zero volume or frozen price): {f['after_untraded']:,} "
        f"(removed {f['untraded_days']:,})",
        f"- After rows without full feature history removed: {f['after_warmup']:,} "
        f"(removed {f['after_untraded'] - f['after_warmup']:,}; dist_ma50 needs 50 days, so 49 per ticker and restart)",
        f"- After last 5 days removed (target unknown): {f['final']:,}",
        f"- Missing trading days inside a ticker's history: {c['missing_days_inside_history']} "
        f"{c['missing_days_by_ticker'] or ''}",
        f"- Days not in SPY's calendar: {c['days_not_in_spy_calendar']}",
        f"- Bars with High below Low, or Open/Close outside the range: {c['bars_outside_own_range']}",
        f"- Days with zero volume: {c['zero_volume_days']}",
        f"- Daily moves larger than ±20%: {s['big_daily_moves']} (reports/big_moves.csv)",
        f"- Split days found (raw and adjusted disagree): {s['split_days']} (reports/split_check.csv)",
        f"- Days where Alpaca's adjusted price is wrong (history restarts there): AI "
        f"{len(f['adjustment_errors'])} {f['adjustment_errors'] or ''}; comparison group "
        f"{len(other['adjustment_errors'])} {other['adjustment_errors']}",
        f"- Comparison group, days without real trading removed: {other['untraded_days']:,}",
        "",
    ]


def _example(ex):
    if not ex:
        return []
    two_digits = {"vol_20d": lambda v: pct(v, 2), "volume_ratio_20d": lambda v: f"{v:.2f}x"}
    lines = [f"## Worked example: {EXAMPLE_TICKER}, {EXAMPLE_DAY}"]
    for name, value in ex["features"].items():
        shown = two_digits[name](value) if name in two_digits else pct(value, 2, sign=True)
        lines.append(f"- {name}: {shown}")
    rb = ex["raw_bar"]
    if rb:
        lines.append(f"- Raw bar: open {rb['open']} · high {rb['high']} · low {rb['low']} · close {rb['close']} · "
                     f"volume {int(rb['volume']):,}")
    lines += [f"- fwd_ret_5d (to {ex['label_day']}): {pct(ex['fwd_ret_5d'], 2, sign=True)} → y_up_5d = {ex['y_up_5d']}",
              ""]
    return lines


def _target(e1, other_label):
    lines = [f"## EDA 1 · Target distribution, compared with: {other_label}", "| | AI | Others |", "|---|---|---|"]
    for key, label, fmt in (("share_up", "Went up (base rate)", pct),
                            ("median", "Median 5-day return", lambda v: pct(v, 2, True)),
                            ("std", "Standard deviation", pct)):
        lines.append(f"| {label} | {fmt(e1['ai'][key])} | {fmt(e1['others'][key])} |")
    lines.append(f"| Smallest / largest | {pct(e1['ai']['min'], 0, True)} / {pct(e1['ai']['max'], 0, True)} | "
                 f"{pct(e1['others']['min'], 0, True)} / {pct(e1['others']['max'], 0, True)} |")
    lines += [f"| Rows | {e1['ai']['rows']:,} | {e1['others']['rows']:,} |",
              f"- Exact zeros counted as 0: {e1['exact_zeros']}", ""]
    return lines


def _companies(e2):
    top, bottom = e2["per_company"][0], e2["per_company"][-1]
    lines = ["## EDA 2 · By company and layer",
             f"- Highest: {top['ticker']} {pct(top['share_up'])}; lowest: {bottom['ticker']} {pct(bottom['share_up'])}",
             f"- Typical interval: ± {e2['typical_half_width'] * 100:.1f} pts"]
    lines += [f"- {layer} ({v['companies']}): {pct(v['share_up'])} [{pct(v['low'])} – {pct(v['high'])}]"
              for layer, v in e2["per_layer"].items()]
    lines += ["", "| Company | Layer | Rows | Went up | 95% interval |", "|---|---|---|---|---|"]
    lines += [f"| {r['ticker']} | {r['ai_layer']} | {r['rows']:,} | {pct(r['share_up'])} | "
              f"{pct(r['low'])} – {pct(r['high'])} |" for r in e2["per_company"]]
    return lines + [""]


def _features(e3):
    q = e3["quintiles"]
    lines = ["## EDA 3 · Features and the target",
             f"- P(up) after the biggest falls (ret_5d Q1): {pct(q['ret_5d'][0]['share_up'])}; "
             f"after the biggest rises (Q5): {pct(q['ret_5d'][4]['share_up'])}",
             f"- Correlation ai_peer_ret_5d vs mkt_ret_5d: {e3['peer_vs_market_corr']:.2f}",
             f"- Largest gap in P(up) between quintiles: {e3['largest_gap'] * 100:.1f} points"]
    for feature, rows in q.items():
        lines.append(f"- {feature}: " + " · ".join(f"Q{r['quintile']} {pct(r['share_up'])}" for r in rows))
    return lines + [""]


def _periods(eda4):
    lines = ["## EDA 4 · Moves larger than 5% either way, by period"]
    lines += [f"- {r['group']}, {r['period']}: {pct(r['big_moves'], 0)} (rows {r['rows']:,})" for r in eda4]
    return lines + [""]


def write_markdown(summary, other_label, path):
    e1 = summary["eda1"]
    lines = ["# EDA summary", "",
             "Generated by `python -m ai_stock_direction.eda`. Charts: `reports/figures/`.", "",
             "## Headline",
             f"- Stock-days after cleaning: {summary['funnel']['final']:,}",
             f"- Went up within 5 days (base rate): {pct(e1['ai']['share_up'])}", ""]
    lines += _cleaning(summary) + _example(summary["example"]) + _target(e1, other_label)
    lines += _companies(summary["eda2"]) + _features(summary["eda3"]) + _periods(summary["eda4"])
    path.write_text("\n".join(lines), encoding="utf-8")
