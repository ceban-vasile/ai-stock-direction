"""The EDA charts, written as PNG files."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be chosen first)
import numpy as np  # noqa: E402

from .universe import CHIPS, DATA_CENTERS, HARDWARE, LAYERS, POWER, SOFTWARE  # noqa: E402

LAYER_COLORS = {CHIPS: "#009E73", HARDWARE: "#E69F00", SOFTWARE: "#0072B2", POWER: "#CC79A7", DATA_CENTERS: "#D55E00"}
AI_COLOR, OTHER_COLOR, INK = "#3F37C9", "#1B1B3A", "#4A4F66"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=11)
    ax.grid(axis="x", color="#E3E2EE", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def target_distribution(ai_fwd, other_fwd, other_label, path):
    fig, ax = plt.subplots(figsize=(11, 6))
    bins = np.arange(-20, 21, 1)
    for values, label, style in (
        (ai_fwd, f"AI companies (n = {len(ai_fwd):,})", {"color": AI_COLOR, "alpha": 0.75, "edgecolor": "white"}),
        (other_fwd, f"{other_label} (n = {len(other_fwd):,})",
         {"histtype": "step", "color": OTHER_COLOR, "linewidth": 2}),
    ):
        clipped = np.clip(values * 100, -19.99, 19.99)
        ax.hist(clipped, bins=bins, weights=np.full(len(clipped), 100 / len(clipped)), label=label, **style)
    median = ai_fwd.median() * 100
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.axvline(median, color="#D55E00", linewidth=2.5, label=f"AI median {median:+.2f}%")
    ax.set_xlabel("Return over the next 5 trading days, fwd_ret_5d (%): values beyond ±20% sit in the end bins",
                  fontsize=12)
    ax.set_ylabel("Share of rows per 1-point bin (%)", fontsize=12)
    ax.legend(frameon=False, fontsize=11)
    _style(ax)
    _save(fig, path)


def by_company(per_company, base_rate, path):
    """One column per company, highest share on the left, so 60+ companies fit on a wide figure."""
    rows = per_company.sort_values("share_up", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(max(11, 0.26 * len(rows) + 1.5), 5.6))
    for i, row in enumerate(rows.itertuples()):
        error = [[(row.share_up - row.low) * 100], [(row.high - row.share_up) * 100]]
        ax.errorbar(i, row.share_up * 100, yerr=error, fmt="o", color=LAYER_COLORS[row.ai_layer],
                    markersize=5, capsize=2, linewidth=1.4)
    ax.set_xticks(range(len(rows)), rows["ticker"], rotation=90, fontsize=10)
    ax.set_xlim(-1, len(rows))
    ax.axhline(base_rate * 100, color=INK, linestyle=":", linewidth=1.5, label=f"all AI rows {base_rate * 100:.1f}%")
    ax.axhline(50, color=INK, linestyle="--", linewidth=1, label="50%")
    for layer in LAYERS:
        ax.plot([], [], "o", color=LAYER_COLORS[layer], label=layer)
    ax.set_ylabel("Went up over 5 days (%)", fontsize=12)
    ax.legend(frameon=False, fontsize=10, loc="lower left", ncol=4)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#E3E2EE", linewidth=0.8)
    _save(fig, path)


def quintiles(quintile_rows, base_rate, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    names = {"ret_5d": "Own past 5-day return (ret_5d)", "ai_peer_ret_5d": "AI peers' past 5-day return",
             "vol_20d": "Risk over 20 days (vol_20d)"}
    colors = {"ret_5d": "#0072B2", "ai_peer_ret_5d": "#E69F00", "vol_20d": "#009E73"}
    for offset, (feature, rows) in zip((-0.15, 0, 0.15), quintile_rows.items(), strict=True):
        x = np.arange(1, 6) + offset
        p = np.array([r["share_up"] for r in rows]) * 100
        low = p - np.array([r["low"] for r in rows]) * 100
        high = np.array([r["high"] for r in rows]) * 100 - p
        ax.errorbar(x, p, yerr=[low, high], fmt="-o", color=colors[feature], capsize=4, linewidth=2,
                    label=names[feature])
    ax.axhline(base_rate * 100, color=INK, linestyle=":", linewidth=1.5)
    ax.set_xticks(range(1, 6), ["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"])
    ax.set_ylabel("P(up over next 5 days), 95% CI (%)", fontsize=12)
    ax.set_xlabel("Quintile of the feature (5 equal groups of rows)", fontsize=12)
    ax.legend(frameon=False, fontsize=10)
    _style(ax)
    ax.grid(axis="y", color="#E3E2EE", linewidth=0.8)
    _save(fig, path)


def correlation(corr, path):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right", fontsize=11)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=11)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(value) > 0.6 else OTHER_COLOR)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson correlation")
    _save(fig, path)


def periods(period_rows, path):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = {"<= -5%": "#B2182B", "-5% to 0%": "#F4A582", "0% to +5%": "#92C5DE", "> +5%": "#2166AC"}
    labels = [f"{r['group']}, {r['period']} ({r['rows']:,})" for r in period_rows]
    y = np.arange(len(period_rows))[::-1]
    left = np.zeros(len(period_rows))
    for bucket, color in colors.items():
        widths = np.array([r["buckets"][bucket] for r in period_rows]) * 100
        ax.barh(y, widths, left=left, color=color, edgecolor="white", label=bucket)
        for yi, x, w in zip(y, left, widths, strict=True):
            if w >= 5:
                ax.text(x + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if bucket in ("<= -5%", "> +5%") else OTHER_COLOR)
        left += widths
    ax.set_yticks(y, labels, fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of rows (each bar = 100%)", fontsize=12)
    ax.legend(title="5-day forward return", ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    _style(ax)
    _save(fig, path)
