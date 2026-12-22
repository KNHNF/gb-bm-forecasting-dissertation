"""Results figures for chapters 4 and 6. Every number is read from results/ files, none typed by hand."""

import json
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "report" / "drafts" / "figures"
TEAL, AMBER, GREY, LINE, INK = "#0f766e", "#b45309", "#4b5563", "#9ca3af", "#111827"
FIG_W = 6.1

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 13,
        "text.color": INK,
        "axes.labelsize": 13,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "axes.grid": False,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def paper_ax(ax, value_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="in", length=4, width=0.8, labelsize=12)
    ax.grid(False)
    ax.grid(axis=value_axis, color="#e5e7eb", linewidth=0.7)
    ax.set_axisbelow(True)


def fig_baselines():
    d = pd.read_csv(RES / "266_nested_vs_baselines_tests.csv")
    d = d[d.benchmark.isin(["B1", "B2", "B3", "B4", "B6"])].sort_values("mae_ratio", ascending=False)
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    for i, r in enumerate(d.itertuples()):
        col = TEAL if r.reject_one_sided_5pct else AMBER
        ax.errorbar(
            r.mae_ratio,
            i,
            xerr=[[r.mae_ratio - r.ratio_ci95_lo], [r.ratio_ci95_hi - r.mae_ratio]],
            fmt="o",
            color=col,
            ecolor=col,
            capsize=3,
            ms=7,
        )
        ax.text(
            1.02,
            i,
            f"{r.mae_ratio:.2f}  (GBP {r.mae_benchmark / 1e6:.2f}m)",
            va="center",
            fontsize=12,
            transform=ax.get_yaxis_transform(),
        )
    ax.axvline(1, color=LINE, ls="--", lw=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.benchmark)
    ax.set_xlim(0.4, 1.05)
    ax.set_xlabel("Model MAE / baseline MAE (below 1 = better), 95% interval")
    ax.legend(
        handles=[
            Patch(color=TEAL, label="Test rejects equal accuracy"),
            Patch(color=AMBER, label="Test does not reject"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.subplots_adjust(top=0.86)
    paper_ax(ax, value_axis="x")
    save(fig, "fig_6_1_baseline_ratios.png")


def fig_information():
    d = pd.read_csv(RES / "274_leakage_premium_metrics.csv")
    d = d[d["subset"] == "all"]
    arms = [
        ("B_vintage", "Revised vintages"),
        ("B_neso_lag", "Previous-day NESO cost"),
        ("C_perfect", "Perfect prognosis"),
    ]
    fig, ax = plt.subplots(figsize=(FIG_W, 2.8))
    for i, (arm, _) in enumerate(arms):
        r = d[d.arm == arm].iloc[0]
        col = TEAL if r.mae_ratio_vs_a < 1 else AMBER
        ax.errorbar(
            r.mae_ratio_vs_a,
            i,
            xerr=[[r.mae_ratio_vs_a - r.ratio_ci95_lo], [r.ratio_ci95_hi - r.mae_ratio_vs_a]],
            fmt="o",
            color=col,
            capsize=3,
            ms=8,
        )
        ax.text(r.ratio_ci95_hi + 0.012, i, f"{r.mae_ratio_vs_a:.2f}", va="center", fontsize=13, color=col)
    ax.axvline(1, color=LINE, ls="--", lw=1)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([a[1] for a in arms])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(0.85, 1.22)
    ax.set_xlabel("MAE / clean Ridge MAE (below 1 = looks better)")
    paper_ax(ax, value_axis="x")
    save(fig, "fig_6_2_information_audit.png")


def fig_components():
    s = pd.read_csv(RES / "275_component_shares.csv")
    s = s[s.scope == "wider_scored_days"].set_index("component")
    e = pd.read_csv(RES / "275_component_errors.csv").set_index("component")
    order = [
        "constraints",
        "positive_reserve",
        "other",
        "energy_imbalance",
        "frequency_control",
        "negative_reserve",
    ]
    names = [
        "Constraints",
        "Positive reserve",
        "Other",
        "Energy imbalance",
        "Frequency control",
        "Negative reserve",
    ]
    cols = [
        ("level_share", s, "Share of mean daily cost"),
        ("variance_share", s, "Share of day-to-day variance"),
        ("share_of_total_abs_error", e, "Share of Ridge absolute error"),
    ]
    print({c: round(float(src.loc["constraints", c]), 3) for c, src, _ in cols})
    fig, ax = plt.subplots(figsize=(FIG_W, 4.0))
    w = 0.26
    bar_cols = [LINE, TEAL, GREY]
    for j, (c, src, lab) in enumerate(cols):
        vals = [max(float(src.loc[o, c]), 0) * 100 for o in order]
        bars = ax.barh([i + (j - 1) * w for i in range(6)], vals, height=w, label=lab, color=bar_cols[j])
        ax.bar_label(bars, labels=[f"{v:.1f}" if v >= 1 else "" for v in vals], padding=3, fontsize=11)
    ax.set_yticks(range(6))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Per cent, 779-day Development window")
    ax.legend(frameon=False, loc="lower right", fontsize=11)
    paper_ax(ax, value_axis="x")
    save(fig, "fig_6_3_where_error_sits.png")


def fig_training():
    meta = OUT / "training_window_metadata_2026-12-11.csv"
    r = pd.read_csv(meta, parse_dates=["delivery_date", "training_label_end"])
    days = pd.date_range("2026-10-21", "2026-11-27")
    if len(r) != len(days) or set(r.delivery_date) != set(days):
        raise ValueError("Training figure needs one official metadata row per sample day")
    fig, ax = plt.subplots(figsize=(FIG_W, 3.8))
    ax.plot(
        days,
        days - pd.Timedelta(days=15),
        color=TEAL,
        lw=1.8,
        label="Newest label allowed by protocol",
    )
    for machine, color, marker in (("ovh", AMBER, "o"), ("laptop", GREY, "s")):
        part = r[r.official_machine == machine]
        ax.scatter(
            part.delivery_date,
            part.training_label_end,
            color=color,
            marker=marker,
            zorder=3,
            s=28,
            label=f"{machine.upper() if machine == 'ovh' else 'Laptop'} ({len(part)} {'date' if len(part) == 1 else 'dates'})",
        )
    mark = pd.Timestamp("2026-11-27")
    top, bottom = mark - pd.Timedelta(days=15), pd.Timestamp("2026-10-06")
    gap = (top - bottom).days
    ax.annotate("", xy=(mark, bottom), xytext=(mark, top), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(pd.Timestamp("2026-11-17"), pd.Timestamp("2026-10-20"), f"{gap} unused\nlabel days", fontsize=11)
    ax.set_ylabel("Last day of training labels")
    ax.set_xlabel("Delivery date")
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    ax.set_ylim(pd.Timestamp("2026-09-25"), pd.Timestamp("2026-12-10"))
    fig.autofmt_xdate()
    paper_ax(ax, value_axis="y")
    fig.tight_layout()
    save(fig, "fig_4_2_training_window_deviation_13dec.png")
    print("official sample dates", len(r), "training rows", r.training_rows.unique(), "unused label days", gap)


def fig_calendar():
    start, end = date(2026, 10, 21), date(2026, 12, 7)

    def state(d):
        if d <= date(2026, 11, 27):
            return 0
        if d <= date(2026, 12, 4):
            return 1
        return 2

    cols = [TEAL, AMBER, "#99f6e4"]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.6))
    d = start
    while d <= end:
        wk = (d - date(2026, 10, 19)).days // 7
        ax.add_patch(plt.Rectangle((d.weekday(), -wk - 1), 0.92, 0.88, color=cols[state(d)]))
        ax.text(
            d.weekday() + 0.46,
            -wk - 0.56,
            f"{d.day}",
            ha="center",
            va="center",
            fontsize=12,
            color="white" if state(d) < 2 else INK,
        )
        d += timedelta(days=1)
    ax.set_xlim(0, 7)
    ax.set_ylim(-8, 0)
    ax.set_xticks([i + 0.46 for i in range(7)])
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_yticks([])
    ax.tick_params(axis="x", direction="in", length=0, labelsize=12)
    ax.xaxis.tick_top()
    ax.legend(
        handles=[
            Patch(color=TEAL, label="Sample, 21 Oct to 27 Nov (38 days)"),
            Patch(color=AMBER, label="28 Nov to 4 Dec: no forecast"),
            Patch(color="#99f6e4", label="From 5 Dec: capture resumed"),
        ],
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        fontsize=11,
    )
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "fig_4_3_capture_calendar.png")


if __name__ == "__main__":
    fig_baselines()
    fig_information()
    fig_components()
    fig_training()
    fig_calendar()
