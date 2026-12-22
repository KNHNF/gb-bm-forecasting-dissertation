"""Report diagrams. Short labels, rectangular boxes, 300 dpi, 6.1 in wide."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "drafts" / "figures"
SHELL = ROOT / "report" / "shell" / "figures"
TEAL = "#0f766e"
GREY = "#4b5563"
LINE = "#6b7280"
INK = "#111827"
FILL = "#ffffff"
FILL_TEAL = "#ccfbf1"
WHITE = "#ffffff"
FIG_W = 6.1


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "text.color": INK,
            "savefig.dpi": 300,
            "savefig.facecolor": WHITE,
            "figure.facecolor": WHITE,
        }
    )


def canvas(h):
    fig, ax = plt.subplots(figsize=(FIG_W, h))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04)
    return fig, ax


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    SHELL.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    fig.savefig(SHELL / name)
    plt.close(fig)
    return path


def box(ax, x, y, w, h, text, fc=FILL, ec=LINE, fs=14, weight="normal"):
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.25,
            joinstyle="miter",
            zorder=2,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        weight=weight,
        color=INK,
        linespacing=1.2,
        zorder=3,
    )


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.2,
            color=GREY,
            shrinkA=2,
            shrinkB=2,
            zorder=1,
        )
    )


def row_of_boxes(ax, items, y, h, gap=0.7, highlight=None, x0=0.2, x1=9.8):
    n = len(items)
    box_w = (x1 - x0 - gap * (n - 1)) / n
    xs = []
    for i, text in enumerate(items):
        x = x0 + i * (box_w + gap)
        fc, ec, wt = FILL, LINE, "normal"
        if highlight is not None and i == highlight:
            fc, ec, wt = FILL_TEAL, TEAL, "bold"
        box(ax, x, y, box_w, h, text, fc=fc, ec=ec, fs=13, weight=wt)
        xs.append((x, x + box_w))
        if i:
            mid = y + h / 2
            arrow(ax, xs[i - 1][1], mid, x, mid)
    return xs


def fig_layers() -> Path:
    fig, ax = canvas(2.5)
    box(ax, 0.2, 7.15, 9.6, 2.4, "Layer 1: official cost", fc=FILL_TEAL, ec=TEAL, fs=15, weight="bold")
    box(ax, 0.2, 3.55, 4.5, 2.4, "Layer 2: costly days", fs=13)
    box(ax, 5.3, 3.55, 4.5, 2.4, "Layer 3: after the day", fs=13)
    box(ax, 0.2, 0.4, 9.6, 2.1, "Advice only, not an NESO order", fs=13)
    arrow(ax, 5.0, 7.15, 2.45, 5.95)
    arrow(ax, 5.0, 7.15, 7.55, 5.95)
    return save(fig, "fig_3_1_three_layers.png")


def fig_cutoff() -> Path:
    fig, ax = canvas(2.8)
    ax.plot([0.3, 9.7], [3.35, 3.35], color=INK, lw=1.5, zorder=1)
    ticks = [
        (1.1, "Evening"),
        (3.1, "23:49 London"),
        (5.0, "Midnight"),
        (6.9, "Delivery day"),
        (8.8, "NESO total"),
    ]
    for x, lab in ticks:
        ax.plot([x, x], [3.1, 3.6], color=INK, lw=1.4)
        ax.text(x, 1.35, lab, ha="center", va="top", fontsize=11, linespacing=1.15)
    ax.add_patch(
        Rectangle((4.75, 3.05), 0.5, 0.6, facecolor=TEAL, alpha=0.35, edgecolor=TEAL, lw=0, zorder=2)
    )
    ax.text(5.0, 4.05, "Cut-off", ha="center", fontsize=11, color=TEAL, weight="bold")
    row_of_boxes(
        ax,
        ["Inputs before\nmidnight", "Forecast\nsaved", "Score after\npublication"],
        y=6.2,
        h=3.3,
        gap=0.55,
        highlight=0,
    )
    ax.text(5.0, 5.15, "Training labels at least 15 days old", ha="center", fontsize=10, color=INK)
    return save(fig, "fig_3_2_cutoff_timeline.png")


def fig_pipeline() -> Path:
    fig, ax = canvas(4.7)
    ax.text(0.2, 9.7, "Before midnight London", fontsize=12, weight="bold", color=INK)
    row_of_boxes(ax, ["Evening\ncapture", "Late\ncapture", "Six manifests\nplus snapshot"], y=7.3, h=1.7)
    row_of_boxes(ax, ["Ridge, HGB\nB1 to B4,\nB4c, B6", "Write-once\nJSON", "39 checks\nthen Git push"], y=5.0, h=1.7, highlight=0)
    arrow(ax, 8.3, 7.3, 1.8, 6.7)
    ax.plot([0.2, 9.8], [4.4, 4.4], color=LINE, lw=0.8)
    ax.text(0.2, 3.9, "After publication, separate chain", fontsize=12, weight="bold", color=INK)
    row_of_boxes(ax, ["Morning\nNESO poll", "First published\ndaily total", "Score once\nno backfill"], y=1.4, h=1.8)
    ax.set_ylim(0.8, 10)
    return save(fig, "fig_4_1_nightly_pipeline_13dec.png")


def fig_morning_poll() -> Path:
    fig, ax = canvas(1.25)
    row_of_boxes(ax, ["Morning poll", "NESO daily totals"], y=2.0, h=6.0, gap=0.9, x0=0.7, x1=9.3)
    return save(fig, "fig_4_1b_morning_poll.png")


def fig_scoring() -> Path:
    fig, ax = canvas(1.25)
    row_of_boxes(ax, ["Score later", "First NESO total", "No backfill"], y=2.0, h=6.0, gap=0.7)
    return save(fig, "fig_4_1c_scoring.png")


def fig_faults() -> Path:
    fig, ax = canvas(2.15)
    box(ax, 0.2, 0.5, 4.55, 9.0, "(A) Empty table\nDemand and wind\n28 Nov to 4 Dec\nSeven nights lost", fs=13)
    box(
        ax,
        5.25,
        0.5,
        4.55,
        9.0,
        "(B) Frozen training\nStopped at 6 Oct\n1,510 rows\nSame file each night",
        fc=FILL_TEAL,
        ec=TEAL,
        fs=13,
    )
    return save(fig, "fig_4_4_two_faults.png")


def fig_components() -> Path:
    labels = [
        "Constraints",
        "Positive reserve",
        "Other",
        "Frequency control",
        "Energy imbalance",
        "Negative reserve",
    ]
    shares = [77.3, 13.5, 4.6, 2.5, 1.7, 0.4]
    fig, ax = plt.subplots(figsize=(FIG_W, 3.2))
    y = list(range(len(labels)))[::-1]
    colours = [TEAL] + ["#94a3b8"] * 5
    ax.barh(y, shares, color=colours, height=0.62, edgecolor=WHITE, linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=13)
    ax.set_xlabel("Share of the total, per cent", fontsize=13)
    ax.set_xlim(0, 92)
    ax.tick_params(axis="both", direction="in", labelsize=12, length=4)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for yi, v in zip(y, shares):
        ax.text(v + 1.0, yi, f"{v:.1f}", va="center", fontsize=12, color=INK)
    fig.tight_layout()
    return save(fig, "fig_3_2_component_shares.png")


def fig_gates() -> Path:
    fig, ax = canvas(3.5)
    headers = ["Main model", "Sensitivity", "Left out"]
    bodies = [
        "Calendar\nHolidays\nWind\nSolar\nDemand\nReserve\nInterconnectors\nGas",
        "Extra reserve\nMore features\nHalf-hourly\nOther models",
        "No publish time\nLive-only series",
    ]
    for i, (h, b) in enumerate(zip(headers, bodies)):
        x = 0.2 + i * 3.27
        fc, ec, wt = (FILL_TEAL, TEAL, "bold") if i == 0 else (FILL, LINE, "bold")
        box(ax, x, 8.2, 3.05, 1.45, h, fc=fc, ec=ec, fs=13, weight=wt)
        box(ax, x, 0.3, 3.05, 7.6, b, fs=12)
    return save(fig, "fig_3_5_source_gates.png")


def main() -> None:
    style()
    for p in (
        fig_layers(),
        fig_cutoff(),
        fig_pipeline(),
        fig_morning_poll(),
        fig_scoring(),
        fig_faults(),
        fig_components(),
        fig_gates(),
    ):
        print(p)


if __name__ == "__main__":
    main()
