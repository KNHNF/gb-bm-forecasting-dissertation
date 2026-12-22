"""All report figures except E.1 and D.2, in one style. Reads saved results only; no fitting and no new tests."""
import json
from pathlib import Path
import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES, FIGS = ROOT / "results", ROOT / "report/drafts/figures"
OUT = FIGS / "style_22dec2026_v2"
AUDIT = ROOT / "report/drafts/article_H_secondary_audit_20dec2026"
# Ridge blue, HGB orange, actual cost black; B6 green dashed, B4 grey dash-dot; purple is the selected forecast.
RIDGE, HGB, ACTUAL, B6, B4, SELECTOR = "#1f5f99", "#c8501e", "#000000", "#2e7d4f", "#767676", "#7b4fa3"
INK, GREY, PALE = "#000000", "#767676", "#b5b5b5"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 10,
    "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GREY, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e3e3e3", "grid.linewidth": 0.7, "legend.frameon": False, "savefig.dpi": 300,
    "lines.linewidth": 1.8,
})
WIDTH = 6.2


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)


def butcher():
    # Values: Butcher, Jackson and Tadikonda (2023), p. 9, Table 2.
    rows = [("Total, original model", 78, 209), ("Total, Prophet", 73, 208),
            ("Constraints, original model", 38, 167), ("Constraints, Prophet", 37, 175)]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8), layout="constrained")
    y = np.arange(len(rows))
    for col, off, colour, label in [(1, -0.19, RIDGE, "Actual inputs"), (2, 0.19, HGB, "Forecast inputs")]:
        bars = ax.barh(y + off, [r[col] for r in rows], 0.36, color=colour, label=label)
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 235), xlabel="Monthly MAE (unit not stated in the source)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.1)
    save(fig, "final_2_1_butcher.png")


def inputs():
    arms = {"B_vintage": "Later forecasts", "B_leaky": "Later forecasts plus\nD-1 Elexon costs",
            "B_neso_lag": "Same, plus\nD-1 NESO cost", "C_demand_only": "Replace demand\nforecast only",
            "C_perfect": "Replace forecasts with\navailable readings", "C_plus_forecasts": "Add readings and\nkeep the forecasts"}
    d = pd.read_csv(RES / "274_leakage_premium_metrics.csv").set_index(["subset", "arm"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9), layout="constrained")
    for subset, days, off, hatch in [("all", 779, -0.19, None), ("top_decile_cost", 78, 0.19, "////")]:
        r = d.loc[subset].loc[list(arms)]
        assert (r.days == days).all()
        ratio = r.mae_ratio_vs_a.to_numpy()
        ax.barh(np.arange(len(arms)) + off, ratio - 1, 0.34, left=1, hatch=hatch, edgecolor="white", lw=0.5,
                color=[RIDGE if v < 1 else HGB for v in ratio], alpha=1 if hatch is None else 0.65)
        ax.errorbar(ratio, np.arange(len(arms)) + off, fmt="none", ecolor=INK, elinewidth=1, capsize=2,
                    xerr=[ratio - r.ratio_ci95_lo, r.ratio_ci95_hi - ratio])
    ax.axvline(1, color=INK, lw=1)
    ax.set_yticks(range(len(arms)), arms.values())
    ax.set(ylim=(5.5, -0.5), xlim=(0.8, 1.4), xlabel="MAE / MAE with original inputs (below 1: lower error)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color="#555555", label="All 779 days"),
                       Patch(facecolor="#999999", hatch="////", edgecolor="white", label="78 most expensive days")],
              ncol=2, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.1)
    save(fig, "final_6_2_inputs.png")


def live_ratios(score):
    names = {"B6": "calendar + Elexon", "B4": "Elexon regression", "B3": "wind and demand"}
    hyp = score["results"]["hypotheses"]
    live = pd.read_csv(RES / "277_protocol261_daily_dissertation_look.csv")
    ridge = (live.fc_ridge - live.actual_gbp).abs().mean()
    assert round(ridge / 1e6, 2) == 10.84
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4), layout="constrained")
    values = [ridge] + [h["benchmark_mae"] for h in hyp]
    bars = ax.barh(range(4), np.array(values) / 1e6, 0.6, color=[RIDGE] + [PALE] * 3)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    for i, h in enumerate(hyp, start=1):
        lo, hi = h["ratio_ci95_block_bootstrap"]
        assert h["rejects"] and abs(ridge / h["benchmark_mae"] - h["mae_ratio"]) < 1e-6
        ax.text(17, i, f"{h['mae_ratio']:.3f} [{lo:.3f}-{hi:.3f}], t={h['t_fixed_b_1.0']:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(4), ["Fixed Ridge"] + [f"{h['hypothesis']}: {h['benchmark']} {names[h['benchmark']]}" for h in hyp])
    ax.invert_yaxis()
    ax.set(xlim=(0, 30), xticks=[0, 5, 10, 15], xlabel="MAE, GBP million per day (text: ratio)")
    ax.spines["bottom"].set_bounds(0, 15)
    ax.grid(False)
    save(fig, "final_6_3_live_ratios.png")


def daily(live):
    d = live.set_index("delivery_date").reindex(pd.date_range("2026-10-21", "2026-11-27"))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
    for i, day in enumerate(d.index[d.actual_gbp.isna()]):
        ax.axvspan(day - pd.Timedelta("12h"), day + pd.Timedelta("12h"), color="#dedcd2", lw=0, label=None if i else "Not scored")
    for col, label, colour, ls in [("actual_gbp", "Actual cost", ACTUAL, "-"), ("fc_ridge", "Fixed Ridge", RIDGE, "-"), ("fc_B6", "B6", B6, "--")]:
        ax.plot(d.index, d[col] / 1e6, ls, color=colour, marker="o", ms=3, label=label)
    ax.set_ylabel("GBP million per day")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.WE))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.1, columnspacing=1.4)
    save(fig, "final_6_4_daily.png")


def distributions(live, dev):
    q90 = dev.actual_gbp.quantile(0.9) / 1e6
    assert round(q90, 2) == 12.91 and len(dev) == 779 and (live.actual_gbp / 1e6 > q90).sum() == 20
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, sharey=True, layout="constrained")
    bins = np.arange(-5, 80, 5)
    for ax, v, label, colour in [(axes[0], dev.actual_gbp, "779 historical days", PALE), (axes[1], live.actual_gbp, "35 live days", RIDGE)]:
        assert v.max() / 1e6 < bins[-1] and v.min() / 1e6 >= bins[0]
        ax.hist(v / 1e6, bins, weights=np.full(len(v), 100 / len(v)), color=colour, edgecolor="white")
        ax.axvline(q90, color=INK, ls=":", lw=1.4)
        ax.set_title(label, loc="right")
        ax.grid(axis="x", visible=False)
    axes[0].text(q90 + 0.8, axes[0].get_ylim()[1] * 0.75, "historical 90th percentile", fontsize=9)
    axes[1].set_xlabel("Daily balancing cost, GBP million")
    fig.supylabel("Share of days, %", fontsize=10)
    save(fig, "final_6_5_distributions.png")


def murphy():
    d = pd.read_csv(AUDIT / "murphy_elementary_components.csv")
    x = d.threshold_gbp / 1e6
    style = {"ridge": ("Fixed Ridge", RIDGE, "-"), "hgb": ("Fixed HGB", HGB, ":"), "B4": ("B4 Elexon", B4, "-."), "B6": ("B6 combined", B6, "--")}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.9), sharey=True, layout="constrained")
    for ax, w in zip(axes, (0.1, 0.5, 0.9)):
        for arm, (label, colour, ls) in style.items():
            ax.step(x, (1 - w) * d[f"{arm}_over"] + w * d[f"{arm}_under"], where="post", color=colour, ls=ls, lw=1.4, label=label)
        ax.set_title(f"Underforecast\nweight {w}")
        ax.set_xticks([0, 25, 50, 75])
    axes[0].set_ylabel("Mean elementary loss")
    axes[1].set_xlabel("Cost threshold, GBP million")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="outside upper center", columnspacing=1.2, handlelength=1.8)
    save(fig, "final_D_1_murphy.png")


def flow(name, height, rows):
    fills = ["#dce8f4", "#fbe9dc"]
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    w, gap, pad = 1.84, 0.3, 0.04
    h = (height - 2 * pad - gap * (len(rows) - 1)) / len(rows)
    for j, row in enumerate(rows):
        y = pad + j * (h + gap)
        for i, (title, body) in enumerate(row):
            x = pad + i * (w + gap)
            ax.add_patch(plt.Rectangle((x, y), w, h, fc=fills[j % 2], ec=INK, lw=1))
            ax.text(x + w / 2, y + h * 0.27, title, ha="center", va="center", weight="bold")
            ax.text(x + w / 2, y + h * 0.66, body, ha="center", va="center", fontsize=9)
            if i:
                ax.annotate("", (x, y + h / 2), (x - gap, y + h / 2), arrowprops={"arrowstyle": "->", "color": INK})
    save(fig, name)


def diagrams():
    flow("final_3_1_cutoff.png", 1.05, [[("Training labels", "Cost dates D-15\nor earlier"),
                                         ("Forecast issue", "Day D-1\nLate run 23:49"),
                                         ("Delivery / score", "D starts at midnight\nScore after release")]])
    flow("final_3_2_workflow.png", 2.3, [
        [("1. Evening", "17:15 UTC\nforecast inputs"), ("2. Late capture", "23:49 London\nupdate inputs"),
         ("3. Assemble", "Merge inputs for\nthe delivery date")],
        [("4. Write", "Forecast and\nbenchmarks"), ("5. Verify", "39 checks;\nGitHub receipt"),
         ("6. Score", "When complete\nNESO cost arrives")]])


def training():
    r = pd.read_csv(FIGS / "training_window_metadata_2026-12-11.csv",
                    parse_dates=["delivery_date", "training_label_end"]).sort_values("delivery_date")
    x, y = r.delivery_date, r.training_label_end
    assert x.tolist() == list(pd.date_range("2026-10-21", "2026-11-27"))
    assert y.eq(pd.Timestamp("2026-10-06")).all() and r.training_rows.eq(1510).all()
    age = (x - y).dt.days
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8), layout="constrained")
    ax.fill_between(x, 15, age, color=HGB, alpha=0.22, lw=0)
    ax.plot(x, age, color=HGB, label="Age of last training date")
    ax.axhline(15, color=INK, ls="--", lw=1.2, label="15-day limit")
    for i in (0, len(x) - 1):
        ax.annotate(f"{age.iloc[i]} days", (x.iloc[i], age.iloc[i]), (0, 6), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x.iloc[[0, 7, 14, 21, 28, 37]])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set(xlabel="Forecast delivery date, 2026", ylabel="Days", ylim=(0, 60))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "final_4_1_training.png")


def baselines():
    t = pd.read_csv(RES / "266_nested_vs_baselines_tests.csv").set_index("benchmark")
    names = {"B1": "Calendar", "B2": "Recent costs", "B6": "B1 and B4 mean", "B4": "Elexon estimate", "B3": "Wind and demand"}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    for i, k in enumerate(names):
        r = t.loc[k]
        assert r.days == 779
        ax.errorbar(r.mae_ratio, i, xerr=[[r.mae_ratio - r.ratio_ci95_lo], [r.ratio_ci95_hi - r.mae_ratio]],
                    fmt="o", color=RIDGE if r.reject_one_sided_5pct else GREY, ms=6, capsize=3, elinewidth=2)
        ax.annotate(f"{r.mae_ratio:.3f}", (r.mae_ratio, i), (0, 6), textcoords="offset points", ha="center", fontsize=9)
        verdict = "rejected" if r.reject_one_sided_5pct else "not rejected"
        ax.text(1.03, i, f"t = {r.fixed_b_t:.2f}, {verdict}", va="center", fontsize=9)
    ax.axvline(1, color=GREY, ls="--", lw=1.2)
    ax.set_yticks(range(5), [f"{k} {v}\n(GBP {t.loc[k].mae_benchmark / 1e6:.2f}m/day)" for k, v in names.items()])
    ax.set(xlim=(0.45, 1.3), ylim=(4.5, -0.6), xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], xlabel="Selector MAE / benchmark MAE")
    ax.grid(axis="y", visible=False)
    save(fig, "final_6_1_baselines.png")


def cashflows():
    c = pd.read_csv(ROOT / "data/raw/bm_cashflows/daily_unit_cashflows.csv")
    date = next(k for k in c.columns if "date" in k.lower())
    c = c[c[date].between("2023-07-02", "2025-09-27")]
    assert c[date].nunique() == 819
    units = pd.read_csv(ROOT / "data/raw/elexon_bm_units_2026-12-19.csv").drop_duplicates("elexonBmUnit")
    group = {"CCGT": "Gas", "OCGT": "Gas", "WIND": "Wind", "BIOMASS": "Biomass", "PS": "Pumped storage",
             "NPSHYD": "Hydro", "COAL": "Coal"}
    fuel = c.bmUnit.map(units.set_index("elexonBmUnit").fuelType)
    c["fuel"] = fuel.map(group).fillna(fuel.map(lambda f: "Other classified", na_action="ignore")).fillna("Unclassified")
    order = ["Gas", "Wind", "Biomass", "Pumped storage", "Hydro", "Coal", "Other classified", "Unclassified"]
    t = c.pivot_table(index="fuel", columns="side", values="totalCashflow", aggfunc="sum", fill_value=0).loc[order] / 1e9
    print(t.round(3))
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), layout="constrained")
    y = np.arange(len(order))
    ax.barh(y - 0.18, t.offer, 0.34, color=RIDGE, label="Offers (increase output)")
    ax.barh(y + 0.18, t.bid, 0.34, color=HGB, label="Bids (reduce output)")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("Indicative cashflow, GBP billion")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "final_E_2_cashflows.png")


def weekly(dev):
    d = dev.assign(date=pd.to_datetime(dev.date)).set_index("date")[["actual_gbp", "nested"]].resample("W").mean() / 1e6
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0), layout="constrained")
    ax.plot(d.index, d.actual_gbp, color=ACTUAL, lw=1.2, label="Actual cost")
    ax.plot(d.index, d.nested, "--", color=SELECTOR, lw=1.2, label="Selected forecast")
    ax.set_ylabel("Mean daily cost that week, GBP million")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "final_E_3_weekly.png")


def history():
    d = pd.read_parquet(ROOT / "data/processed/neso_daily_target.parquet")
    s = d.set_index(pd.to_datetime(d.date)).neso_daily_cost_gbp.sort_index() / 1e6
    assert len(s) == 3110 and round(s.sum()) == 16237
    s = s.asfreq("D")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0), layout="constrained")
    ax.plot(s.index, s, color=PALE, lw=0.6, label="Daily cost")
    ax.plot(s.index, s.rolling(30, min_periods=25).mean(), color=RIDGE, lw=1.4, label="30-day mean")
    ax.set_ylabel("Daily balancing cost, GBP million")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "final_E_4_history.png")


# figure file -> (figure number, function, inputs)
SOURCES = {
    "final_E_4_history.png": ("3.1", "history", ["data/processed/neso_daily_target.parquet"]),
    "final_2_1_butcher.png": ("2.1", "butcher", []),
    "final_3_1_cutoff.png": ("3.2", "diagrams", []),
    "final_3_2_workflow.png": ("3.3", "diagrams", []),
    "final_4_1_training.png": ("4.1", "training", ["report/drafts/figures/training_window_metadata_2026-12-11.csv"]),
    "final_6_1_baselines.png": ("6.1", "baselines", ["results/266_nested_vs_baselines_tests.csv"]),
    "final_6_2_inputs.png": ("6.2", "inputs", ["results/274_leakage_premium_metrics.csv"]),
    "final_6_3_live_ratios.png": ("6.3", "live_ratios", ["results/277_protocol261_score_dissertation_look.json",
                                                         "results/277_protocol261_daily_dissertation_look.csv"]),
    "final_6_4_daily.png": ("6.4", "daily", ["results/277_protocol261_daily_dissertation_look.csv"]),
    "final_6_5_distributions.png": ("6.5", "distributions", ["results/277_protocol261_daily_dissertation_look.csv",
                                                             "results/265_nested_predictions.parquet"]),
    "final_D_1_murphy.png": ("D.1", "murphy", ["report/drafts/article_H_secondary_audit_20dec2026/murphy_elementary_components.csv"]),
    "final_E_2_cashflows.png": ("E.1", "cashflows", ["data/raw/bm_cashflows/daily_unit_cashflows.csv",
                                                     "data/raw/elexon_bm_units_2026-12-19.csv"]),
    "final_E_3_weekly.png": ("E.2", "weekly", ["results/265_nested_predictions.parquet"]),
}


def provenance():
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    rows = [{"figure": n, "function": f, "input": i or "values typed from the cited source or a diagram",
             "input_sha256": digest(ROOT / i) if i else "", "output": name, "output_sha256": digest(OUT / name)}
            for name, (n, f, inputs) in SOURCES.items() for i in inputs or [""]]
    pd.DataFrame(rows).to_csv(OUT / "figure_provenance.csv", index=False)


if __name__ == "__main__":
    score = json.loads((RES / "277_protocol261_score_dissertation_look.json").read_text(encoding="utf-8"))
    live = pd.read_csv(RES / "277_protocol261_daily_dissertation_look.csv", parse_dates=["delivery_date"]).sort_values("delivery_date")
    dev = pd.read_parquet(RES / "265_nested_predictions.parquet")
    assert len(live) == 35
    butcher(); inputs(); live_ratios(score); daily(live); distributions(live, dev); murphy()
    diagrams(); training(); baselines(); weekly(dev)
    # raw and processed data are not redistributed, so a public clone lacks these inputs
    missing = [i for _, _, inputs in SOURCES.values() for i in inputs if not (ROOT / i).exists()]
    for build in (cashflows, history):
        if any(i in missing for _, f, inputs in SOURCES.values() if f == build.__name__ for i in inputs):
            print(f"skipped {build.__name__}: input not in this copy")
        else:
            build()
    if not missing:
        provenance()
