"""Pre-freeze checks, development data only: (A) baseline B5 (NESO monthly BSUoS forecast spread to days) against the nested
pipeline, with vintage availability facts; (B) power of the fixed-b test on the NESO nested differentials (results/265).

B5 is raw and uncalibrated: month total in GBP m divided by days in the month, from the latest vintage uploaded before the D0 cut-off
(src/204 as-of rule; vintages uploaded on or before 2021-01-07 are flagged backfill). Reads dates <= 2025-09-27; write-once outputs.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent; RES = ROOT / "results"; EXT = ROOT / "data" / "external"
DEV_END = pd.Timestamp("2025-09-27"); SEED = 20261018
s = importlib.util.spec_from_file_location("p264", ROOT / "src" / "264_test_size_and_power_v2.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)


def write_new(path, df):
    with open(path, "xb") as fh:
        fh.write(df.to_csv(index=False).encode())


def main():
    n = pd.read_parquet(RES / "265_nested_predictions.parquet")[["date", "actual_gbp", "nested"]]
    b = pd.read_parquet(RES / "263_dev_baseline_predictions.parquet")[["date", "ridge", "hgb", "B1", "B2", "B3", "B4"]]
    v = pd.read_parquet(EXT / "bsuos_forecast_vintages.parquet")
    v["date"] = pd.to_datetime(v["delivery_date"]).dt.normalize()
    v["avail"] = pd.to_datetime(v["source_available_at_utc"], utc=True); v["cut"] = pd.to_datetime(v["cutoff_utc"], utc=True)
    assert (v.avail < v.cut).all(), "vintage available at or after the cut-off"
    v["B5"] = v["bsuos_fc_daily_cost_gbpm"] * 1e6
    m = n.merge(b, on="date").merge(v[["date", "B5", "backfill_vintage", "vintage_age_days", "avail"]], on="date", how="left")
    assert m.date.max() <= DEV_END
    rng = np.random.default_rng(SEED)
    crit = P.fixed_b_crit(1.0, rng, n=2000, paths=20000)

    # A: B5
    a = m.dropna(subset=["B5"]); ae_c = (a.actual_gbp - a.nested).abs().to_numpy(); ae_b = (a.actual_gbp - a.B5).abs().to_numpy(); d = ae_b - ae_c
    rb = np.array([ae_c[i].mean() / ae_b[i].mean() for i in P.draw(np.arange(len(d)), len(d), 14, rng)[:1500]])
    rowa = {"benchmark": "B5", "days_with_b5": len(a), "days_all": len(m), "backfill_share": float(a.backfill_vintage.astype(bool).mean()),
            "median_vintage_age_days": float(a.vintage_age_days.median()), "mae_nested": ae_c.mean(), "mae_b5": ae_b.mean(), "mae_ratio": ae_c.mean() / ae_b.mean(),
            "ratio_ci95_lo": np.quantile(rb, .025), "ratio_ci95_hi": np.quantile(rb, .975), "fixed_b_t": float(P.tstat(d[None, :], len(d))[0]), "crit": crit,
            "mean_signed_error_b5_gbp": float((a.B5 - a.actual_gbp).mean())}
    write_new(RES / "270_b5_dev_errors.csv", pd.DataFrame([rowa]))

    # B: power on nested differentials
    rows = []
    for season, mask in [("all", np.ones(len(m), bool)), ("oct_dec", m.date.dt.month.isin([10, 11, 12]).to_numpy())]:
        sub = m[mask].dropna(subset=["B2", "B3", "B4"])
        for name, bench in [("H1_nested_vs_B2", "B2"), ("H2_nested_vs_B4", "B4"), ("H3_nested_vs_B3", "B3")]:
            dd = ((sub.actual_gbp - sub[bench]).abs() - (sub.actual_gbp - sub.nested).abs()).to_numpy()
            gain = 100 * (1 - (sub.actual_gbp - sub.nested).abs().mean() / (sub.actual_gbp - sub[bench]).abs().mean())
            for kept in [1.0, 0.75, 0.5]:
                shifted = dd - (1 - kept) * dd.mean()
                for nd in [34, 60, 90, 180, 365]:
                    r = P.rejections(P.draw(shifted, nd, 14, rng), {1.0: crit})
                    rows.append({"season": season, "hypothesis": name, "dev_days": len(dd), "nested_gain_pct": gain, "gain_kept": kept, "n_days": nd, "power_fixed_b_1": r["DM_fixedb_1.0"]})
            r0 = P.rejections(P.draw(dd - dd.mean(), 34, 14, rng), {1.0: crit})
            rows.append({"season": season, "hypothesis": name, "dev_days": len(dd), "nested_gain_pct": gain, "gain_kept": 0.0, "n_days": 34, "power_fixed_b_1": r0["DM_fixedb_1.0"]})
    out = pd.DataFrame(rows); write_new(RES / "270_nested_power.csv", out)
    print(pd.DataFrame([rowa]).T.to_string())
    print(out[(out.season == "all")].pivot_table(index=["hypothesis", "nested_gain_pct", "gain_kept"], columns="n_days", values="power_fixed_b_1").round(2).to_string())


if __name__ == "__main__":
    main()
