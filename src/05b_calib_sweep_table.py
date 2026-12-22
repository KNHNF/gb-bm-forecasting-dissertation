"""Collate the LEAR calibration-window sensitivity runs into one table.

Reads the per-window metric CSVs written by 05_lear_baseline.py at h=48
(--calib 365 / 730 / 1095) and writes results/05_calib_sweep_h48.csv for
the report's Design justification.

The benchmark rows are identical across windows (same test set), which is
the check that the three runs are comparable; this script asserts it.

Run 05_lear_baseline.py for all three windows first.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"

WINDOWS = {365: "05_lear_metrics_h48_c365.csv",
           730: "05_lear_metrics_h48.csv",
           1095: "05_lear_metrics_h48_c1095.csv"}


def main():
    frames = []
    for calib, fname in WINDOWS.items():
        d = pd.read_csv(RESULTS / fname)
        d.insert(0, "calib_days", calib)
        frames.append(d)
    sweep = pd.concat(frames, ignore_index=True)

    bench = sweep[sweep["model"] == "naive_lag48"]
    for level in bench["level"].unique():
        maes = bench.loc[bench["level"] == level, "MAE"].round(6).unique()
        assert len(maes) == 1, f"benchmark differs across windows at {level}"

    out = RESULTS / "05_calib_sweep_h48.csv"
    sweep.to_csv(out, index=False)

    view = sweep[sweep["model"] == "lear"].pivot(
        index="calib_days", columns="level", values="rMAE_vs_naive_lag48")
    print("LEAR rMAE vs naive_lag48, h=48 (lower is better)")
    print(view.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
