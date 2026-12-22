"""Single reproduction path to the dissertation's headline result.

This repo has around thirty numbered scripts; most are real exploratory or
extension work, not the load-bearing chain a reviewer needs to reproduce
the headline h=48 XGBoost-vs-LEAR comparison. This script names and runs
only that chain, in order, with a full mode and a fast --smoke mode.

Does not modify, retrain in place, or replace any existing script, it only
calls them. Ingestion scripts 01-03 hit live BMRS/NESO APIs and are NOT
re-run automatically, since raw data is already fetched and cached locally,
re-fetching is a separate, deliberate action, not part of routine
reproduction.

  python src/reproduce_headline.py --smoke   (fast, --max-days 10, verifies
                                               the chain runs end to end)
  python src/reproduce_headline.py           (full, real rolling-window
                                               evaluation, this is slow,
                                               matches the actual reported
                                               results)
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = Path(__file__).parent
PROC = ROOT / "data" / "processed"


def run(args: list[str]) -> None:
    cmd = [sys.executable, *args]
    print("+", " ".join(str(a) for a in cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                     help="fast verification run with --max-days 10, not the real evaluation")
    args = ap.parse_args()

    features_path = PROC / "features.parquet"
    if not features_path.exists():
        print("Ingestion scripts 01-03 fetch from live BMRS/NESO APIs and are not")
        print("run automatically by this script. Run them yourself first if")
        print(f"{features_path} does not already exist:")
        print("  python src/01_fetch_system_prices.py")
        print("  python src/02_fetch_demand_outturn.py")
        print("  python src/03_fetch_generation_mix.py")
        print("  python src/04_build_features.py")
        return 1

    max_days = ["--max-days", "10"] if args.smoke else []
    label = "SMOKE" if args.smoke else "FULL"
    print(f"\n=== {label} run: reproducing the headline h=48 comparison ===\n")

    run([str(SRC / "05_lear_baseline.py"), "--horizon", "48", *max_days])
    run([str(SRC / "06_xgboost_model.py"), "--horizon", "48", *max_days])

    if args.smoke:
        # 08_model_comparison.py has no smoke awareness and always writes to
        # the same results/08_model_comparison_h48.csv regardless of which
        # predictions it reads, so running it here would silently rewrite the
        # real, assessed comparison file with smoke-derived numbers. Verifying
        # that 05 and 06 ran end to end is the actual point of a smoke check,
        # so stop here rather than touch that shared file.
        print("\nSMOKE run complete. 05 and 06 ran end to end without error.")
        print("The comparison step (08) is skipped in smoke mode: it always")
        print("writes results/08_model_comparison_h48.csv, the real assessed")
        print("file, with no smoke-safe filename of its own. Run without")
        print("--smoke for the real rolling-window evaluation and comparison.")
        return 0

    run([str(SRC / "08_model_comparison.py"), "--horizon", "48"])
    print("\nFULL run complete. Headline comparison: results/08_model_comparison_h48.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
