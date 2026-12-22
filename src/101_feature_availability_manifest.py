"""Audit the forecast-time admissibility of the declared h=48 feature set."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def classify_feature(feature: str, horizon: int) -> dict[str, str]:
    """Return the evidence rule that permits or rejects one feature."""
    if feature in {"hour", "half_hour", "day_of_week", "month", "is_weekend", "season"}:
        return {
            "feature": feature,
            "family": "deterministic_calendar",
            "availability_rule": "Known before delivery day from the calendar.",
            "evidence": "Deterministic date and settlement-period derivation.",
            "status": "PASS",
        }

    if "_lag" in feature:
        suffix = feature.rsplit("_lag", maxsplit=1)[1]
        if suffix.isdigit() and int(suffix) >= horizon:
            return {
                "feature": feature,
                "family": "realised_lag",
                "availability_rule": (
                    f"Lag is {suffix} settlement periods, at least the h={horizon} horizon."
                ),
                "evidence": "Lag naming rule enforced by src/05_lear_baseline.py.",
                "status": "PASS",
            }

    return {
        "feature": feature,
        "family": "unclassified",
        "availability_rule": f"No admissibility rule exists for h={horizon}.",
        "evidence": "Manual source and publication-time review required.",
        "status": "FAIL",
    }


def build_manifest(features: list[str], horizon: int) -> pd.DataFrame:
    """Build a manifest and fail closed for unknown feature families."""
    manifest = pd.DataFrame(classify_feature(feature, horizon) for feature in features)
    manifest.insert(0, "horizon_settlement_periods", horizon)
    return manifest


def load_lear_module():
    spec = importlib.util.spec_from_file_location("lear_baseline", ROOT / "src" / "05_lear_baseline.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load src/05_lear_baseline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(horizon: int) -> None:
    features = pd.read_parquet(PROC / "features.parquet")
    lear = load_lear_module()
    declared = lear.admissible_features(features, horizon)
    manifest = build_manifest(declared, horizon)
    failures = manifest.loc[manifest["status"].eq("FAIL")]
    if not failures.empty:
        raise ValueError(f"Undocumented feature availability: {failures['feature'].tolist()}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / f"101_feature_availability_manifest_h{horizon}.csv"
    manifest.to_csv(output, index=False)
    summary = (
        f"# Feature availability manifest, h={horizon}\n\n"
        f"Declared features: {len(manifest)}. Failed classifications: 0.\n\n"
        "This schema audit proves the model feature-selection rule. It does not replace "
        "source-level vintage audits, which remain required for externally published forecasts.\n"
    )
    (RESULTS / f"101_feature_availability_manifest_h{horizon}.md").write_text(summary, encoding="utf-8")
    print(manifest.to_string(index=False))
    print(f"Wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=48, choices=[1, 48])
    main(parser.parse_args().horizon)
