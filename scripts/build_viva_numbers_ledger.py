"""Generate a long-form ledger from saved development evidence only."""

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/viva_numbers_development.csv"
MANIFEST = ROOT / "results/viva_numbers_development.meta.json"
FORBIDDEN = ("prospective", "holdout", "228_")

SOURCES = (
    {
        "evidence": "results/08_model_comparison_h48.csv",
        "producer": "src/08_model_comparison.py",
        "inputs": (
            "data/processed/predictions_lear_h48.parquet",
            "data/processed/predictions_xgb_h48.parquet",
            "data/processed/predictions_lstm_h48_r1.parquet",
        ),
    },
    {
        "evidence": "results/08_pairwise_dm_h48.csv",
        "producer": "src/08_model_comparison.py",
        "inputs": (
            "data/processed/predictions_lear_h48.parquet",
            "data/processed/predictions_xgb_h48.parquet",
            "data/processed/predictions_lstm_h48_r1.parquet",
        ),
    },
    {
        "evidence": "results/235_clean_daily_development_metrics.csv",
        "producer": "src/235_clean_daily_development_comparison.py",
        "inputs": ("results/234_clean_daily_development_predictions.parquet",),
    },
    {
        "evidence": "results/235_clean_daily_development_dm.csv",
        "producer": "src/235_clean_daily_development_comparison.py",
        "inputs": ("results/234_clean_daily_development_predictions.parquet",),
    },
    {
        "evidence": "results/274_leakage_premium_metrics.csv",
        "producer": "src/274_leakage_premium_dev.py",
        "inputs": ("results/274_leakage_premium_predictions.parquet",),
    },
    {
        "evidence": "results/275_big_miss_driver_summary.csv",
        "producer": "src/275_component_predictability_dev.py",
        "inputs": ("results/275_component_predictions.parquet",),
    },
    {
        "evidence": "results/score_saved_predictions.json",
        "producer": "scripts/score_saved_predictions.py",
        "inputs": (
            "results/265_nested_predictions.parquet",
            "results/263_dev_baseline_predictions.parquet",
        ),
    },
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_date(inputs: tuple[str, ...]) -> str:
    dates = []
    for name in inputs:
        frame = pd.read_parquet(ROOT / name)
        for column in ("date", "settlementDate"):
            if column in frame:
                dates.append(pd.to_datetime(frame[column]).max())
                break
    if not dates:
        raise ValueError(f"No date column in inputs: {inputs}")
    return max(dates).date().isoformat()


def flatten_json(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from flatten_json(value, path + (str(key),))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from flatten_json(value, path + (str(index),))
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield path, node


def csv_rows(source, checked_date):
    frame = pd.read_csv(ROOT / source["evidence"])
    numeric = set(frame.select_dtypes(include="number").columns)
    dimensions = [column for column in frame.columns if column not in numeric]
    for row_index, row in frame.iterrows():
        labels = {column: row[column] for column in dimensions if pd.notna(row[column])}
        for metric in numeric:
            if pd.notna(row[metric]):
                yield row_index, labels, metric, row[metric]


def json_rows(source):
    data = json.loads((ROOT / source["evidence"]).read_text(encoding="utf-8"))
    for index, (path, value) in enumerate(flatten_json(data)):
        yield index, {"json_path": ".".join(path[:-1])}, path[-1], value


def build() -> tuple[int, dict]:
    rows = []
    files = {}
    for source in SOURCES:
        names = (source["evidence"], source["producer"], *source["inputs"])
        if any(token in name.lower() for token in FORBIDDEN for name in names):
            raise ValueError(f"Forbidden evidence source: {names}")
        for name in names:
            path = ROOT / name
            if not path.exists():
                raise FileNotFoundError(path)
            files[name] = sha256(path)
        checked_date = evidence_date(source["inputs"])
        iterator = json_rows(source) if source["evidence"].endswith(".json") else csv_rows(source, checked_date)
        for row_index, labels, metric, value in iterator:
            rows.append(
                {
                    "metric": metric,
                    "value": value,
                    "dimensions": json.dumps(labels, sort_keys=True, default=str),
                    "producer_script": source["producer"],
                    "input_files": ";".join(source["inputs"]),
                    "evidence_file": source["evidence"],
                    "evidence_row": row_index,
                    "evidence_date": checked_date,
                    "scope": "development_only",
                }
            )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "scope": "development_only",
        "row_count": len(rows),
        "output": str(OUTPUT.relative_to(ROOT)),
        "output_sha256": sha256(OUTPUT),
        "files": files,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return len(rows), manifest


def main() -> None:
    count, manifest = build()
    print(
        f"scope={manifest['scope']} rows={count} "
        f"sha256={manifest['output_sha256']} output={manifest['output']}"
    )


if __name__ == "__main__":
    main()
