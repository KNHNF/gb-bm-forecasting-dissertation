"""Compare the frozen forecast inputs with the development table contract."""

import ast
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORECAST = ROOT / "src" / "244_write_prospective_clean_forecast.py"
BUILDER = ROOT / "src" / "233_build_clean_daily_development_features.py"
METADATA = {"date", "neso_daily_cost_gbp", "is_core_complete", "is_wider_complete", "is_br_complete", "cutoff_rule"}
CALENDAR = {"day_of_week", "dow_sin", "dow_cos", "month_sin", "month_cos"}


def assignment(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {name}")


def check(table_columns=None, forecast_features=None):
    forecast_tree = ast.parse(FORECAST.read_text(encoding="utf-8"))
    builder_tree = ast.parse(BUILDER.read_text(encoding="utf-8"))
    features = set(forecast_features if forecast_features is not None else assignment(forecast_tree, "FEATURES"))
    sources = assignment(builder_tree, "SOURCES")
    source_columns = {column for _, columns in sources.values() for column in columns}
    allowed = source_columns | CALENDAR
    table = set(table_columns if table_columns is not None else allowed | METADATA)
    rows = []
    for column in sorted(table | features):
        if column in METADATA and column not in features:
            continue
        status = "PASS" if column in allowed and (column not in features or column in table) else "FAIL"
        rows.append((column, "yes" if column in features else "no", status))
    return rows


def main():
    columns = None
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python scripts/check_feature_leakage.py [feature_table.parquet]")
    if len(sys.argv) == 2:
        import pandas as pd

        columns = pd.read_parquet(sys.argv[1]).columns
    rows = check(table_columns=columns)
    print("column | forecast input | check")
    for column, used, status in rows:
        print(f"{column} | {used} | {status}")
    if any(status == "FAIL" for _, _, status in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
