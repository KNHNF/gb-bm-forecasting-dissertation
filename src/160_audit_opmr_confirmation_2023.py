"""Collect an independently scored OPMR selection using the fixed D-1 rule."""
from __future__ import annotations

import argparse
import importlib.util
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).parent.parent


def load_audit_module():
    spec = importlib.util.spec_from_file_location("opmr_audit", ROOT / "src" / "158_audit_opmr_development_coverage.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument("--label", default="confirmation_2023")
    args = parser.parse_args()
    audit_module = load_audit_module()
    response = requests.get(audit_module.URL, timeout=60)
    response.raise_for_status()
    content = response.content
    selected = audit_module.select_as_of(pd.read_csv(BytesIO(content)), args.start, args.end)
    summary = pd.DataFrame([audit_module.audit(selected, args.start, args.end, sha256(content).hexdigest())])
    summary.to_csv(ROOT / "results" / f"160_opmr_{args.label}_coverage_audit.csv", index=False)
    selected.to_parquet(ROOT / "data" / "processed" / f"opmr_h48_context_{args.label}.parquet", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
