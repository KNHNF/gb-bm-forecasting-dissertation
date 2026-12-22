"""Write the existing engineered feature table to a local ArcticDB LMDB library.

This is additive: it never changes data/processed/features.parquet. Re-running
the script writes a new ArcticDB version of the same ``features`` symbol.
"""

import sys
from pathlib import Path

import pandas as pd
from arcticdb import Arctic
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arcticdb_features import (
    ARCTIC_STORE_PATH,
    ARCTIC_URI,
    LIBRARY_NAME,
    SYMBOL_NAME,
    load_features,
)


def main() -> None:
    parquet_path = ROOT / "data" / "processed" / "features.parquet"
    ARCTIC_STORE_PATH.mkdir(parents=True, exist_ok=True)
    original = pd.read_parquet(parquet_path)

    store = Arctic(ARCTIC_URI)
    if not store.has_library(LIBRARY_NAME):
        store.create_library(LIBRARY_NAME)
    library = store.get_library(LIBRARY_NAME)
    version = library.write(SYMBOL_NAME, original, prune_previous_versions=False)

    restored = load_features()
    assert_frame_equal(original, restored, check_dtype=True, check_exact=True)

    print(f"Wrote ArcticDB symbol '{SYMBOL_NAME}' version {version.version}")
    print(f"Round-trip check passed: {original.shape[0]} rows x {original.shape[1]} columns")


if __name__ == "__main__":
    main()
