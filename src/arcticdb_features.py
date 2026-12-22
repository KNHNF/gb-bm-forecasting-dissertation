"""Local ArcticDB access for the engineered feature table proof of concept."""

from pathlib import Path

import pandas as pd
from arcticdb import Arctic


ROOT = Path(__file__).parent.parent
ARCTIC_STORE_PATH = ROOT / "data" / "derived" / "arcticdb"
ARCTIC_URI = "lmdb://" + str(ARCTIC_STORE_PATH)
LIBRARY_NAME = "features"
SYMBOL_NAME = "features"


def load_features() -> pd.DataFrame:
    """Return the latest version of the engineered feature-table symbol."""
    store = Arctic(ARCTIC_URI)
    if not store.has_library(LIBRARY_NAME):
        raise FileNotFoundError(
            "ArcticDB feature library is missing. Run scripts/09_arcticdb_migrate.py first."
        )
    library = store.get_library(LIBRARY_NAME)
    if not library.has_symbol(SYMBOL_NAME):
        raise FileNotFoundError(
            "ArcticDB features symbol is missing. Run scripts/09_arcticdb_migrate.py first."
        )
    return library.read(SYMBOL_NAME).data
