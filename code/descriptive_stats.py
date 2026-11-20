"""Descriptive statistics: tables and graphs that give an overview of the dataset."""

# Imports: file paths and tables (DataFrames).
from pathlib import Path

import pandas as pd

# Where the normalized dataset is read from, and where tables and graphs go.
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "player_seasons_normalized.csv"
TABLES = ROOT / "docs" / "tables"
FIGURES = ROOT / "docs" / "figures"


def load_data():
    """Read the normalized player-season dataset."""
    return pd.read_csv(DATA)


if __name__ == "__main__":
    # Load the dataset; the tables and graphs get added here step by step.
    df = load_data()
    print(f"loaded {len(df)} rows")
