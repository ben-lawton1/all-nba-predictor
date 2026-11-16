"""Clean and normalize the merged dataset (player_seasons_raw.csv) into our final training CSV."""

# Imports: file paths and tables (DataFrames).
from pathlib import Path

import pandas as pd

# Where the raw dataset is read from and the cleaned one is written to.
DATA = Path(__file__).parent.parent / "data"
RAW = DATA / "player_seasons_raw.csv"
CLEAN = DATA / "player_seasons_clean.csv"

# The seasons we keep (inclusive).
FIRST_SEASON = 1980
LAST_SEASON = 2025


def clean(df):
    """Apply the cleaning steps to the raw dataset, one step at a time."""
    # Step 1: keep only the seasons from 1980 through 2025.
    df = df[(df["season"] >= FIRST_SEASON) & (df["season"] <= LAST_SEASON)]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    # Load the raw dataset, clean it, save it, and print the row counts.
    raw = pd.read_csv(RAW)
    cleaned = clean(raw)
    cleaned.to_csv(CLEAN, index=False)
    print(f"rows: {len(raw)} -> {len(cleaned)}")
