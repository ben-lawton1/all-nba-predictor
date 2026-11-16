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

# Players below both of these are treated as noise and removed.
MIN_GAMES = 40
MIN_MINUTES = 20


def clean(df):
    """Apply the cleaning steps to the raw dataset, one step at a time."""
    # Step 1: keep only the seasons from 1980 through 2025.
    df = df[(df["season"] >= FIRST_SEASON) & (df["season"] <= LAST_SEASON)]

    # Step 2: drop players who played under 40 games AND under 20 minutes per
    # game; they are never real All-NBA candidates (this is mostly noise).
    low_games = df["g"] < MIN_GAMES
    low_minutes = df["mp_per_game"] < MIN_MINUTES
    df = df[~(low_games & low_minutes)]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    # Load the raw dataset, clean it, save it, and print the row counts.
    raw = pd.read_csv(RAW)
    cleaned = clean(raw)
    cleaned.to_csv(CLEAN, index=False)
    print(f"rows: {len(raw)} -> {len(cleaned)}")
