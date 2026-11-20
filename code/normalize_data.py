"""Normalize the cleaned dataset (player_seasons_clean.csv) so stats are comparable across seasons."""

# Imports: file paths and tables (DataFrames).
from pathlib import Path

import pandas as pd

# Where the cleaned dataset is read from and the normalized one is written to.
DATA = Path(__file__).parent.parent / "data"
CLEAN = DATA / "player_seasons_clean.csv"
NORMALIZED = DATA / "player_seasons_normalized.csv"

# The per-game stats we turn into z-scores.
PER_GAME_STATS = ["mp_per_game", "fga_per_game", "fg_percent", "x3p_percent",
                  "trb_per_game", "ast_per_game", "stl_per_game",
                  "blk_per_game", "tov_per_game", "pts_per_game"]

# The advanced stats we turn into z-scores (true shooting % drifts over the years).
ADVANCED_STATS = ["ts_percent"]


def add_z_scores(df, columns):
    """Add a "<stat>_z" column per stat: how far above/below that season's average."""
    # Group by season so each stat is compared only against the same season.
    by_season = df.groupby("season")
    for col in columns:
        # z = (value - season mean) / season standard deviation
        df[col + "_z"] = (df[col] - by_season[col].transform("mean")) / by_season[col].transform("std")
    return df


def normalize(df):
    """Apply the normalization steps to the cleaned dataset, one step at a time."""
    # Step 1: z-scores for the per-game stats, within each season.
    df = add_z_scores(df, PER_GAME_STATS)

    # Step 2: z-score for true shooting %, within each season.
    df = add_z_scores(df, ADVANCED_STATS)

    # Step 3: players who never attempted a three have no 3P% (blank). Give
    # them a z-score of 0, i.e. exactly the league average, so the model can
    # use every row without treating "no threes" as good or bad.
    df["x3p_percent_z"] = df["x3p_percent_z"].fillna(0)
    return df


if __name__ == "__main__":
    # Load the cleaned dataset, normalize it, save it, and print a quick check.
    cleaned = pd.read_csv(CLEAN)
    normalized = normalize(cleaned)
    normalized.to_csv(NORMALIZED, index=False)
    print(f"rows: {len(normalized)}, columns: {normalized.shape[1]}")
    z_cols = [c + "_z" for c in PER_GAME_STATS + ADVANCED_STATS]
    print(normalized[z_cols].agg(["mean", "std"]).round(2).T)
    print(f"missing z-scores: {normalized[z_cols].isna().sum().to_dict()}")
