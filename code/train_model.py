"""Train a Random Forest to predict All-NBA players from their stats.

So far this script only sets up the plan: which columns are features, how the
seasons are split into train / tune / test sets, and checks that both look right.
Everything it prints is also saved to report/model_log.txt.
"""

# Imports: file paths and tables (DataFrames).
from pathlib import Path

import pandas as pd

# Where the data is read from and where the log of printed output is saved.
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "player_seasons_normalized.csv"
LOG_FILE = ROOT / "report" / "model_log.txt"

# The label the model predicts: 1 if the player made All-NBA, else 0.
LABEL = "all_nba"

# The 18 features: z-scored stats (comparable across seasons) plus a few
# stats that are already relative to the league or the team.
# all_nba_team is NOT a feature: it only exists for All-NBA players, so it
# would give away the answer.
FEATURES = [
    "mp_per_game_z", "fga_per_game_z", "fg_percent_z", "x3p_percent_z",
    "trb_per_game_z", "ast_per_game_z", "stl_per_game_z", "blk_per_game_z",
    "tov_per_game_z", "pts_per_game_z", "ts_percent_z",
    "win_pct", "per", "ws", "bpm", "vorp", "usg_percent", "g",
]

# Seasons in each set (inclusive). Splitting by season, not by random rows,
# means the model is always tested on seasons it has never seen.
SPLITS = {
    "train": (1980, 2010),  # the model learns from these
    "tune": (2011, 2018),   # used to pick the model's settings
    "test": (2019, 2025),   # touched once at the end for the final score
}

# Printed lines are collected here so they can be saved to the log file.
log_lines = []


def log(text=""):
    """Print a line and remember it for the log file."""
    print(text)
    log_lines.append(str(text))


def split_seasons(df):
    """Split the dataset into train / tune / test sets by season."""
    return {name: df[df["season"].between(first, last)]
            for name, (first, last) in SPLITS.items()}


def check_features(df):
    """Print the feature list and check it is safe to train on."""
    # Show the features and confirm they exist and have no blanks.
    log(f"Features ({len(FEATURES)}):")
    for name in FEATURES:
        log(f"  {name}")
    log(f"All features present: {all(name in df.columns for name in FEATURES)}")
    log(f"Blank feature values: {int(df[FEATURES].isna().sum().sum())}")

    # Confirm nothing that gives away the answer is among the features.
    leaks = [c for c in (LABEL, "all_nba_team") if c in FEATURES]
    log(f"Label columns used as features (should be none): {leaks}")


def check_splits(sets, total_rows):
    """Print the size of each set and check the split is sound."""
    # One line per set: seasons, rows, All-NBA rows, share of All-NBA.
    log("\nSplit (by season):")
    for name, part in sets.items():
        first, last = SPLITS[name]
        positives = int(part[LABEL].sum())
        log(f"  {name:<5} {first}-{last} ({part['season'].nunique()} seasons): "
            f"{len(part):,} rows, {positives} All-NBA ({100 * positives / len(part):.1f}%)")

    # Every row should land in exactly one set, with no season shared.
    seasons = [set(part["season"]) for part in sets.values()]
    overlap = (seasons[0] & seasons[1]) | (seasons[0] & seasons[2]) | (seasons[1] & seasons[2])
    log(f"Rows used: {sum(len(p) for p in sets.values()):,} of {total_rows:,}")
    log(f"Seasons shared between sets (should be none): {sorted(overlap)}")

    # All-NBA picks per season: hit rate is only measured where this is 15.
    for name in ("tune", "test"):
        per_season = sets[name].groupby("season")[LABEL].sum()
        log(f"{name} set All-NBA per season: {sorted(int(n) for n in per_season.unique())}")


if __name__ == "__main__":
    # Load the data, split it by season, and run the checks.
    df = pd.read_csv(DATA)
    log(f"Loaded {len(df):,} rows from {DATA.name}\n")
    check_features(df)
    check_splits(split_seasons(df), len(df))

    # Save everything printed above to the log file.
    LOG_FILE.write_text("\n".join(log_lines) + "\n")
