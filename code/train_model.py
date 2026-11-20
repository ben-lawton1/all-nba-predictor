"""Train a Random Forest to predict All-NBA players from their stats.

It sets up the plan (which columns are features, how the seasons are split into
train / tune / test sets), then trains a first Random Forest on the train set and
scores it on the tune set, next to a simple baseline. The test set is not used yet.
Everything it prints is also saved to report/model_log.txt.
"""

# Imports: file paths and tables (DataFrames).
import re
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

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

# How many players each season's All-NBA teams have, and so how many we pick.
TOP_N = 15

# Settings for the first Random Forest (not tuned yet).
FIRST_FOREST = {
    "n_estimators": 300,         # number of trees
    "class_weight": "balanced",  # only ~4% of rows are All-NBA, so weight them up
    "random_state": 42,          # fixed so the result is reproducible
    "n_jobs": -1,                # use all CPU cores
}

# Printed lines are collected here so they can be saved to the log file.
log_lines = []


def log(text=""):
    """Print a line and remember it for the log file."""
    print(text)
    log_lines.append(str(text))


def replace_log_section(heading, lines):
    """Add or replace one titled section in the log, leaving other sections alone."""
    # Split the existing log into its "=== heading ===" sections.
    existing = LOG_FILE.read_text() if LOG_FILE.exists() else ""
    parts = re.split(r"(?m)^(?==== )", existing)
    kept = [part for part in parts if part.strip() and not part.startswith(heading)]

    # Put the new section at the end, with a blank line between sections.
    kept.append("\n".join(lines) + "\n")
    LOG_FILE.write_text("\n".join(part.rstrip("\n") + "\n" for part in kept))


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


def top_n_hits(part, scores):
    """For each season, pick the TOP_N highest-scored players and count how many
    really made All-NBA. Returns one hit count per season."""
    # Attach the scores, sort best first, and keep each season's top picks.
    scored = part.assign(score=scores).sort_values("score", ascending=False, kind="stable")
    picks = scored.groupby("season").head(TOP_N)

    # Count real All-NBA players among the picks, per season.
    return picks.groupby("season")[LABEL].sum()


def report_hits(name, hits):
    """Log a method's hits per season and its overall hit rate."""
    # One line with each season's hits, then the overall rate.
    log(f"\n{name}")
    log("  hits per season: " + ", ".join(f"{year}: {int(n)}/{TOP_N}" for year, n in hits.items()))
    log(f"  hit rate: {hits.sum()} of {TOP_N * len(hits)} = {hits.sum() / (TOP_N * len(hits)):.1%}")


def run_models(sets):
    """Score a points-per-game baseline and the first Random Forest on the tune set."""
    train, tune = sets["train"], sets["tune"]
    log("\nScored on the tune set (2011-2018), top-15 hit rate per season:")

    # Baseline: just pick the 15 highest scorers each season.
    report_hits("Baseline: top 15 by points per game",
                top_n_hits(tune, tune["pts_per_game"]))

    # First Random Forest: learn from the train seasons, then give every tune
    # player a probability of making All-NBA and pick the top 15 per season.
    forest = RandomForestClassifier(**FIRST_FOREST)
    forest.fit(train[FEATURES], train[LABEL])
    probabilities = forest.predict_proba(tune[FEATURES])[:, 1]
    report_hits("First Random Forest (untuned)",
                top_n_hits(tune, pd.Series(probabilities, index=tune.index)))


if __name__ == "__main__":
    # Load the data, split it by season, and run the checks.
    df = pd.read_csv(DATA)
    log(f"Loaded {len(df):,} rows from {DATA.name}\n")
    check_features(df)
    sets = split_seasons(df)
    check_splits(sets, len(df))
    run_models(sets)

    # Save everything printed above to the log file.
    LOG_FILE.write_text("\n".join(log_lines) + "\n")
