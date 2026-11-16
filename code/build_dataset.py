"""Build our own dataset (CSV) by merging the tables from extract_data.py.

This step only merges: one row per player per season, with every field we
extracted plus the All-NBA label. No normalization or cleaning yet; that comes
next, on top of the raw merged file written here.
"""

# Imports: file paths and tables (DataFrames), plus our extraction step.
from pathlib import Path

import pandas as pd

from extract_data import extract

# Where the raw merged dataset gets written.
OUTPUT = Path(__file__).parent / "player_seasons_raw.csv"


def build():
    """Merge the extracted tables into one row per player-season."""
    # Pull the four tables out of the raw CSVs.
    advanced, all_nba, per_game, teams = extract()

    # Join the two player stat tables (same player, season, team and games).
    players = advanced.merge(
        per_game, on=["season", "player_id", "player", "team", "g"])

    # Add each team's win percentage by team abbreviation and season.
    players = players.merge(
        teams[["season", "abbreviation", "win_pct"]],
        left_on=["season", "team"], right_on=["season", "abbreviation"],
        how="left").drop(columns="abbreviation")

    # A traded player has one row per team plus one combined row (team 2TM,
    # 3TM, ...). Mark which rows are combined and which players have several.
    players["combined"] = players["team"].str.endswith("TM")
    rows_per_player = players.groupby(["season", "player_id"])["g"].transform("size")
    stints = players[(rows_per_player > 1) & ~players["combined"]]

    # For the combined rows, calculate win percentage as the average over the
    # player's teams, weighted by games played with each team.
    weighted = (stints["win_pct"] * stints["g"]).groupby(
        [stints["season"], stints["player_id"]]).sum()
    games = stints["g"].groupby([stints["season"], stints["player_id"]]).sum()
    combined_win_pct = (weighted / games).rename("combined_win_pct")
    players = players.merge(combined_win_pct, on=["season", "player_id"], how="left")
    players.loc[players["combined"], "win_pct"] = players["combined_win_pct"]

    # Keep one row per player-season: the combined row for traded players.
    players = players[(rows_per_player.to_numpy() == 1) | players["combined"]]
    players = players.drop(columns=["combined", "combined_win_pct"])

    # Add the label: which All-NBA team (1st/2nd/3rd) the player made, if any.
    labels = all_nba[["season", "player_id", "number_tm"]].rename(
        columns={"number_tm": "all_nba_team"})
    players = players.merge(labels, on=["season", "player_id"], how="left")
    players["all_nba"] = players["all_nba_team"].notna().astype(int)

    # Only keep seasons that have All-NBA results, so unlabeled seasons are
    # not wrongly treated as "no one made it".
    players = players[players["season"] <= all_nba["season"].max()]
    return players.reset_index(drop=True)


if __name__ == "__main__":
    # Build the merged table, save it, and print a quick summary.
    dataset = build()
    dataset.to_csv(OUTPUT, index=False)
    print(f"rows: {len(dataset)}, columns: {dataset.shape[1]}")
    print(f"All-NBA rows: {dataset['all_nba'].sum()}")
    print(f"duplicate player-seasons: {dataset.duplicated(['season', 'player_id']).sum()}")
