"""Build our own clean dataset (CSV) from the raw files in data/source/.

DECISION NOTES: what we extract from each raw file
(Nothing is pulled yet; this is the plan. Column names are the raw CSV headers.)

Advanced.csv
    - g            (games)
    - usg_percent  (usage percentage)
    - vorp         (value over replacement player)
    - per          (player efficiency rating)
    - ws           (win shares)
    - bpm          (box plus/minus)
    - ts_percent   (true shooting %, our overall shooting-efficiency measure)

End of Season Teams.csv  (this is where our target label comes from)
    - number_tm    (1st / 2nd / 3rd team)
    - player
    - type         (keep only "All-NBA"; this is what we are trying to predict)
    (also needs season / player_id to line up with the stat files)

Player Per Game.csv
    - team
    - pos          (position)
    - g            (games)
    - mp_per_game  (minutes per game)
    - fga_per_game (field goal attempts per game, i.e. shot volume)
    - fg_percent   (field goal %)
    - x3p_percent  (three-point %)
    - trb_per_game (total rebounds per game)
    - ast_per_game (assists per game)
    - stl_per_game (steals per game)
    - blk_per_game (blocks per game)
    - tov_per_game (turnovers per game)
    - pts_per_game (points per game)

Team Summaries.csv
    - win percentage only, added onto each player's row by team and season.
      There is no win % column, so it is computed as w / (w + l).

Scope: seasons from 1980 on only.
"""

# Imports: file paths and tables (DataFrames).
from pathlib import Path

import pandas as pd

# Where the raw source CSVs live, and the first season we keep.
SOURCE = Path(__file__).parent.parent / "data" / "source"
FIRST_SEASON = 1980

# Columns to keep from each raw file (one list per file). season / player_id (and team for the
# team join) are kept as keys so the tables can be merged later.
ADVANCED_COLS = ["season", "player_id", "player", "team", "g",
                 "usg_percent", "vorp", "per", "ws", "bpm", "ts_percent"]
END_OF_SEASON_COLS = ["season", "type", "number_tm", "player", "player_id"]
PER_GAME_COLS = ["season", "player_id", "player", "team", "pos", "g",
                 "mp_per_game", "fga_per_game", "fg_percent", "x3p_percent",
                 "trb_per_game", "ast_per_game", "stl_per_game",
                 "blk_per_game", "tov_per_game", "pts_per_game"]
TEAM_COLS = ["season", "team", "abbreviation", "w", "l"]


def load(filename, columns):
    """Read only the wanted columns of one raw CSV, limited to our seasons."""
    
    # Read just the wanted columns, then drop seasons before our cutoff.
    df = pd.read_csv(SOURCE / filename, usecols=columns)[columns]
    return df[df["season"] >= FIRST_SEASON].reset_index(drop=True)


def extract():
    """Pull the needed fields out of each CSV into DataFrames (no merging yet)."""
    # Load the player stat tables.
    advanced = load("Advanced.csv", ADVANCED_COLS)
    per_game = load("Player Per Game.csv", PER_GAME_COLS)

    # Keep only the All-NBA rows; that is the label we predict.
    end_of_season = load("End of Season Teams.csv", END_OF_SEASON_COLS)
    all_nba = end_of_season[end_of_season["type"] == "All-NBA"].reset_index(drop=True)

    # Load team records and compute win percentage from wins and losses.
    teams = load("Team Summaries.csv", TEAM_COLS)
    teams["win_pct"] = teams["w"] / (teams["w"] + teams["l"])
    teams = teams.drop(columns=["w", "l"])

    # Hand back all four tables.
    return advanced, all_nba, per_game, teams


if __name__ == "__main__":
    # Quick check: load everything and print each table's size.
    advanced, all_nba, per_game, teams = extract()
    for name, df in [("advanced", advanced), ("all_nba", all_nba),
                     ("per_game", per_game), ("teams", teams)]:
        print(f"{name}: {df.shape}")
