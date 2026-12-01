"""Shared setup for the tests: import path and small made-up datasets.

The fixtures are tiny hand-written tables where the right answer is obvious, so
a failing test points straight at the rule that broke.
"""

# Imports: paths, tables and pytest.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Let the tests import the scripts in code/ (for example `import clean_data`).
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))


@pytest.fixture
def raw_players():
    """Players built to hit each cleaning rule once (seasons, games, minutes)."""
    rows = [
        # name,        season, games, minutes, all_nba, what the cleaning should do
        ("star",        2025,   82,    34.0,    1),  # kept
        ("noise",       2025,   30,    15.0,    0),  # removed: under 40 games AND under 20 minutes
        ("few_games",   2025,   30,    28.0,    0),  # kept: only the games are low
        ("low_minutes", 2025,   70,    12.0,    0),  # kept: only the minutes are low
        ("first_year",  1980,   60,    25.0,    0),  # kept: first season we use
        ("too_early",   1979,   60,    25.0,    0),  # removed: before 1980
        ("too_late",    2026,   60,    25.0,    0),  # removed: after 2025
    ]
    return pd.DataFrame(rows, columns=["player", "season", "g", "mp_per_game", "all_nba"])


@pytest.fixture
def stats_two_seasons():
    """Two seasons of four players, on very different scales, for the z-scores.

    Season 1 stats are 1-4 and season 2 stats are 10-40, so a player who is
    "second best" in each season should get the same z-score in both.
    """
    stats = ["mp_per_game", "fga_per_game", "fg_percent", "x3p_percent",
             "trb_per_game", "ast_per_game", "stl_per_game", "blk_per_game",
             "tov_per_game", "pts_per_game", "ts_percent"]

    # Build four players per season, each stat scaled by the season.
    frames = []
    for season, scale in ((2001, 1), (2002, 10)):
        frame = pd.DataFrame({stat: np.array([1.0, 2.0, 3.0, 4.0]) * scale for stat in stats})
        frame.insert(0, "player", ["a", "b", "c", "d"])
        frame.insert(0, "season", season)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)

    # Player "a" in season 1 never attempted a three, so has no 3P% (blank).
    data.loc[0, "x3p_percent"] = np.nan
    return data


@pytest.fixture
def ranked_seasons():
    """Two seasons of 20 players with scores, to check picking the top 15.

    Players are ranked 1 (best score) to 20 in each season.
      2020: ranks 1-10 and 16-20 are All-NBA, so the top 15 holds 10 of them.
      2021: ranks 1-15 are All-NBA, so the top 15 holds all 15.
    """
    frames = []
    for season, all_nba_ranks in ((2020, set(range(1, 11)) | set(range(16, 21))),
                                  (2021, set(range(1, 16)))):
        ranks = list(range(1, 21))
        frames.append(pd.DataFrame({
            "season": season,
            "player": [f"p{r}" for r in ranks],
            "score": [21 - r for r in ranks],  # rank 1 has the highest score
            "all_nba": [int(r in all_nba_ranks) for r in ranks],
        }))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def expected_hits():
    """The right answer for ranked_seasons: All-NBA players in each top 15."""
    return {2020: 10, 2021: 15}
