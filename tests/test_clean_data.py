"""Tests for the cleaning step (clean_data.py) and the normalizing step (normalize_data.py)."""

# Imports: the scripts being tested, plus tools for checking numbers.
import numpy as np
import pytest

import clean_data
import normalize_data


# ---------- Cleaning: which rows are kept and which are removed ----------

def test_clean_keeps_only_the_right_players(raw_players):
    # Only the noise player and the two out-of-range seasons should go.
    cleaned = clean_data.clean(raw_players)
    assert set(cleaned["player"]) == {"star", "few_games", "low_minutes", "first_year"}


def test_clean_removes_players_low_in_both_games_and_minutes(raw_players):
    # Under 40 games AND under 20 minutes per game is treated as noise.
    cleaned = clean_data.clean(raw_players)
    assert "noise" not in set(cleaned["player"])


def test_clean_keeps_players_low_in_only_one_of_games_or_minutes(raw_players):
    # The rule needs both to be low, so one low value alone is not enough.
    cleaned = clean_data.clean(raw_players)
    assert {"few_games", "low_minutes"} <= set(cleaned["player"])


def test_clean_keeps_only_seasons_1980_to_2025(raw_players):
    cleaned = clean_data.clean(raw_players)
    assert cleaned["season"].min() == 1980   # first season is included
    assert cleaned["season"].max() <= 2025   # 2026 is dropped
    assert 1979 not in set(cleaned["season"])


def test_clean_keeps_every_all_nba_player(raw_players):
    # Cleaning must never throw away someone who made All-NBA.
    cleaned = clean_data.clean(raw_players)
    assert cleaned["all_nba"].sum() == raw_players["all_nba"].sum()


def test_clean_resets_the_row_numbers(raw_players):
    cleaned = clean_data.clean(raw_players)
    assert list(cleaned.index) == list(range(len(cleaned)))


def test_clean_does_not_change_the_input_table(raw_players):
    before = len(raw_players)
    clean_data.clean(raw_players)
    assert len(raw_players) == before


# ---------- Normalizing: z-scores within each season ----------

def test_z_scores_add_new_columns_and_keep_the_originals(stats_two_seasons):
    original = stats_two_seasons.copy()
    result = normalize_data.add_z_scores(stats_two_seasons, ["pts_per_game"])

    # A new "_z" column appears, and the original stat is untouched.
    assert "pts_per_game_z" in result.columns
    assert result["pts_per_game"].equals(original["pts_per_game"])


def test_z_scores_average_zero_with_spread_one_in_each_season(stats_two_seasons):
    result = normalize_data.add_z_scores(stats_two_seasons, ["pts_per_game"])
    by_season = result.groupby("season")["pts_per_game_z"]

    # Within every season the z-scores center on 0 with a standard deviation of 1.
    assert by_season.mean().to_numpy() == pytest.approx(0, abs=1e-9)
    assert by_season.std().to_numpy() == pytest.approx(1, abs=1e-9)


def test_z_score_matches_a_hand_calculation(stats_two_seasons):
    result = normalize_data.add_z_scores(stats_two_seasons, ["pts_per_game"])

    # Season 2002 values are 10, 20, 30, 40: mean 25, standard deviation 12.9099.
    first = result[(result["season"] == 2002) & (result["player"] == "a")]
    assert first["pts_per_game_z"].iloc[0] == pytest.approx((10 - 25) / 12.9099, abs=1e-4)


def test_same_rank_gets_same_z_score_in_different_seasons(stats_two_seasons):
    # Season 2002 is just season 2001 times 10, so each player's z-score matches.
    result = normalize_data.add_z_scores(stats_two_seasons, ["ast_per_game"])
    season_one = result[result["season"] == 2001]["ast_per_game_z"].to_numpy()
    season_two = result[result["season"] == 2002]["ast_per_game_z"].to_numpy()
    assert season_one == pytest.approx(season_two)


def test_normalize_adds_a_z_column_for_every_stat(stats_two_seasons):
    result = normalize_data.normalize(stats_two_seasons)
    expected = [stat + "_z" for stat in normalize_data.PER_GAME_STATS + normalize_data.ADVANCED_STATS]
    assert all(column in result.columns for column in expected)
    assert len(expected) == 11


def test_normalize_fills_missing_three_point_z_score_with_zero(stats_two_seasons):
    # Player "a" in 2001 had no 3P% (blank); their z-score should be exactly 0.
    result = normalize_data.normalize(stats_two_seasons)
    blank_player = result[(result["season"] == 2001) & (result["player"] == "a")]
    assert blank_player["x3p_percent_z"].iloc[0] == 0


def test_normalize_leaves_no_blank_z_scores(stats_two_seasons):
    result = normalize_data.normalize(stats_two_seasons)
    z_columns = [column for column in result.columns if column.endswith("_z")]
    assert not result[z_columns].isna().any().any()
