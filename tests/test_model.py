"""Tests for the model setup and scoring (train_model.py) and the final results table (evaluate_model.py)."""

# Imports: tools for tables and numbers, plus the scripts being tested.
import numpy as np
import pandas as pd
import pytest

import evaluate_model
import train_model


# ---------- Features: what the model is allowed to see ----------

def test_there_are_18_distinct_features():
    assert len(train_model.FEATURES) == 18
    assert len(set(train_model.FEATURES)) == 18


def test_features_never_include_the_answer():
    # The label, and the All-NBA team (only filled in for All-NBA players), would leak the answer.
    assert train_model.LABEL not in train_model.FEATURES
    assert "all_nba_team" not in train_model.FEATURES


def test_features_never_include_identifiers():
    for name in ("player", "player_id", "team", "season"):
        assert name not in train_model.FEATURES


def test_every_feature_exists_in_the_normalized_data():
    # Read just the header of the real data file.
    columns = pd.read_csv(train_model.DATA, nrows=0).columns
    assert set(train_model.FEATURES) <= set(columns)


# ---------- Season split: train / tune / test ----------

@pytest.fixture
def one_row_per_season():
    """One row for every season from 1980 to 2025."""
    return pd.DataFrame({"season": range(1980, 2026), "all_nba": 0})


def test_split_sizes_match_the_plan(one_row_per_season):
    sets = train_model.split_seasons(one_row_per_season)
    assert (len(sets["train"]), len(sets["tune"]), len(sets["test"])) == (31, 8, 7)


def test_split_boundaries_land_in_the_right_set(one_row_per_season):
    sets = train_model.split_seasons(one_row_per_season)
    assert sets["train"]["season"].max() == 2010 and sets["tune"]["season"].min() == 2011
    assert sets["tune"]["season"].max() == 2018 and sets["test"]["season"].min() == 2019


def test_split_shares_no_season_and_uses_every_row(one_row_per_season):
    sets = train_model.split_seasons(one_row_per_season)
    seasons = [set(part["season"]) for part in sets.values()]

    # No season appears in two sets, and nothing is left out.
    assert not (seasons[0] & seasons[1] or seasons[0] & seasons[2] or seasons[1] & seasons[2])
    assert sum(len(part) for part in sets.values()) == len(one_row_per_season)


# ---------- Picking the top 15 and counting hits ----------

def test_top_n_hits_counts_the_right_players(ranked_seasons, expected_hits):
    hits = train_model.top_n_hits(ranked_seasons, ranked_seasons["score"])
    assert hits.to_dict() == expected_hits


def test_top_n_hits_picks_the_highest_scores_not_the_lowest(ranked_seasons):
    # Flip the scores, so the 15 picks are the worst-ranked players.
    # In 2021 only ranks 1-15 are All-NBA, so the picks (ranks 6-20) hold just 10.
    hits = train_model.top_n_hits(ranked_seasons, -ranked_seasons["score"])
    assert hits[2021] == 10


def test_top_n_hits_never_picks_more_than_15_per_season(ranked_seasons):
    # If every player were All-NBA, hits would equal the number of picks.
    everyone = ranked_seasons.assign(all_nba=1)
    hits = train_model.top_n_hits(everyone, everyone["score"])
    assert (hits == train_model.TOP_N).all()


# ---------- The model log keeps other sections when one is replaced ----------

@pytest.fixture
def log_file(tmp_path, monkeypatch):
    """A temporary log file, so the real report/model_log.txt is never touched."""
    path = tmp_path / "model_log.txt"
    path.write_text("Intro line\n\n=== First ===\nold first\n\n=== Second ===\nsecond body\n")
    monkeypatch.setattr(train_model, "LOG_FILE", path)
    return path


def test_replacing_a_log_section_swaps_only_that_section(log_file):
    train_model.replace_log_section("=== First ===", ["=== First ===", "new first"])
    text = log_file.read_text()

    assert "new first" in text and "old first" not in text   # replaced
    assert "Intro line" in text and "second body" in text    # others kept
    assert text.count("=== First ===") == 1                  # not duplicated


def test_adding_a_new_log_section_puts_it_at_the_end(log_file):
    train_model.replace_log_section("=== Third ===", ["=== Third ===", "third body"])
    text = log_file.read_text()
    assert text.index("second body") < text.index("third body")


# ---------- Final results table ----------

def test_results_table_totals_and_rates():
    baseline = pd.Series({2019: 11, 2020: 8})
    forest = pd.Series({2019: 13, 2020: 12})
    table, totals, rates, possible = evaluate_model.build_results(baseline, forest)

    assert possible == 30                                    # 2 seasons x 15 picks
    assert totals.tolist() == [19, 25]                       # baseline, forest
    assert rates.tolist() == ["63.3%", "83.3%"]
    assert table.index.name == "Season"
    assert list(table.columns) == ["Baseline (top 15 by points)", "Random Forest"]


def test_model_config_reports_the_settings_actually_used():
    config = {name: value for name, value, _ in evaluate_model.model_config()}
    assert config["Number of trees"] == train_model.FIRST_FOREST["n_estimators"]
    assert config["Class weight"] == "balanced"
    assert config["Features"] == "18"

