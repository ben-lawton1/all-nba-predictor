"""Tune the Random Forest: try every combination of a few settings.

Each combination is trained on the train seasons (1980-2010) and scored on the
tune seasons (2011-2018) by top-15 hit rate. The test set is not used here.
Results for all combinations go to docs/tables/tuning_results.csv and are
added to the end of report/model_log.txt.
"""

# Imports: tools for trying every combination, file paths, tables, the model.
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Reuse the data, feature list, split and scoring from the training script.
from train_model import (DATA, FEATURES, LABEL, LOG_FILE, TOP_N,
                         split_seasons, top_n_hits)

# Where the full results table is saved, and the heading for the log section.
RESULTS_CSV = Path(__file__).parent.parent / "docs" / "tables" / "tuning_results.csv"
LOG_HEADING = "=== Tuning on the tune set (2011-2018) ==="

# The 4 settings to tune, with 3 values each (3 x 3 x 3 x 3 = 81 combinations).
GRID = {
    "n_estimators": [100, 300, 500],      # number of trees
    "max_depth": [5, 10, None],           # how deep each tree can grow (None = no limit)
    "min_samples_leaf": [1, 5, 20],       # fewest players allowed in a final branch
    "max_features": ["sqrt", 0.5, 1.0],   # stats each split looks at (sqrt = 4 of 18)
}

# Settings that stay the same for every forest.
FIXED = {"class_weight": "balanced", "random_state": 42, "n_jobs": -1}


def run_grid(train, tune):
    """Train and score one forest per combination; return a results table."""
    rows = []
    # Go through every combination of the four settings.
    for values in product(*GRID.values()):
        settings = dict(zip(GRID, values))

        # Train on the train seasons, then rank the tune players by probability.
        forest = RandomForestClassifier(**settings, **FIXED)
        forest.fit(train[FEATURES], train[LABEL])
        probabilities = forest.predict_proba(tune[FEATURES])[:, 1]

        # Score: how many of each season's top 15 really made All-NBA.
        hits = top_n_hits(tune, pd.Series(probabilities, index=tune.index))
        # Show "no depth limit" as the word None (a blank would read as NaN).
        shown = {**settings, "max_depth": str(settings["max_depth"])}
        rows.append({**shown, "hits": int(hits.sum()),
                     "possible": TOP_N * len(hits),
                     "hit_rate": hits.sum() / (TOP_N * len(hits))})

    # Best score first (ties keep the order they were tried in).
    return pd.DataFrame(rows).sort_values("hits", ascending=False, kind="stable").reset_index(drop=True)


def format_results(results):
    """Turn the results table into the lines saved in the log."""
    # Header, then one line per combination, best first.
    lines = [LOG_HEADING,
             f"{len(results)} combinations, trained on 1980-2010, scored on 2011-2018 "
             f"(top-{TOP_N} hit rate, {results['possible'].iloc[0]} possible hits).", ""]
    table = results.assign(hit_rate=(100 * results["hit_rate"]).round(1).astype(str) + "%")
    lines.append(table.to_string(index=True, index_names=False))

    # Summarize the best score and how many combinations came close to it.
    best = results["hits"].max()
    lines += ["", f"Best: {best} of {results['possible'].iloc[0]} hits.",
              f"Combinations within 2 hits of the best: {int((results['hits'] >= best - 2).sum())} of {len(results)}",
              f"Worst: {results['hits'].min()} hits."]
    return lines


def save_log_section(lines):
    """Add (or replace) the tuning section at the end of the model log."""
    # Keep whatever the training script wrote, minus any older tuning section.
    existing = LOG_FILE.read_text() if LOG_FILE.exists() else ""
    kept = existing.split(LOG_HEADING)[0].rstrip("\n")
    LOG_FILE.write_text(kept + "\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    # Load the data and split it by season (same split as train_model.py).
    sets = split_seasons(pd.read_csv(DATA))

    # Try every combination, then save the table and the log section.
    results = run_grid(sets["train"], sets["tune"])
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)
    log_lines = format_results(results)
    save_log_section(log_lines)
    print("\n".join(log_lines))
