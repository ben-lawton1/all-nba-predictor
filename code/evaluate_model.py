"""Score the chosen Random Forest once on the test seasons (2019-2025).

The forest uses the settings picked in tuning, is trained on the train seasons
only (1980-2010), and is compared with the points-per-game baseline. This is the
final number, so run it only when the settings are settled. Results go to the end
of report/model_log.txt and to report/model-test.md.
"""

# Imports: file paths, tables, the model.
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Reuse the data, features, split, scoring and chosen settings from training.
from train_model import (DATA, FEATURES, FIRST_FOREST, LABEL, LOG_FILE, SPLITS,
                         TOP_N, split_seasons, top_n_hits)

# Where the markdown summary goes, and the heading for the log section.
SUMMARY_MD = Path(__file__).parent.parent / "report" / "model-test.md"
LOG_HEADING = "=== Final test (2019-2025) ==="


def score_test_set(train, test):
    """Return each method's hits per season on the test set."""
    # Baseline: pick the 15 highest scorers each season.
    baseline = top_n_hits(test, test["pts_per_game"])

    # Random Forest: train on the train seasons, then pick each test season's
    # 15 players with the highest probability of making All-NBA.
    forest = RandomForestClassifier(**FIRST_FOREST)
    forest.fit(train[FEATURES], train[LABEL])
    probabilities = forest.predict_proba(test[FEATURES])[:, 1]
    forest_hits = top_n_hits(test, pd.Series(probabilities, index=test.index))
    return baseline, forest_hits


def build_results(baseline, forest_hits):
    """Make a per-season table of hits for both methods, with a totals row."""
    # One row per season, then a total row at the bottom.
    table = pd.DataFrame({"Baseline (top 15 by points)": baseline,
                          "Random Forest": forest_hits})
    table.index.name = "Season"
    possible = TOP_N * len(table)
    totals = table.sum().rename("Total")
    rates = (100 * totals / possible).round(1).astype(str) + "%"
    return table, totals, rates, possible


def write_outputs(table, totals, rates, possible):
    """Save the results to the model log and to the markdown summary."""
    first, last = SPLITS["test"]
    text_table = table.astype(int).astype(str) + f"/{TOP_N}"

    # Log section: the settings, the per-season table, and the overall rates.
    lines = [LOG_HEADING,
             f"Trained on 1980-2010, scored once on {first}-{last} "
             f"(top-{TOP_N} hit rate, {possible} possible hits).",
             f"Forest settings: {FIRST_FOREST}", "",
             text_table.to_string(), "",
             f"Baseline (top 15 by points per game): {int(totals.iloc[0])} of {possible} = {rates.iloc[0]}",
             f"Random Forest: {int(totals.iloc[1])} of {possible} = {rates.iloc[1]}"]
    existing = LOG_FILE.read_text() if LOG_FILE.exists() else ""
    kept = existing.split(LOG_HEADING)[0].rstrip("\n")
    LOG_FILE.write_text(kept + "\n\n" + "\n".join(lines) + "\n")

    # Markdown summary with the same results as a table.
    md = ["# Final Test Results", "",
          f"The chosen Random Forest was trained on 1980-2010 and scored once on the "
          f"{first}-{last} seasons, which were not used for training or tuning. Each "
          f"season it picks its 15 most likely All-NBA players; the table shows how many "
          f"of those 15 really made All-NBA, next to a baseline that picks the top 15 scorers.", "",
          "| Season | Baseline (top 15 by points) | Random Forest |", "|---|---|---|"]
    md += [f"| {season} | {row.iloc[0]} | {row.iloc[1]} |" for season, row in text_table.iterrows()]
    md += [f"| **Total** | **{int(totals.iloc[0])}/{possible} ({rates.iloc[0]})** | "
           f"**{int(totals.iloc[1])}/{possible} ({rates.iloc[1]})** |", ""]
    SUMMARY_MD.write_text("\n".join(md))
    print("\n".join(lines))


if __name__ == "__main__":
    # Load the data, split by season, and score both methods on the test set.
    sets = split_seasons(pd.read_csv(DATA))
    baseline, forest_hits = score_test_set(sets["train"], sets["test"])

    # Save the results.
    write_outputs(*build_results(baseline, forest_hits))
