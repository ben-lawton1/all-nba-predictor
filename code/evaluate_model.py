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
from train_model import (DATA, FEATURES, FIRST_FOREST, LABEL, SPLITS, TOP_N,
                         replace_log_section, split_seasons, top_n_hits)

# Where the markdown summary goes, and the heading for the log section.
SUMMARY_MD = Path(__file__).parent.parent / "report" / "model-test.md"
RESULTS_CSV = Path(__file__).parent.parent / "docs" / "tables" / "final_results.csv"
LOG_HEADING = "=== Final test (2019-2025) ==="


def model_config():
    """The settings of the final forest, as (name, value, meaning) rows."""
    # Read the real values from the model, so the report cannot drift from the code.
    params = RandomForestClassifier(**FIRST_FOREST).get_params()
    return [
        ("Algorithm", "Random Forest classifier (scikit-learn)", ""),
        ("Number of trees", params["n_estimators"], "chosen in tuning (tied for best)"),
        ("Max depth", params["max_depth"], "None = no limit"),
        ("Min samples per leaf", params["min_samples_leaf"], ""),
        ("Features per split", params["max_features"], "sqrt of 18 features, about 4"),
        ("Class weight", params["class_weight"], "only about 4% of rows are All-NBA"),
        ("Random seed", params["random_state"], "fixed so results reproduce"),
        ("Features", f"{len(FEATURES)}", "z-scored stats plus win %, PER, WS, BPM, VORP, usage %, games"),
    ]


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
             "Forest settings: " + ", ".join(f"{name}={value}" for name, value, _ in model_config()[1:7]), "",
             text_table.to_string(), "",
             f"Baseline (top 15 by points per game): {int(totals.iloc[0])} of {possible} = {rates.iloc[0]}",
             f"Random Forest: {int(totals.iloc[1])} of {possible} = {rates.iloc[1]}"]
    replace_log_section(LOG_HEADING, lines)

    # Markdown summary: the model's settings first, then year-by-year results.
    first_train, last_train = SPLITS["train"]
    md = ["# Final Test Results", "",
          "## Model configuration", "",
          "| Setting | Value | Note |", "|---|---|---|"]
    md += [f"| {name} | {value} | {note} |" for name, value, note in model_config()]
    md += [f"| Trained on | seasons {first_train}-{last_train} | settings tuned on 2011-2018 |",
           f"| Scored on | seasons {first}-{last} | not used for training or tuning |", "",
           "## Year-by-year results", "",
           f"Each season the model picks its {TOP_N} most likely All-NBA players. The table "
           f"shows how many of those {TOP_N} really made All-NBA, next to a baseline that "
           f"picks the {TOP_N} highest scorers (points per game).", "",
           "| Season | Baseline (top 15 by points) | Random Forest | Forest minus baseline |",
           "|---|---|---|---|"]
    for season, row in table.iterrows():
        md.append(f"| {season} | {int(row.iloc[0])}/{TOP_N} | {int(row.iloc[1])}/{TOP_N} | "
                  f"{int(row.iloc[1] - row.iloc[0]):+d} |".replace("+0 |", "0 |"))
    md += [f"| **Total** | **{int(totals.iloc[0])}/{possible} ({rates.iloc[0]})** | "
           f"**{int(totals.iloc[1])}/{possible} ({rates.iloc[1]})** | "
           f"**{int(totals.iloc[1] - totals.iloc[0]):+d}** |", ""]

    # Also save the year-by-year table as a CSV.
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.assign(Possible=TOP_N).to_csv(RESULTS_CSV)
    SUMMARY_MD.write_text("\n".join(md))
    print("\n".join(lines))


if __name__ == "__main__":
    # Load the data, split by season, and score both methods on the test set.
    sets = split_seasons(pd.read_csv(DATA))
    baseline, forest_hits = score_test_set(sets["train"], sets["test"])

    # Save the results.
    write_outputs(*build_results(baseline, forest_hits))
