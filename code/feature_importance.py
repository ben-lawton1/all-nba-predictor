"""Find out which stats the Random Forest relies on most.

Two views of feature importance, both from a forest trained on the train seasons
(1980-2010) with the chosen settings:
  1. Built-in importance: how much each stat helps the trees make good splits.
  2. Permutation importance: how much the score drops on the tune seasons
     (2011-2018) when one stat's values are shuffled. A more direct check.
The test set is not used. Results go to docs/tables/feature_importance.csv,
docs/figures/feature_importance.png and report/model_log.txt.
"""

# Imports: file paths, tables, graphs, the model and permutation importance.
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to image files, no display needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# Reuse the data, features, split and chosen settings from the training script.
from train_model import (DATA, FEATURES, FIRST_FOREST, LABEL,
                         replace_log_section, split_seasons)

# Where the table and graph are saved, and the heading for the log section.
ROOT = Path(__file__).parent.parent
TABLE_CSV = ROOT / "docs" / "tables" / "feature_importance.csv"
FIGURE_PNG = ROOT / "docs" / "figures" / "feature_importance.png"
LOG_HEADING = "=== Feature importances ==="

# Readable names for the graph and table.
NAMES = {
    "pts_per_game_z": "Points per game (z)", "fga_per_game_z": "Shot attempts (z)",
    "mp_per_game_z": "Minutes per game (z)", "trb_per_game_z": "Rebounds (z)",
    "ast_per_game_z": "Assists (z)", "stl_per_game_z": "Steals (z)",
    "blk_per_game_z": "Blocks (z)", "tov_per_game_z": "Turnovers (z)",
    "fg_percent_z": "Field goal % (z)", "x3p_percent_z": "Three-point % (z)",
    "ts_percent_z": "True shooting % (z)", "win_pct": "Team win %",
    "per": "PER", "ws": "Win shares", "bpm": "Box plus/minus", "vorp": "VORP",
    "usg_percent": "Usage %", "g": "Games played",
}


def compute_importances(train, tune):
    """Train the forest, then measure each feature's importance two ways."""
    # Train on the train seasons with the chosen settings.
    forest = RandomForestClassifier(**FIRST_FOREST)
    forest.fit(train[FEATURES], train[LABEL])

    # Permutation importance on the tune seasons: shuffle one stat at a time
    # (10 times) and see how much the ranking quality (average precision) drops.
    permutation = permutation_importance(
        forest, tune[FEATURES], tune[LABEL], scoring="average_precision",
        n_repeats=10, random_state=42, n_jobs=-1)

    # Put both measures in one table, biggest built-in importance first.
    table = pd.DataFrame({
        "Feature": [NAMES[name] for name in FEATURES],
        "Built-in importance": forest.feature_importances_,
        "Permutation importance": permutation.importances_mean,
        "Permutation std": permutation.importances_std,
    })
    return table.sort_values("Built-in importance", ascending=False).reset_index(drop=True)


def plot_importances(table):
    """Draw both importance measures as side-by-side horizontal bars."""
    # Two panels in the same feature order, most important at the top.
    order = table.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    left.barh(order["Feature"], order["Built-in importance"], color="#c8102e")
    right.barh(order["Feature"], order["Permutation importance"],
               xerr=order["Permutation std"], color="#9aa5b1")

    # Titles and labels, then save the figure.
    left.set_title("Built-in importance\n(share of the forest's splits)")
    right.set_title("Permutation importance\n(score drop when the stat is shuffled)")
    left.set_xlabel("Importance")
    right.set_xlabel("Drop in average precision")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Which stats does the Random Forest rely on?", fontsize=13)
    FIGURE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_PNG, dpi=150)
    plt.close(fig)


def log_importances(table):
    """Save the table to CSV and add it to the model log."""
    TABLE_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLE_CSV, index=False)

    # Log section: the table, ranked by the built-in importance.
    lines = [LOG_HEADING,
             "Forest trained on 1980-2010; permutation importance scored on 2011-2018.",
             "", table.round(4).to_string(index=True, index_names=False)]
    replace_log_section(LOG_HEADING, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    # Load the data, split by season, and compute both importance measures.
    sets = split_seasons(pd.read_csv(DATA))
    table = compute_importances(sets["train"], sets["tune"])

    # Save the table, the graph and the log section.
    plot_importances(table)
    log_importances(table)
