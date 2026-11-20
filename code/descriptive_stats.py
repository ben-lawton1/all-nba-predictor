"""Descriptive statistics: tables and graphs that give an overview of the dataset."""

# Imports: file paths, tables (DataFrames) and graphs (matplotlib).
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to image files, no display needed
import matplotlib.pyplot as plt
import pandas as pd

# Where the normalized dataset is read from, and where tables and graphs go.
ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "player_seasons_normalized.csv"
TABLES = ROOT / "docs" / "tables"
FIGURES = ROOT / "docs" / "figures"


def load_data():
    """Read the normalized player-season dataset."""
    return pd.read_csv(DATA)


# The main stats we compare between All-NBA and non-All-NBA players.
MAIN_STATS = ["g", "mp_per_game", "pts_per_game", "trb_per_game",
              "ast_per_game", "stl_per_game", "blk_per_game", "tov_per_game",
              "fga_per_game", "fg_percent", "x3p_percent", "ts_percent",
              "usg_percent", "per", "ws", "bpm", "vorp", "win_pct"]

# The stats shown in graph 1: column -> (label, multiplier for display).
# True shooting % is stored as a fraction, so it is shown x100 as a percent.
GRAPH_STATS = {
    "pts_per_game": ("Points per game", 1),
    "trb_per_game": ("Rebounds per game", 1),
    "ast_per_game": ("Assists per game", 1),
    "ts_percent": ("True shooting %", 100),
    "tov_per_game": ("Turnovers per game", 1),
    "stl_per_game": ("Steals per game", 1),
    "blk_per_game": ("Blocks per game", 1),
    "fga_per_game": ("Shot attempts per game", 1),
}


def overview_table(df):
    """Count the rows, players, seasons and All-NBA selections in the dataset."""
    # Collect the headline counts into one small two-column table.
    all_nba = int(df["all_nba"].sum())
    rows = {
        "Player-season rows": len(df),
        "Unique players": df["player_id"].nunique(),
        "Seasons covered": df["season"].nunique(),
        "First season": df["season"].min(),
        "Last season": df["season"].max(),
        "All-NBA rows": all_nba,
        "Non-All-NBA rows": len(df) - all_nba,
        "All-NBA share of rows (%)": round(100 * all_nba / len(df), 1),
        "Average rows per season": round(len(df) / df["season"].nunique(), 1),
    }
    # Keep values as plain text so whole numbers do not print as 14916.0.
    return pd.DataFrame({"Metric": list(rows.keys()),
                         "Value": [str(v) for v in rows.values()]})


def group_means_table(df):
    """Average each main stat for non-All-NBA players and for All-NBA players."""
    # Average every main stat within each group (blanks are skipped).
    means = df.groupby("all_nba")[MAIN_STATS].mean().T
    means.columns = ["Non-All-NBA mean", "All-NBA mean"]

    # Add the gap between the two groups, then round for readability.
    means["Difference"] = means["All-NBA mean"] - means["Non-All-NBA mean"]
    means = means.round(2)
    means.index.name = "Stat"
    return means.reset_index()


def summary_stats_table(df):
    """Mean, median, mode, range and spread of each main stat across all rows."""
    # Build one row of summary numbers per stat.
    rows = []
    for stat in MAIN_STATS:
        values = df[stat].dropna()
        rows.append({
            "Stat": stat,
            "Count": len(values),
            "Mean": values.mean(),
            "Median": values.median(),
            # Mode is the most common value; if tied we keep the smallest.
            "Mode": values.round(2).mode().iloc[0],
            "Min": values.min(),
            "Max": values.max(),
            "Range": values.max() - values.min(),
            "Std dev": values.std(),
        })

    # Round for readability.
    return pd.DataFrame(rows).round(2)


def save_table(table, name):
    """Save a table as a CSV in docs/tables/ and print it."""
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"{name}.csv", index=False)
    print(f"\n{name}\n{table.to_string(index=False)}")


def plot_per_game_comparison(df):
    """Graph 1: side-by-side bars of average stats, All-NBA vs everyone else."""
    # Average each stat within each group (0 = everyone else, 1 = All-NBA).
    means = df.groupby("all_nba")[list(GRAPH_STATS)].mean()

    # One small panel per stat, since the stats are on very different scales.
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    for ax, (col, (label, scale)) in zip(axes.flat, GRAPH_STATS.items()):
        # Two bars per panel: everyone else (gray) and All-NBA (red).
        values = [means.loc[0, col] * scale, means.loc[1, col] * scale]
        bars = ax.bar(["Everyone\nelse", "All-NBA"], values,
                      color=["#9aa5b1", "#c8102e"], width=0.6)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)

        # Title each panel and leave headroom for the value labels.
        ax.set_title(label, fontsize=11)
        ax.set_ylim(0, max(values) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)

    # Overall title, then save the figure.
    fig.suptitle("Average per-game stats: All-NBA players vs everyone else (1980-2025)",
                 fontsize=13)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "per_game_all_nba_vs_rest.png", dpi=150)
    plt.close(fig)


def plot_all_nba_rate_by_win_pct(df):
    """Graph 2: share of players who made All-NBA, grouped by their team's win %."""
    # Group every player-season into a bucket by the team's win percentage.
    edges = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]
    labels = ["Under .300", ".300-.399", ".400-.499", ".500-.599",
              ".600-.699", ".700+"]
    buckets = pd.cut(df["win_pct"], bins=edges, labels=labels, right=False)

    # For each bucket: how many players, how many made All-NBA, and the rate.
    grouped = df.groupby(buckets, observed=True)["all_nba"].agg(["sum", "size"])
    rate = 100 * grouped["sum"] / grouped["size"]

    # Draw one bar per bucket, with the rate printed on top.
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(labels, rate, color="#c8102e", width=0.65)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10)

    # Under each bucket's name, show how many All-NBA players out of how many.
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{name}\n{int(n)} of {int(t):,}"
                        for name, n, t in zip(labels, grouped["sum"], grouped["size"])])

    # Labels and title, then save the figure.
    ax.set_xlabel("Team win % (All-NBA players / all players in that bucket)")
    ax.set_ylabel("Players who made All-NBA (%)")
    ax.set_title("Players on winning teams are far more likely to make All-NBA (1980-2025)")
    ax.set_ylim(0, rate.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "all_nba_rate_by_win_pct.png", dpi=150)
    plt.close(fig)


def plot_win_shares_vs_points(df):
    """Graph 3: scatter of win shares vs points per game, colored by All-NBA."""
    # Split the players into the two groups so we can color them separately.
    rest = df[df["all_nba"] == 0]
    all_nba = df[df["all_nba"] == 1]

    # Draw everyone else first (faint, so overlap shows), then All-NBA on top.
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.scatter(rest["pts_per_game"], rest["ws"], s=10, alpha=0.25,
               color="#9aa5b1", label="Everyone else", linewidths=0)
    ax.scatter(all_nba["pts_per_game"], all_nba["ws"], s=22, alpha=0.8,
               color="#c8102e", label="All-NBA", linewidths=0)

    # Labels and title, then save the figure.
    ax.set_xlabel("Points per game")
    ax.set_ylabel("Win shares (season total)")
    ax.set_title("Win shares vs points per game: where All-NBA players sit (1980-2025)")
    ax.legend(markerscale=2)
    ax.spines[["top", "right"]].set_visible(False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "win_shares_vs_points.png", dpi=150)
    plt.close(fig)


def plot_ts_percent_by_season(df):
    """Graph 4: average true shooting % of players in each season."""
    # Average true shooting % per season, shown as a percent.
    by_season = 100 * df.groupby("season")["ts_percent"].mean()

    # Draw the trend as a line.
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(by_season.index, by_season.values, color="#c8102e",
            linewidth=2, marker="o", markersize=4)

    # Label the lowest season and the latest one so the swing is easy to read.
    low_year = by_season.idxmin()
    last_year = by_season.index.max()
    ax.set_ylim(bottom=by_season.min() - 1)  # room under the lowest label
    ax.set_xlim(right=last_year + 6)  # room to the right of the latest label
    ax.set_xticks(range(1980, last_year, 10))  # no tick in the empty space
    ax.annotate(f"{by_season[low_year]:.1f}% ({low_year})",
                (low_year, by_season[low_year]), textcoords="offset points",
                xytext=(0, -18), ha="center", fontsize=10)
    ax.annotate(f"{by_season[last_year]:.1f}% ({last_year})",
                (last_year, by_season[last_year]), textcoords="offset points",
                xytext=(8, -3), ha="left", fontsize=10)

    # Labels and title, then save the figure.
    ax.set_xlabel("Season")
    ax.set_ylabel("Average true shooting % (%)")
    ax.set_title("League-average true shooting % by season (1980-2025)")
    ax.spines[["top", "right"]].set_visible(False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "ts_percent_by_season.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # Load the dataset, then build and save each table.
    df = load_data()
    save_table(overview_table(df), "dataset_overview")
    save_table(group_means_table(df), "all_nba_vs_rest_means")
    save_table(summary_stats_table(df), "summary_statistics")
    plot_per_game_comparison(df)
    plot_all_nba_rate_by_win_pct(df)
    plot_win_shares_vs_points(df)
    plot_ts_percent_by_season(df)
