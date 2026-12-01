# Project Purpose

## Can individual player stats predict the most likely 15 All-NBA players?

Each season the NBA names an All-NBA team of 15 players (three teams of five). This project asks whether a player's statistics alone are enough to predict who makes it. A Random Forest ranks every player each season, and its 15 highest-ranked players are the prediction.

**Result:** on seasons it never saw (2019-2025), the model's picks were 82.9% correct (87 of 105), against 64.8% by the baseline that only pickss the top 15 scorers.

### Questions

1. **(Main)** Can a Random Forest on player stats pick the 15 All-NBA players each season?
2. **(Supporting)** Which stats separate All-NBA players from everyone else?
3. Do All-NBA players come from winning teams?
4. How has league wide statistics like efficiency changed over time?

### The dataset

NBA season-by-season player and team stats going back to 1947. We use four of its tables, stored in `data/source/`:

| File | What we take from it |
|---|---|
| `Advanced.csv` | games, usage %, PER, win shares, BPM, VORP, true shooting % |
| `Player Per Game.csv` | minutes, shooting, rebounds, assists, steals, blocks, turnovers, points |
| `Team Summaries.csv` | team wins and losses (for win %) |
| `End of Season Teams.csv` | which players made All-NBA (the label) |

**Scope:** seasons 1980-2025 only. 2026 has no All-NBA results yet, so it is left out. Cleaned players with under 40 games  and under 20 minutes per game.

The model data has 14,916 player-seasons, 645 of them All-NBA

### Approach

1. **Build** one row per player-season, and label it All-NBA or not.
2. **Normalize** each stat as a z-score within its season, so players from different eras can be compared.
3. **Split by season:** train 1980-2010, tune 2011-2018, test 2019-2025.
4. **Model:** a Random Forest on 18 stats; the 15 players with the highest probability are the picks.
5. **Score:** how many of the 15 picks really made All-NBA.

# How to Run

Everything runs in Docker, so nothing needs installing on your machine. From the repo root:

**1. View the results page.** The `Dockerfile` builds a small web server that shows the page in `code/web/` with the graphs from `docs/figures/` (the analysis scripts do not run in this container). Then open http://localhost:8123.

```bash
docker build -t allnba .
docker run --rm -d -p 127.0.0.1:8123:80 --name allnba-web allnba
```

Stop it with `docker rm -f allnba-web`. The container listens on port 80, so a hosting service can map it to its own port.

**2. Re-run the analysis.** This rebuilds the data, tables, graphs and model results from `data/source/`, using the pinned libraries in `requirements.txt`. The tuning step trains 81 forests and takes a few minutes. The scripts must run in the order below, because `train_model.py` restarts the model log and the later scripts add their sections to it.

```bash
docker run --rm -v "$PWD":/w -w /w/code python:3.12-slim sh -c "
  pip install -q -r ../requirements.txt &&
  python build_dataset.py && python clean_data.py && python normalize_data.py &&
  python descriptive_stats.py &&
  python train_model.py && python tune_model.py &&
  python feature_importance.py && python evaluate_model.py &&
  chown -R $(id -u):$(id -g) /w"
```

**3. Run the tests.** The results are saved to `tests/test_results.txt`.

```bash
docker run --rm -v "$PWD":/w:ro -w /w -e PYTHONDONTWRITEBYTECODE=1 python:3.12-slim sh -c "pip install -q -r requirements.txt && python -m pytest tests -v -ra -p no:cacheprovider" 2>&1 | tee tests/test_results.txt
```

| Script | What it does | Output |
|---|---|---|
| `code/extract_data.py` | reads the needed columns from `data/source/` (used by the next script) | |
| `code/build_dataset.py` | merges the tables into one row per player-season | `data/player_seasons_raw.csv` |
| `code/clean_data.py` | keeps 1980-2025, drops low-minutes players | `data/player_seasons_clean.csv` |
| `code/normalize_data.py` | adds within-season z-scores | `data/player_seasons_normalized.csv` |
| `code/descriptive_stats.py` | summary tables and four graphs | `docs/tables/`, `docs/figures/` |
| `code/train_model.py` | feature list, season split, baseline and first forest | `report/model_log.txt` |
| `code/tune_model.py` | tries 81 forest settings on the tune seasons | `docs/tables/tuning_results.csv` |
| `code/feature_importance.py` | which stats the forest relies on | `docs/figures/feature_importance.png` |
| `code/evaluate_model.py` | scores the final forest once on the test seasons | `report/model-test.md` |

# Repo Layout

```
code/      the scripts above, and web/ (the results page)
data/      source/ (raw input CSVs) and the raw, clean and normalized datasets
docs/      figures/ (graphs) and tables/ (CSV tables) made by the scripts
report/    written results: graph descriptions, tuning, final test, feature importance, model log
tests/     pytest tests for the scripts, and their saved results
Dockerfile  builds the container that serves the results page (.dockerignore keeps the build small)
```

Start with `report/model-test.md` for the final results and `report/README.md` for the graphs.

# Technologies

Python 3.12, pandas (data tables), scikit-learn (Random Forest), matplotlib (graphs), Docker, with nginx serving the results page.
