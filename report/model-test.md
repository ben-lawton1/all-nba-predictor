# Final Test Results

## Model configuration

| Setting | Value | Note |
|---|---|---|
| Algorithm | Random Forest classifier (scikit-learn) |  |
| Number of trees | 300 | chosen in tuning (tied for best) |
| Max depth | None | None = no limit |
| Min samples per leaf | 1 |  |
| Features per split | sqrt | sqrt of 18 features, about 4 |
| Class weight | balanced | only about 4% of rows are All-NBA |
| Random seed | 42 | fixed so results reproduce |
| Features | 18 | z-scored stats plus win %, PER, WS, BPM, VORP, usage %, games |
| Trained on | seasons 1980-2010 | settings tuned on 2011-2018 |
| Scored on | seasons 2019-2025 | not used for training or tuning |

## Year-by-year results

Each season the model picks its 15 most likely All-NBA players. The table shows how many of those 15 really made All-NBA, next to a baseline that picks the 15 highest scorers (points per game).

| Season | Baseline (top 15 by points) | Random Forest | Forest minus baseline |
|---|---|---|---|
| 2019 | 11/15 | 13/15 | +2 |
| 2020 | 8/15 | 12/15 | +4 |
| 2021 | 8/15 | 11/15 | +3 |
| 2022 | 13/15 | 13/15 | 0 |
| 2023 | 10/15 | 12/15 | +2 |
| 2024 | 11/15 | 14/15 | +3 |
| 2025 | 7/15 | 12/15 | +5 |
| **Total** | **68/105 (64.8%)** | **87/105 (82.9%)** | **+19** |
