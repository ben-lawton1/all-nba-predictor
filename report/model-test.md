# Final Test Results

The chosen Random Forest was trained on 1980-2010 and scored once on the 2019-2025 seasons, which were not used for training or tuning. Each season it picks its 15 most likely All-NBA players; the table shows how many of those 15 really made All-NBA, next to a baseline that picks the top 15 scorers.

| Season | Baseline (top 15 by points) | Random Forest |
|---|---|---|
| 2019 | 11/15 | 13/15 |
| 2020 | 8/15 | 12/15 |
| 2021 | 8/15 | 11/15 |
| 2022 | 13/15 | 13/15 |
| 2023 | 10/15 | 12/15 |
| 2024 | 11/15 | 14/15 |
| 2025 | 7/15 | 12/15 |
| **Total** | **68/105 (64.8%)** | **87/105 (82.9%)** |
