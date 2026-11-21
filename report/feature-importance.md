# Feature Importance

![Which stats does the Random Forest rely on?](../docs/figures/feature_importance.png)

We measured which stats the Random Forest relies on in two ways: the forest's built-in importance and permutation importance (how much the score drops when one stat is shuffled). The all-in-one stats dominate: PER, VORP, win shares and box plus/minus together hold most of the value, with PER the largest. Permutation importance agrees with this, it ranks team win % secondand win shares third. Team win % is only 10th on the built-in measure, probably because it is the one team-level feature and no other stat can stand in for it. Shooting percentages (true shooting %, field goal %, three-point %) and games played contribute almost nothing, which fits graph 1, where true shooting % showed the smallest gap between All-NBA players and everyone else.

The graph on the right shows how much the accuracy of the model **decreases** when a given stastic is dropped (in reality randomized across candidates). A bigger bar, more impact after its drop relative to the other stats

Full table: `docs/tables/feature_importance.csv` (also in `report/model_log.txt`).
