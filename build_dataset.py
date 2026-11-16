"""Build our own clean dataset (CSV) from the raw files in archive/.

DECISION NOTES: what we extract from each raw file
(Nothing is pulled yet; this is the plan. Column names are the raw CSV headers.)

Advanced.csv
    - g            (games)
    - usg_percent  (usage percentage)
    - vorp         (value over replacement player)
    - per          (player efficiency rating)
    - ws           (win shares)
    - bpm          (box plus/minus)
    - ts_percent   (true shooting %, our overall shooting-efficiency measure)

End of Season Teams.csv  (this is where our target label comes from)
    - number_tm    (1st / 2nd / 3rd team)
    - player
    - type         (keep only "All-NBA"; this is what we are trying to predict)
    (also needs season / player_id to line up with the stat files)

Player Per Game.csv
    - team
    - pos          (position)
    - g            (games)
    - mp_per_game  (minutes per game)
    - fga_per_game (field goal attempts per game, i.e. shot volume)
    - fg_percent   (field goal %)
    - x3p_percent  (three-point %)
    - trb_per_game (total rebounds per game)
    - ast_per_game (assists per game)
    - stl_per_game (steals per game)
    - blk_per_game (blocks per game)
    - tov_per_game (turnovers per game)
    - pts_per_game (points per game)

Team Summaries.csv
    - win percentage only, added onto each player's row by team and season.
      There is no win % column, so it is computed as w / (w + l).

Scope: seasons after 1987 only.
"""
