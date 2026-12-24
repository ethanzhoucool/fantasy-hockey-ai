# Quant engine: design

Goal: maximise P(winning the league championship), then regular-season wins, for one H2H-points ESPN hockey team.
Everything is a forecast distribution -> a simulation -> a decision, and every piece must beat the simple blend it
replaces on seasons it never saw.

## Facts
- Points. Skater: G 2, A 1, PPP .5, SHP .5, SOG .1, HIT .1, BLK .5. Goalie: W 4, GA -2, SV .2, SO 3, OTL 1.
- Daily lineup: 9 F, 5 D, 1 UTIL (any skater), 2 G. 22 active spots + 1 IR. 7 teams, one has a bye each week.
- Week = Monday-Sunday. 7 adds per matchup, unused adds expire. Dropped players sit on waivers >= 24 h.
- Regular season: matchups 1-23, ends 2027-03-07. Playoffs: top 4 by H2H record; two rounds of 2 weeks each,
  2027-03-08 to 03-21 and 03-22 to 04-04. A tie counts as half a win. Teams = quant/data/league.json.

## Layers (one owner each; touch only your own files)
| file | output |
|---|---|
| `panel.py`, `evaluate.py` | games, targets, metrics (shared, read-only for owners) |
| `skaters.py` | per skater: mean fp per game (rest of season and next 7 days), per-component rates, per-game variance |
| `goalies.py` | team strength, P(win), P(start), goalie fp per start by opponent |
| `avail.py` | P(plays a given future team game) for healthy, day-to-day and out players; lineup status |
| `sim.py`, `lineup.py` | matchup and season simulation, daily lineup rule, P(win week), P(title) |
| `decide.py` | value of adds, drops, streams and trades in P(win week) / P(title) |

Standard interface: a class with `fit(train_seasons)` and `predict(season, origin) -> DataFrame` indexed by NHL player id,
using only games with date < origin. `save(path)` / `load(path)` as JSON (no pickles).

## Rules
1. No leakage. Fit on earlier seasons only (walk-forward). Tune on DEV (2022-23 to 2024-25). Never look at TEST (2025-26)
   or LIVE (2026-27) results until the design is final, then report them once whatever they say.
2. Always report the baseline on the same rows, with `paired_gain`'s interval. If it doesn't clearly beat the baseline,
   say so and keep the simpler thing. Negative results are results.
3. Prefer simple, explainable structure (shrinkage, state space, ridge) and let a complex model earn its place.
4. No network calls. No ESPN access. Python: `.venv/bin/python`, at most 2 threads. Run from the repo root.
5. This repo is public: no manager names, league ids or league-specific strategy in committed files. `quant/data/` is ignored.

## Contract between forecasts and simulation (`quant/data/out/forecast.json`, assembled by `run.py`)
{"date": "...", "players": {"<espn id>": {"nhl": id, "n": name, "pos": "F|D|G", "team": NHL abbrev, "inj": ESPN status,
  "mu": mean fp per game played (skater, average opponent), "tau": sd of our uncertainty about mu,
  "sigma": game-to-game sd of fp, "avail": [per game of his team from today: P(plays)],
  "games": [[date, opponent, home 0|1, multiplier on mu (skater) or fp mean GIVEN a start (goalie), P(start) (goalie)], ...]}}}
Game-level fp is skewed (blowouts, shutouts, zeros), so the simulator draws standardised residuals from an empirical
library by position and mean level, not a normal. NHL abbreviations are the NHL's (LAK, NJD, SJS, TBL); ESPN's differ.

## Results (seasons the final model wasn't fitted on; an independent rerun reproduced them)
| Piece | Measure | Before | Now |
|---|---|---|---|
| Skaters, rest of 2025-26 | mean absolute error, points a game | .235 (season/last-season blend) | .217 |
| Skaters, next 7 days | same | .569 | .556 |
| Goalie starts, next game | log loss | .554 (season share) | .450 |
| Goalies, rest of season | mean absolute error, total points | 25.3 (shrunk average; gain not significant) | 24.6 |
| Injured regulars | Brier score | .250 (always 50%) | .213 |
| Weekly add/drop planner, 2024-25 and 2025-26 drafted leagues | points a week over a strong simple streamer | 0 | +4.2 [2.3, 6.2] |

- The strong simple streamer values players on this and last season's averages and makes the swap that most helps this week's
  lineup, goalies included, with the same adds and drop rules. A naive one-day streamer is a much weaker opponent (+11 to +13).
  Fed season averages, the planner is no better than the simple streamer: the forecasts are the edge. 2024-25 had been used
  while tuning; 2025-26 had not. It loses about a third of single weeks.
- Against the moves really made, the gain is mostly more games played. A corrected replay of this season put it at roughly +10 to +14 points a week
  over the moves really made; intervals are wide.
- Didn't help, so left out: boosted trees, hot streaks, ESPN's projections, a limit on rented spots, waiting for tiny gains.
- Playoff weeks count at most 4 normal weeks. The simulator's own 10-13 lost 2.5 points a week in the regular season (+-2.0)
  and won nothing back in the playoff weeks; at 4 no cost could be measured (-.4 +- 1.5), nor a sure gain (+2.4 +- 4.7).
- Unproven: individual goalie skill, any gain in title odds (only points could be backtested), and the season odds, which
  rest on 36 matchups and may still be too confident.
