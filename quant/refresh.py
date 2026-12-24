"""Daily refresh for the GM service: download finished games, rerun the models, write the projections file.

  python -m quant.refresh [path/to/proj.json]      (default: model/proj.json in this checkout)
The file keeps the format the service already reads and adds two tables, both keyed by NHL date:
  proj, by_pos   rest-of-season points a game for skaters, by normalized name
  sd             typical talent uncertainty of one projection
  mult           {"F"|"D": {team: {date: x}}}: one game's points as a multiple of his average (opponent, home, back-to-back)
  goalies        {name: {"mu": points a start, "games": {date: [P(start), points given a start]}}}
  avail          {"F"|"D": {name: {date: P(plays)}}}, three weeks ahead, only with a league snapshot
  through        date of the last game used. Exits nonzero, leaving the old file alone, if that is out of date."""
import datetime as dt
import json
import os
import sys

import numpy as np

from quant import fetch_games, panel
from quant.goalies import GoalieModel
from quant.run import END, MODELS, _b2b, build
from quant.skaters import SkaterModel

OUT = os.path.join(os.path.dirname(panel.HERE), "model", "proj.json")
ESPN = {"LAK": "LA", "NJD": "NJ", "SJS": "SJ", "TBL": "TB"}  # the service uses ESPN's team abbreviations


def tables(asof, season=panel.CURRENT):
    S, G = SkaterModel.load(f"{MODELS}/skaters.json"), GoalieModel.load(f"{MODELS}/goalies.json")
    p = S.predict(season, asof)
    p = p[p.gp > 0].sort_values("gp")  # nobody without a game this season; among namesakes the one who plays more wins
    proj, by_pos = {}, {"F": {}, "D": {}}
    for n, d, mu in zip(p.n, p.isD, p.mu_ros):
        proj[panel.norm(n)] = by_pos["D" if d else "F"][panel.norm(n)] = round(float(mu), 3)
    sched = panel.schedule(season)
    b2b = _b2b(sched)
    mult = {"F": {}, "D": {}}
    for d, h, a in zip(sched.date, sched.home, sched.away):
        if not asof <= d <= END:
            continue
        for t, o, home in ((h, a, 1), (a, h, 0)):
            for q in mult:
                x = float(S.game_multiplier(o, home, int(q == "D"), b2b[t, d], b2b[o, d]))
                mult[q].setdefault(ESPN.get(t, t), {})[d] = round(x, 3)
    goalies = {}
    g = G.predict(season, asof)
    for n, x in g[g.date <= END].groupby("n"):
        w = x.p_start.values + 1e-9
        goalies[panel.norm(n)] = {"mu": round(float(np.average(x.mu_start, weights=w)), 3),
                                  "games": {d: [round(float(s), 3), round(float(m), 2)]
                                            for d, s, m in zip(x.date, x.p_start, x.mu_start)}}
    return {"proj": proj, "by_pos": by_pos, "sd": round(float(p.tau.median()), 3), "mult": mult, "goalies": goalies}


def league_forecast(out, asof):
    """With a snapshot of the league (fhockey/quant_link.py): the full forecast, goalies who know who is hurt, skaters' chances to
    play over the next three weeks, and values under ESPN's spelling of a name."""
    f = f"{panel.DATA}/league_live.json"
    if not os.path.exists(f):
        return "no league snapshot"
    fc = build(json.load(open(f)), asof)
    soon = (dt.date.fromisoformat(asof) + dt.timedelta(days=21)).isoformat()
    out["avail"] = {"F": {}, "D": {}}
    for p in fc["players"].values():
        n, q = panel.norm(p["n"]), p["pos"]
        if q != "G":
            out["avail"][q][n] = {g[0]: round(a, 3) for g, a in zip(p["games"], p["avail"]) if g[0] <= soon}
            if n not in out["by_pos"][q] and p.get("gp"):
                out["by_pos"][q][n] = round(p["mu"], 3)
                out["proj"].setdefault(n, round(p["mu"], 3))
        else:
            out["goalies"][panel.norm(p["n"])] = {"mu": round(p["mu"], 3), "games": {g[0]: [round(g[4], 3), round(g[3], 2)]
                                                                                     for g in p["games"]}}
    os.makedirs(f"{panel.DATA}/out", exist_ok=True)
    with open(f"{panel.DATA}/out/forecast.json.tmp", "w") as h:
        json.dump(fc, h)
    os.replace(f"{panel.DATA}/out/forecast.json.tmp", f"{panel.DATA}/out/forecast.json")
    return f"{len(fc['players'])} in the league forecast"


def main(path=OUT):
    fetch_games.main()
    today = dt.date.today().isoformat()
    f = panel.freshness(today)
    through, due, lost = f["through"], f["due"], f["games_missing"]
    if through < due or lost > 3:
        sys.exit(f"data out of date: last game {through}, expected {due}, {lost} finished games missing")
    out = dict(tables(today), date=today, through=through)
    if len(out["proj"]) < 300 or len(out["goalies"]) < 32:
        sys.exit(f"only {len(out['proj'])} skaters and {len(out['goalies'])} goalies projected")
    try:
        note = league_forecast(out, today)
    except Exception as e:  # the projections don't need the league: a bad snapshot must not cost them
        note = f"no league forecast ({type(e).__name__}: {e})"
    with open(f"{path}.tmp", "w") as f:
        json.dump(out, f)
    os.replace(f"{path}.tmp", path)
    print(f"{len(out['proj'])} skaters, {len(out['goalies'])} goalies, games through {through}, {note}")


if __name__ == "__main__":
    sys.argv, args = sys.argv[:1], sys.argv[1:]  # fetch_games.main reads argv for season names
    main(*args)
