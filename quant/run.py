"""Assemble one day's forecast from the fitted models -> the forecast.json contract in DESIGN.md.

  build(league, asof=None, return_dates=None) -> dict       (league: the snapshot described in `league.py`)
  python -m quant.run fit                     refit all three models on every finished season -> <data>/models/
Skater mean: SkaterModel rest-of-season mean; games in the next 7 days are scaled by its 7-day mean, and every game by
opponent, home ice and back-to-backs. Goalies: P(start) and mean points given a start, per game. ESPN's injury label
feeds the availability curve. ESPN's projections are not used."""
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

from quant import panel
from quant.avail import RETURN_GAMES, RETURN_MIN_MISSED, RETURN_MULT, Avail, ages, states
from quant.goalies import GoalieModel
from quant.market import match_ids
from quant.sim import ESPN2NHL, pos_of
from quant.skaters import SkaterModel

MODELS = f"{panel.DATA}/models"
END = "2027-04-04"  # last day of the fantasy playoffs
GONE = ("OUT", "INJURY_RESERVE", "SUSPENSION")
DTD_SITS = (.5, .25)  # ASSUMED: a DAY_TO_DAY goalie misses his team's next game, and the one after, this often


def goalie_table(G, season, asof, out, dtd, teams):
    """G.predict with injured goalies out and day-to-day ones out part of the time; their partners get those starts."""
    x = G.predict(season, asof, out=out, teams=teams)
    if dtd:
        y = G.predict(season, asof, out={**out, **{p: None for p in dtd}}, teams=teams)
        x = x.merge(y[["p", "gid", "p_start"]].rename(columns={"p_start": "without"}), on=["p", "gid"], how="left")
        x["without"] = x.without.fillna(x.p_start)
        hit = x.t.isin(set(x.t[x.p.isin(dtd)]))
        w = hit * x.k.map(dict(enumerate(DTD_SITS, 1))).fillna(0)
        x["p_start"] = (1 - w) * x.p_start + w * x.without
    return x


def _b2b(sched):
    """{(team, date): 1} when the team also played the day before."""
    days = {}
    for d, h, a in zip(sched.date, sched.home, sched.away):
        days.setdefault(h, set()).add(d); days.setdefault(a, set()).add(d)
    prev = lambda d: (dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat()
    return {(t, d): int(prev(d) in ds) for t, ds in days.items() for d in ds}


def build(league, asof=None, return_dates=None, season=panel.CURRENT, models=None):
    asof = asof or dt.date.today().isoformat()
    return_dates = return_dates or league.get("return_dates")
    sk, gk, gm, _ = panel.load()
    S, G, A = models or (SkaterModel.load(f"{MODELS}/skaters.json"), GoalieModel.load(f"{MODELS}/goalies.json"),
                         Avail.load(f"{MODELS}/avail.json"))
    ids = match_ids(league, sk, gk)
    info = [p for r in league["rosters"].values() for p in r] + league["available"]
    abb = {int(k): ESPN2NHL.get(v, v) for k, v in league["sched_sp"]["abbrev"].items()}
    sched = panel.schedule(season)
    b2b = _b2b(sched)
    fut = sched[(sched.date >= asof) & (sched.date <= END)]
    coming = {}
    for d, h, a in zip(fut.date, fut.home, fut.away):
        coming.setdefault(h, []).append((d, a, 1)); coming.setdefault(a, []).append((d, h, 0))
    week = (dt.date.fromisoformat(asof) + dt.timedelta(days=7)).isoformat()
    backs = {ids[p["id"]]: d for p in info if p["id"] in ids for d in [(return_dates or {}).get(p["name"])] if d}

    pred = S.predict(season, asof)
    cur = sk[(sk.season == season) & (sk.date < asof)]
    team_days = {}
    past = gm[(gm.season == season) & (gm.date < asof)]
    for d, h, a in zip(past.date, past.home, past.away):
        team_days.setdefault(h, []).append(d); team_days.setdefault(a, []).append(d)
    mine = {p: x for p, x in cur.groupby("p").date}
    gteam = gk[(gk.season == season) & (gk.date < asof)].groupby("p").t.last()
    X = states(sk[sk.date < asof], gm, season, origin=asof)[0].set_index("p")
    age = ages(pred.index, season)
    age = age if isinstance(age, (dict, pd.Series)) else pd.Series(age, index=pred.index)

    out_g = {ids[p["id"]]: backs.get(ids[p["id"]]) for p in info
             if p["id"] in ids and pos_of(p) == "G" and p["inj"] in GONE}
    glast = gk[gk.date < asof].groupby("p").t.last()
    espn_t = {ids[p["id"]]: abb.get(p["proTeam"]) for p in info if p["id"] in ids and pos_of(p) == "G"}
    moved = {n: t for n, t in espn_t.items() if t in coming and n in glast.index and glast[n] != t}
    dtd = {ids[p["id"]] for p in info if p["id"] in ids and pos_of(p) == "G" and p["inj"] == "DAY_TO_DAY"}
    gp = {p: x for p, x in goalie_table(G, season, asof, out_g, dtd, moved).groupby("p")}
    out, missing = {}, []
    for p in info:
        n, q = ids.get(p["id"]), pos_of(p)
        t = abb.get(p["proTeam"])
        if n is None or t not in coming:
            missing.append(p["name"]); continue
        rec = {"nhl": int(n), "n": p["name"], "pos": q, "team": t, "inj": p["inj"]}
        if q == "G":
            x = gp.get(n)
            if x is None:
                missing.append(p["name"]); continue
            x = x[x.date <= END].sort_values("date")
            games = [[d, o, int(h), round(float(m), 3), round(float(s), 4)]
                     for d, o, h, m, s in zip(x.date, x.o, x.h, x.mu_start, x.p_start)]
            if not games:
                missing.append(p["name"]); continue
            w = x.p_start.values + 1e-9
            rec.update(mu=float(np.average(x.mu_start, weights=w)), sigma=float(np.average(x.sd_start, weights=w)), tau=.5,
                       avail=[1.0]*len(games), games=games)
        else:
            if n not in pred.index:
                missing.append(p["name"]); continue
            r = pred.loc[n]
            days = mine.get(n)
            last = days.iloc[-1] if days is not None else None
            td = team_days.get(t, [])
            run = sum(d > last for d in td) if last else len(td)
            coming_t = coming[t]
            dates = [g[0] for g in coming_t]
            s = X.loc[n] if n in X.index else {}  # nothing yet this season: the model's medians and a part-timer's minutes
            av = A.p_play(p["inj"] or "ACTIVE", run, backs.get(n), float(age.get(n, 27.)), int(q == "D"),
                          float(s.get("toi_m", 13.)), dates, last_played=last, miss_now=s.get("miss_now"),
                          miss_last=s.get("miss_last"), run=s.get("run_n"), lgp=s.get("lgp"),
                          rest=(dt.date.fromisoformat(dates[0]) - dt.date.fromisoformat(max(td))).days if td else 0)
            # his first games back from a long absence run low: weight that by the chance each game is one of them
            soft = np.ones(len(dates))
            if run >= RETURN_MIN_MISSED and len(av):
                before = np.r_[np.zeros(RETURN_GAMES), av][:len(av)]
                soft -= (1 - RETURN_MULT)*np.clip((av - before)/np.maximum(av, 1e-6), 0, 1)
            hot = float(np.clip(r.mu_week/max(r.mu_ros, .1), .8, 1.25))
            games = [[d, o, h, round((hot if d < week else 1.0) * f * float(S.game_multiplier(
                        o, h, int(q == "D"), b2b.get((t, d), 0), b2b.get((o, d), 0))), 4)]
                     for (d, o, h), f in zip(coming_t, soft)]
            rec.update(mu=float(r.mu_ros), tau=float(r.tau), sigma=float(r.sigma), gp=int(r.gp),
                       avail=[round(float(a), 4) for a in av], games=games)
        out[str(p["id"])] = rec
    return {"date": asof, "season": season, "players": out, "missing": missing}


def fit():
    os.makedirs(MODELS, exist_ok=True)
    done = panel.SEASONS[:-1]
    sk, gk, gm, _ = panel.load()
    for cls, name in ((SkaterModel, "skaters"), (GoalieModel, "goalies")):
        m = cls(); m.fit(done); m.save(f"{MODELS}/{name}.json"); print("fitted", name, flush=True)
    a = Avail(); a.fit(done, sk, gm); a.save(f"{MODELS}/avail.json"); print("fitted avail")


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        fit()
    else:
        f = build(json.load(open(f"{panel.DATA}/league.json")))
        os.makedirs(f"{panel.DATA}/out", exist_ok=True)
        json.dump(f, open(f"{panel.DATA}/out/forecast.json", "w"))
        print(f["date"], len(f["players"]), "players; not forecast:", len(f["missing"]))
