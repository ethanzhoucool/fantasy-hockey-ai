"""ESPN's information: who is who (ESPN id -> NHL id) and whether ESPN's projections or ownership beat our own numbers."""
import difflib
import re

import numpy as np
import pandas as pd

from quant import panel

ESPN_TEAM = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL", "UTAH": "UTA", "WAS": "WSH", "MON": "MTL", "VGS": "VGK"}
NICK = [{"matt", "matthew", "matty"}, {"mike", "michael"}, {"mitch", "mitchell"}, {"alex", "alexander", "alexandre", "aleksander", "aleksandr", "alexei", "alexey"},
        {"nick", "nicholas", "nicolas", "nic", "nicklas"}, {"josh", "joshua"}, {"zach", "zachary", "zack", "zac"}, {"chris", "christopher"}, {"jake", "jacob", "jakob"},
        {"tony", "anthony"}, {"cam", "cameron"}, {"will", "william", "bill", "billy"}, {"tim", "timothy"}, {"tom", "thomas", "tommy"}, {"dan", "daniel", "danny"},
        {"sam", "samuel", "sammy"}, {"joe", "joseph", "joey"}, {"pat", "patrick"}, {"rob", "robert", "bobby", "robby"}, {"max", "maxwell", "maxime", "maxim", "maksim"},
        {"gabe", "gabriel"}, {"vince", "vincent", "vinnie"}, {"jon", "jonathan", "john", "johnny", "jonny"}, {"ben", "benjamin"}, {"andy", "andrew", "drew"},
        {"freddy", "frederick", "frederik", "fredrik"}, {"evgeny", "evgenii", "yevgeni", "evgeni"}, {"egor", "yegor"}, {"artyom", "artem"}, {"dmitri", "dmitry", "dmitriy"},
        {"nikolai", "nikolay"}, {"sergei", "sergey"}, {"calvin", "cal"}, {"louie", "louis"}, {"jj", "john jason"}, {"ej", "eric"}, {"emil", "emile"}, {"nate", "nathan"}, {"ty", "tyler"}]


def position(slots):
    return "G" if 5 in slots else "D" if 4 in slots else "F"


def clean(name):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", panel.norm(name))).strip()


def players(league):
    """Every player in the snapshot, one row each: roster entries first, then the available pool."""
    seen = {}
    for team, ps in list(league["rosters"].items()) + [(None, league["available"])]:
        for p in ps:
            seen.setdefault(p["id"], {**p, "owner": team})
    return list(seen.values())


def nhl_table(sk, gk):
    """One row per NHL id: latest name, team, position group and last game."""
    a = sk[["p", "n", "t", "date", "pos"]].assign(pos=np.where(sk.pos == "D", "D", "F"))
    b = gk[["p", "n", "t", "date"]].assign(pos="G")
    return pd.concat([a, b]).sort_values("date", kind="stable").groupby("p").tail(1).set_index("p")


def _first(a, b):
    """0 same first name, 1 nickname or prefix, 2 similar spelling, None different."""
    if a == b:
        return 0
    if any(a in s and b in s for s in NICK) or (min(len(a), len(b)) >= 2 and (a.startswith(b) or b.startswith(a))):
        return 1
    return 2 if difflib.SequenceMatcher(None, a, b).ratio() >= .75 else None


def match_ids(league, sk=None, gk=None, detail=False):
    """{espn_id: nhl_id}. Name + position group must agree; the team decides between namesakes. Two ESPN players never
    share an NHL id. detail=True also returns a DataFrame of unmatched players and of matches weaker than an exact name."""
    if sk is None:
        sk, gk = panel.load()[:2]
    T = nhl_table(sk, gk)
    T["c"] = T.n.map(clean)
    T["last"] = T.c.str.split().str[-1]
    by_last = {k: d for k, d in T.groupby("last")}
    ab = league["sched_sp"]["abbrev"]
    cand = []
    for p in players(league):
        c, pos = clean(p["name"]), position(p["slots"])
        team = ab.get(str(p["proTeam"]), ""); team = ESPN_TEAM.get(team, team)
        if " " not in c:
            continue
        pool = by_last.get(c.split()[-1])
        opts = [] if pool is None else [(i, r) for i, r in pool.iterrows()]
        close = difflib.get_close_matches(c, T.c[T.t == team], 3, .85)
        opts += [(i, r) for i, r in T[(T.t == team) & T.c.isin(close)].iterrows()]
        for i, r in opts:
            f = 0 if r.c == c else _first(c.split()[0], r.c.split()[0])
            if f is None or r.pos != pos:
                continue
            same = r.t == team
            if f and not same:      # a nickname on another team is too weak to trust
                f += 2
            cand.append((f * 2 + (not same), -pd.Timestamp(r.date).toordinal(), p["id"], i, p["name"], r.n, team, r.t))
    out, used, weak = {}, set(), []
    for c in sorted(cand):
        if c[2] in out or c[3] in used or c[0] >= 8:
            continue
        out[c[2]] = int(c[3]); used.add(c[3])
        if c[0]:
            weak.append(dict(espn=c[2], nhl=c[3], name=c[4], nhl_name=c[5], team=c[6], nhl_team=c[7], level=c[0]))
    if not detail:
        return out
    un = pd.DataFrame([dict(espn=p["id"], name=p["name"], pos=position(p["slots"]), owner=p["owner"], own=p["own"]) for p in players(league) if p["id"] not in out])
    return out, un, pd.DataFrame(weak)


# Weight on ESPN's preseason projection, fitted on 2025-26 and 2026-27 with cross-validation by player.
ESPN_W, ESPN_TAU = .38, 40.


def espn_offset(mu_model, espn_proj):
    """ESPN's average level minus ours over the players both rate. ESPN ran about .1 high, so compare after removing it."""
    d = np.asarray(espn_proj, float) - np.asarray(mu_model, float)
    return float(np.nanmean(d)) if np.isfinite(d).any() else 0.0


def espn_blend(mu_model, espn_proj, gp, offset=0.0, w=ESPN_W, tau=ESPN_TAU):
    """SKATERS ONLY. Pull our mean toward ESPN's projected points a game by w * exp(-gp / tau); no projection: no change.
    Pass offset=espn_offset(...) from the whole player pool. The gain is small and fades by midseason."""
    mu, e, gp = np.asarray(mu_model, float), np.asarray(espn_proj, float), np.asarray(gp, float)
    out = np.where(np.isfinite(e), mu + w * np.exp(-gp / tau) * (e - offset - mu), mu)
    return float(out) if out.ndim == 0 else out


def espn_projection(player, season_id):
    """ESPN's season projection per game from a snapshot record, or NaN."""
    for s in player["stats"]:
        if (s["seasonId"], s["statSourceId"], s["statSplitTypeId"]) == (season_id, 1, 0) and s["appliedAverage"]:
            return s["appliedAverage"]
    return float("nan")
