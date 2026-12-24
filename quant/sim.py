"""Monte Carlo of matchups and of the rest of the season.

  s = Sim(forecast, league, n=2000)          # forecast.json (DESIGN.md contract) and league.json, as dicts
  s.matchup(4, 5, days, banked=(63.8, 34.5)) # P(win), P(tie), distribution of the margin
  s.season()                                 # P(playoffs), P(each seed), P(title), expected wins, for every team
  s.compare(base, new)                       # paired change; base/new = {team id: [espn ids]} (teams left out keep theirs)

One simulated game of player i in draw s:
  fp = plays x ((mu_i + tau_i x talent[i,s]) x multiplier + sigma_i x residual)
* residual: standardised, from an empirical library by position and mean level (2021-22 to 2024-25), so skew, zeros and
  negative goalie nights are right. Same-game correlation enters through one normal factor per NHL team and game.
* plays: persistent for injuries (latent AR(1) across a player's games, marginals exactly `avail`); goalie starts are drawn
  per game from one shared number per NHL team, so two goalies of one team never both start.
* lineup: quant.lineup, by pregame expectation among those who dress (scratches and the starting goalie are known).
* manager: ideal points x efficiency[team], plus streamed starts that only fill empty skater slots.
* rosters: 22 active players plus at most one man in the IR slot. Extra men are dropped (the one whose absence costs the
  lineup least), empty spots get the best free skater, and when the IR man dresses the weakest man leaves for good.
* future moves: each team's weekly points drift by a random walk (`drift_var` per week ahead), zero in the current week.
Every random stream is keyed by (seed, player) or (seed, date, NHL team), never by roster, so two rosters see the same
nights and `compare` needs few draws.

Forecast semantics assumed: `avail` and `games` have the same length; a goalie starts with probability avail x P(start);
`mu` of a goalie is unused when his games carry their own mean; a manager ranks players by mu x multiplier.
Tie-breaks assumed: seeds by win% (tie = half), then win% among the tied teams, then points for. A drawn playoff round goes
to the better seed. No division rule. Bracket 1v4, 2v3, no reseeding."""
import datetime
import json
import os
import zlib

import numpy as np
from scipy.special import ndtr, ndtri

from quant import lineup, panel

OUT = f"{panel.DATA}/out"
ROSTER, PLAYOFF_TEAMS, NQ = 22, 4, 512
ESPN2NHL = {"LA": "LAK", "NJ": "NJD", "SJ": "SJS", "TB": "TBL"}
DEFAULT = {  # overwritten by fit(); used when no parameter file exists
    "b": .0, "c_own": .0, "c_opp": .0, "b_opp": .0, "rho_avail": .97,
    "rho_start": .147,   # persistence of who starts in goal: excess sd 2.63 starts per 20 team games, 2023-24 and 2024-25
    "drift_var": 0.,     # variance added to a team's weekly points per week ahead (fit_drift)
    "eff": .97, "eff_sd": .02, "stream_pts": 0., "stream_fp": 1.5, "teams": {}, "library": None}


def d2i(d):
    return datetime.date.fromisoformat(d).toordinal()


def i2d(i):
    return datetime.date.fromordinal(int(i)).isoformat()


def pos_of(p):
    return "G" if 5 in p["slots"] else "D" if 4 in p["slots"] else "F"


# ---------------------------------------------------------------- residual library and correlations (history)
HIST = tuple(panel.SEASONS[:4])
EDGES = {"F": [0, .8, 1.1, 1.4, 1.8, 2.3, 9], "D": [0, .8, 1.1, 1.4, 1.8, 9], "G": [-99, 2.5, 4, 99]}


def residuals(sk, gk, min_gp=25):
    """Per game: z = (fp - player-season mean) / player-season sd, for players with enough games."""
    import pandas as pd
    a = sk[["season", "gid", "date", "p", "t", "o", "fp"]].assign(pos=np.where(sk.pos == "D", "D", "F"))
    b = gk[gk.st == 1][["season", "gid", "date", "p", "t", "o", "fp"]].assign(pos="G")
    r = pd.concat([a, b], ignore_index=True)
    g = r.groupby(["season", "p", "pos"]).fp
    r["m"], r["s"], r["gp"] = g.transform("mean"), g.transform("std"), g.transform("size")
    r = r[(r.gp >= min_gp) & (r.s > 0)].copy()
    r["z"] = (r.fp - r.m) / r.s
    return r


def fit_library(r):
    lib = {}
    for q, e in EDGES.items():
        d = r[r.pos == q]; lib[q] = []
        for lo, hi in zip(e[:-1], e[1:]):
            z = d[(d.m >= lo) & (d.m < hi)]
            t = np.quantile(z.z, (np.arange(NQ) + .5) / NQ); t = (t - t.mean()) / t.std()
            lib[q].append({"lo": lo, "hi": hi, "n": int(len(z)), "mean": float(z.m.mean()), "sd": float(z.s.mean()),
                           "skew": float((z.z**3).mean()), "q": [round(float(x), 4) for x in t]})
    return lib


def fit_correlation(r):
    """Average correlation of standardised residuals for pairs in the same game, and the one-factor model that gives them.
    skater = b f_own + b_opp f_opp + e;  goalie = c_own f_own - c_opp f_opp + e."""
    sk = r[r.pos != "G"]; go = r[r.pos == "G"].drop_duplicates(["gid", "t"]).set_index(["gid", "t"]).z
    g = sk.groupby(["gid", "t"]).agg(S=("z", "sum"), Q=("z", lambda x: (x*x).sum()), n=("z", "size"), o=("o", "first")).reset_index()
    pair = lambda num, den: (float(num.sum() / den.sum()), num.values, den.values)
    same = pair(g.S**2 - g.Q, g.n * (g.n - 1))
    opp = g.merge(g[["gid", "t", "S", "n"]].rename(columns={"t": "o", "S": "S2", "n": "n2"}), on=["gid", "o"])
    cross = pair(opp.S * opp.S2, opp.n * opp.n2)
    k = go.reindex(list(zip(g.gid, g.t))).values; ok = np.isfinite(k); own = pair((g.S * k)[ok], g.n[ok])
    k = go.reindex(list(zip(g.gid, g.o))).values; ok = np.isfinite(k); vs = pair((g.S * k)[ok], g.n[ok])
    rng = np.random.default_rng(0); se = []
    for _, a, d in (same, cross, own, vs):
        i = rng.integers(0, len(a), (300, len(a))); se.append(float((a[i].sum(1) / d[i].sum(1)).std()))
    c = dict(zip(("same_team_skaters", "opposing_skaters", "goalie_own_skaters", "goalie_opposing_skaters"),
                 ({"corr": x[0], "se": s, "team_games": len(x[1])} for x, s in zip((same, cross, own, vs), se))))
    # solve b, b_opp from b^2 + b_opp^2 = same, 2 b b_opp = cross; then c_own, c_opp from the two goalie equations
    s, x = max(same[0], 1e-6), cross[0]
    b = np.sqrt((s + np.sqrt(max(s*s - x*x, 0))) / 2); bo = x / (2*b)
    M = np.array([[b, -bo], [bo, -b]]); co, cv = np.linalg.solve(M, [own[0], vs[0]])
    # A goalie's bad night IS the opponents' goals, so the fit wants him to be almost nothing but their factor. Keep 10% of
    # his variance his own; the simulated goalie correlations then come out a little weaker than measured.
    k = min(1., np.sqrt(.9/(co*co + cv*cv))); co, cv = co*k, cv*k
    f = {"b": float(b), "b_opp": float(bo), "c_own": float(co), "c_opp": float(cv)}
    return c, f


def fit_persistence(sk, gm, seasons, horizon=20):
    """rho of the latent AR(1) in 'plays': tetrachoric correlation of dressing in team games k apart, for regulars."""
    import pandas as pd
    lags = {1: [], 5: [], 10: [], 20: []}
    for s in seasons:
        a = sk[sk.season == s]; g = gm[gm.season == s]
        for t in sorted(a.t.unique()):
            gid = list(g[(g.home == t) | (g.away == t)].gid)
            m = a[a.t == t].assign(v=1).pivot_table(index="p", columns="gid", values="v", fill_value=0).reindex(columns=gid, fill_value=0).values
            m = m[m.mean(1) >= .6]                       # a regular on one team all year: absences are mostly injuries
            for k in lags:
                x, y = m[:, :-k], m[:, k:]
                lags[k].append([(x*y).sum(), x.sum(), y.sum(), x.size])
    out = {}
    from scipy.stats import multivariate_normal as mvn
    for k, v in lags.items():
        s11, s1, s2, n = np.sum(v, 0); p1, p2, p11 = s1/n, s2/n, s11/n
        lo, hi = 0., .9999
        for _ in range(30):
            r = (lo + hi)/2
            if mvn.cdf([ndtri(p1), ndtri(p2)], cov=[[1, r], [r, 1]]) < p11: lo = r
            else: hi = r
        out[k] = float(r)
    ks = np.array([1, 5, 10]); rho = float(np.exp((ks*np.log([out[k] for k in ks])).sum() / (ks**2).sum()))  # not quite geometric; fits a matchup best
    return out, rho


# ---------------------------------------------------------------- the simulator
class Sim:
    def __init__(self, forecast, league, n=2000, seed=0, params=None, blocks=20, corr=True, known_out=None):
        """blocks: draws are split into this many independent blocks; standard errors come from the spread between them."""
        if params is None:
            f = f"{OUT}/sim_params.json"
            params = json.load(open(f)) if os.path.exists(f) else {}
        self.p = {**DEFAULT, **params}
        if not self.p["library"]:
            raise ValueError("no residual library: run `python -m quant.sim fit`")
        if not corr:
            self.p.update(b=0., b_opp=0., c_own=0., c_opp=0.)
        self.fc, self.lg, self.seed, self.blocks = forecast, league, seed, blocks
        self.n = n - n % blocks
        self.today = d2i(forecast["date"])
        self.pl = {str(k): v for k, v in forecast["players"].items()}
        self.lib = {q: (np.array([b["hi"] for b in v[:-1]]), np.array([b["q"] for b in v], np.float32)) for q, v in self.p["library"].items()}
        self._factor, self._player, self._score, self._u, self._z, self._cost, self._walk = {}, {}, {}, {}, {}, {}, {}
        self.teams = sorted(int(t) for t in league["rosters"])
        self.sp1 = d2i(league.get("start") or panel.schedule().date.min())   # scoring period 1
        self._goalie_offsets()
        self.rosters = {int(t): [str(p["id"]) for p in r] for t, r in league["rosters"].items()}
        self.ir = {str(p["id"]) for r in league["rosters"].values() for p in r if p["slot"] == 8}
        self.home = {i: t for t, r in self.rosters.items() for i in r}

    # ---- random streams, keyed by name so they never depend on who is on a roster
    def _rng(self, *key):
        return np.random.Generator(np.random.SFC64([self.seed, zlib.crc32(repr(key).encode())]))

    def _f(self, day, team):
        k = (day, team)
        if k not in self._factor:
            self._factor[k] = self._rng("factor", day, team).standard_normal(self.n, np.float32)
        return self._factor[k]

    def _start_u(self, day, team):
        """The number that decides who starts for an NHL team that day: uniform, with a part that lasts all season (one shift
        per team and draw), so a goalie who starts more than expected keeps doing so and his partner loses those starts."""
        k = (day, team)
        if k not in self._u:
            e = self._rng("starter", day, team).standard_normal(self.n, np.float32); rho = self.p["rho_start"]
            if rho:
                if team not in self._z:
                    self._z[team] = self._rng("starter", team).standard_normal(self.n, np.float32)
                e = np.float32(np.sqrt(rho))*self._z[team] + np.float32(np.sqrt(1 - rho))*e
            self._u[k] = ndtr(e)
        return self._u[k]

    def _goalie_offsets(self):
        """Each goalie owns a slice of [0,1) per team game as wide as his P(start), so at most one of a team's goalies starts.
        The two busiest sit at opposite ends and the rest (and "somebody else") between them, so that a lasting shift of the
        shared number moves starts from one to the other while every P(start) stays exact."""
        self.off, teams = {}, {}
        for i, p in self.pl.items():
            if p["pos"] == "G":
                teams.setdefault(p["team"], []).append(i)
        w = lambda i: [a*(g[4] if len(g) > 4 else 1.) for g, a in zip(self.pl[i]["games"], self.pl[i]["avail"])]
        for t, ids in teams.items():
            W = {i: w(i) for i in ids}; ids.sort(key=lambda i: (-sum(W[i]), len(i), i)); tot, low = {}, {}
            for i in ids:
                for g, x in zip(self.pl[i]["games"], W[i]):
                    tot[g[0]] = tot.get(g[0], 0.) + x
            for k, i in enumerate(ids):
                for g, x in zip(self.pl[i]["games"], W[i]):
                    x /= max(tot[g[0]], 1.)
                    lo = 1. - x if k == 1 else low.get(g[0], 0.)
                    self.off[i, g[0]] = (lo, lo + x)
                    if k != 1:
                        low[g[0]] = lo + x

    def _draw(self, i):
        """All future games of player i: days, pregame value, plays (g, n), fp if he plays (g, n)."""
        if i in self._player:
            return self._player[i]
        p, n = self.pl[i], self.n
        g = p["games"]; G = len(g); q = p["pos"]
        day = np.array([d2i(x[0]) for x in g], int)
        mult = np.array([x[3] for x in g], float); avail = np.asarray(p["avail"][:G], float)
        rng = self._rng("player", i)
        theta = rng.standard_normal(n, np.float32) * np.float32(p["tau"])
        eps = rng.standard_normal((G, n), np.float32)
        if q == "G":
            mean = mult; m0 = float(np.mean(mult)) if G else 0.
            bo, bv = self.p["c_own"], -self.p["c_opp"]
            plays = np.empty((G, n), bool)
            for j, x in enumerate(g):
                lo, hi = self.off[i, x[0]]; u = self._start_u(x[0], p["team"]); plays[j] = (u >= lo) & (u < hi)
        else:
            mean = p["mu"] * mult; m0 = p["mu"]
            bo, bv = self.p["b"], self.p["b_opp"]
            rho = self.p["rho_avail"]; e = rng.standard_normal((G, n), np.float32)
            for j in range(1, G):
                e[j] = rho*e[j-1] + np.sqrt(1 - rho*rho)*e[j]
            with np.errstate(divide="ignore"):
                plays = e < ndtri(avail).astype(np.float32)[:, None]
        if bo or bv:
            r = np.float32(np.sqrt(max(1 - bo*bo - bv*bv, 0)))
            for j, x in enumerate(g):
                eps[j] = np.float32(bo)*self._f(x[0], p["team"]) + np.float32(bv)*self._f(x[0], x[1]) + r*eps[j]
        edges, tab = self.lib[q]
        z = tab[int(np.searchsorted(edges, m0, side="right"))][np.minimum((ndtr(eps)*NQ).astype(np.int32), NQ-1)]
        tm = theta if q == "G" else theta*mult[:, None].astype(np.float32)
        fp = mean[:, None].astype(np.float32) + tm + np.float32(p["sigma"])*z
        self._player[i] = (day, mean, plays, fp)
        return self._player[i]

    # ---- one fantasy team
    def manager(self, team):
        t = self.p["teams"].get(str(team), {})
        e = self._rng("manager", team).standard_normal(self.n)
        return (t.get("eff", self.p["eff"]) + t.get("eff_sd", self.p["eff_sd"])*e, t.get("stream_pts", self.p["stream_pts"]))

    def drift(self, team, days):
        """Points added to `team` over `days` by moves nobody can foresee: a random walk over calendar weeks from this one.
        Keyed by team, so every roster of a team sees the same path."""
        v = self.p["drift_var"]
        if not v or not len(days):
            return 0.
        if team not in self._walk:
            self._walk[team] = np.cumsum(self._rng("drift", team).standard_normal((30, self.n)), 0)*np.sqrt(v)
        monday = lambda x: (x - 1) // 7                  # ordinal 1 is a Monday
        k = np.array([monday(x) - monday(self.today) for x in days]); out = np.zeros(self.n)
        for j in np.unique(k[k > 0]):
            out += self._walk[team][min(j, 30) - 1]*((k == j).sum()/7)
        return out

    def ideal(self, ids, days, leaves=None):
        """Points of the best pregame lineup on each day, (days, n), and the empty skater slots.
        leaves: (player, day per draw) of a man who is off the roster from that day on."""
        ids = [i for i in map(str, ids) if i in self.pl]
        D = {i: self._draw(i) for i in ids}
        at = {}
        for i in ids:
            for j, x in enumerate(D[i][0]):
                at.setdefault(int(x), []).append((i, j))
        pts, free = np.zeros((len(days), self.n), np.float32), np.full((len(days), self.n), 15, np.int16)
        for k, x in enumerate(days):
            L = at.get(int(x))
            if not L:
                continue
            pos = [self.pl[i]["pos"] for i, _ in L]
            plays = np.stack([D[i][2][j] for i, j in L])
            for z, (i, _) in enumerate(L):
                if leaves and i == leaves[0]:
                    plays[z] &= x < leaves[1]
            s = lineup.starters(pos, [D[i][1][j] for i, j in L], plays)
            pts[k] = np.where(s, np.stack([D[i][3][j] for i, j in L]), 0).sum(0)
            free[k] -= s[np.array(pos) != "G"].sum(0)
        return pts, free

    def score(self, team, ids, days):
        """Simulated points of a fantasy team over `days` (ordinals), shape (n,), rounded to 0.1 like the real scores."""
        key = (team, tuple(sorted(map(str, ids))), tuple(days))
        if key not in self._score:
            pts, free = self.ideal(ids, days, self.ir_leaver(team, ids))
            eff, sp = self.manager(team)
            tot = pts.sum(0)*eff + self.drift(team, days)
            if sp > 0 and len(days):                                     # streamed starts, limited by empty slots
                want = sp/self.p["stream_fp"]*len(days)/7
                got = np.minimum(want, free.sum(0))
                noise = self._rng("stream", team, days[0]).standard_normal(self.n)
                tot = tot + got*self.p["stream_fp"] + noise*np.sqrt(got)*1.6
            if len(self._score) > 8000:                  # bounded memory when thousands of rosters are tried
                self._score.clear()
            self._score[key] = np.round(tot, 1)
        return self._score[key]

    # ---- rosters
    def value(self, i):
        """Expected points over the remaining games if he always starts."""
        p = self.pl[i]
        return sum(a*(g[3]*g[4] if p["pos"] == "G" else p["mu"]*g[3]) for g, a in zip(p["games"], p["avail"]))

    def on_ir(self, team, ids):
        """The one player of this roster who takes no active spot, or None: whoever is in the team's IR slot now, else an
        injured player who came from another team's IR slot. A second IR man counts as active."""
        c = [i for i in map(str, ids) if i in self.ir]
        return next((i for i in c if self.home[i] == team), None) or (max(c, key=lambda i: self.value(i) if i in self.pl else 0.) if c else None)

    def costs(self, ids, back=None, m=200):
        """Expected lineup points over all remaining games lost by removing each player (nobody replaces him), {id: points}.
        Unlike `value` this knows who is needed: a second goalie counts, a tenth forward hardly. back: only count from the day
        (per draw) this array gives. Uses the first m draws of who dresses, and pregame expectations for points."""
        ids = [str(i) for i in ids]; out = dict.fromkeys(ids, 0.); m = min(m, self.n); at = {}
        for i in ids:
            if i in self.pl:
                D = self._draw(i)
                for j, x in enumerate(D[0]):
                    at.setdefault(int(x), []).append((i, D[1][j], D[2][j, :m]))
        for x, L in at.items():
            k = len(L); v = np.array([y[1] for y in L]); pos = [self.pl[y[0]]["pos"] for y in L]
            P = np.repeat(np.stack([y[2] for y in L])[:, None], k + 1, 1)               # copy 0: everybody; copy i+1: without i
            P[np.arange(k), np.arange(k) + 1] = False
            e = np.where(lineup.starters(pos, v, P.reshape(k, -1)), v[:, None], 0).sum(0).reshape(k + 1, m)
            if back is not None:
                e = e*(x >= back[:m])
            loss = e[0].mean() - e[1:].mean(1)
            for y, z in zip(L, loss):
                out[y[0]] += float(z)
        return out

    def weakest(self, ids, back=None):
        c = self.costs(ids, back)
        return min(c, key=lambda i: (round(c[i], 6), self.value(i) if i in self.pl else -1.))

    def ir_leaver(self, team, ids):
        """When the IR man dresses again somebody has to go: (who, day per draw). It may be the IR man himself."""
        i = self.on_ir(team, ids)
        if i is None or i not in self.pl or sum(1 for _ in ids) <= ROSTER:
            return None
        key = ("ir", i, tuple(sorted(map(str, ids))))
        if key not in self._cost:
            day, _, plays, _ = self._draw(i)
            back = np.where(plays.any(0), day[plays.argmax(0)], 10**7) if len(day) else np.full(self.n, 10**7)
            self._cost[key] = (self.weakest(ids, back), back)
        return self._cost[key]

    def filled(self, rosters=None, base=None, given=None, log=None):
        """Legal rosters: 22 active players and at most one more on IR. Too many: the man whose removal costs least goes, again
        until it fits. Too few: the best free skaters come. A 2-for-1 trade thus costs one side a player and gives the other a
        pickup. base: the result of an earlier call with rosters=given; teams whose own list is unchanged since then keep that
        result, pickups included. log: a dict that receives {team: {"dropped", "added", "ir_leaver"}}."""
        full = lambda x: {**self.rosters, **{int(k): [str(i) for i in v] for k, v in (x or {}).items()}}
        r, r0 = full(rosters), full(given); seen = {}
        for t, ids in r.items():
            for i in ids:
                if i in seen:
                    raise ValueError(f"player {i} is on teams {seen[i]} and {t}")
                seen[i] = t
        if not hasattr(self, "_pool"):
            self._pool = sorted((i for i in self.pl if self.pl[i]["pos"] != "G"), key=lambda i: -self.value(i))
        same = {t for t in self.teams if base and set(r[t]) == set(r0[t])}
        start = {t: [i for i in base[t] if seen.get(i, t) == t] if t in same else list(r[t]) for t in self.teams}
        taken = set(seen) | {i for x in (self.rosters, r0) for v in x.values() for i in v} | {i for t in same for i in start[t]}
        out = {}
        for t in self.teams:
            ids, gone, new = start[t], [], []
            size = lambda: len(ids) - (self.on_ir(t, ids) is not None)
            if size() > ROSTER:
                key = ("trim", t, tuple(sorted(ids)))
                if key not in self._cost:
                    left = list(ids)
                    while len(left) - (self.on_ir(t, left) is not None) > ROSTER:
                        x = self.on_ir(t, left); left.remove(self.weakest([i for i in left if i != x]))
                    self._cost[key] = left
                gone = [i for i in ids if i not in self._cost[key]]; ids = list(self._cost[key])
            for i in self._pool:
                if size() >= ROSTER:
                    break
                if i not in taken:
                    ids.append(i); taken.add(i); new.append(i)
            out[t] = ids
            if log is not None:
                w = self.ir_leaver(t, ids); log[t] = {"dropped": gone, "added": [i for i in ids if i not in r[t]], "ir_leaver": w and w[0]}
        return out

    # ---- matchups
    def week(self, mp):
        """Ordinal dates of a matchup period (Monday-Sunday; the first one is Tuesday-Sunday)."""
        out = []
        for w in self.lg["matchupPeriods"][str(mp)]:
            out += range(self.sp1 + max(7*w - 7, 1) - 1, self.sp1 + 7*w - 1)
        return out

    def left(self, mp):
        return [x for x in self.week(mp) if x >= self.today]

    def banked(self, mp):
        """Points already scored in matchup period mp before the forecast date."""
        out = {}
        for m in self.lg["schedule"]:
            if m["mp"] == mp:
                for s in ("home", "away"):
                    if m.get(s):
                        out[m[s]["team"]] = round(sum(v for k, v in (m[s]["bySp"] or {}).items() if self.sp1 + int(k) - 1 < self.today), 1)
        return out

    def matchup(self, a, b, days, banked=(0., 0.), rosters=None):
        r = self.filled(rosters); days = [d2i(x) if isinstance(x, str) else int(x) for x in days]
        A, B = (np.round(self.score(t, r[t], days) + k, 1) for t, k in ((a, banked[0]), (b, banked[1])))
        m = np.round(A - B, 1); w = m > 0
        return {"p_win": float(w.mean()), "p_tie": float((m == 0).mean()), "se": self._se(w + .5*(m == 0)),
                "mean": (float(A.mean()), float(B.mean())), "sd": (float(A.std()), float(B.std())), "margin_sd": float(m.std()),
                "margin_q": {str(q): float(np.quantile(m, q)) for q in (.05, .1, .25, .5, .75, .9, .95)}, "a": A, "b": B}

    def _se(self, x):
        """Standard error from independent blocks of draws."""
        return float(np.asarray(x, float).reshape(self.blocks, -1).mean(1).std(ddof=1)/np.sqrt(self.blocks))

    # ---- season
    def _scores(self, filled):
        """{(mp, team): points (n,)} for every undecided matchup period, and all playoff rounds (finished ones as they ended)."""
        reg = self.lg["schedSettings"]["matchupPeriodCount"]
        mps = [int(m) for m in self.lg["matchupPeriods"] if int(m) > reg or self.week(int(m))[-1] >= self.today]
        out = {}
        for mp in sorted(mps):
            bank, days = self.banked(mp), self.left(mp)
            for t in self.teams:
                out[mp, t] = np.round(self.score(t, filled[t], days) + bank.get(t, 0.), 1)
        return out

    def _season(self, S, shuffles=8):
        """Win/playoff/title indicators (teams, n), averaged over re-pairings of the teams' draws.
        After the unshuffled pass each team's whole season is matched with other teams' seasons from the same block, which is
        nearly free and cuts Monte Carlo error; it drops only the correlation between fantasy teams within a night."""
        T = {t: k for k, t in enumerate(self.teams)}; K, n = len(T), self.n
        reg = self.lg["schedSettings"]["matchupPeriodCount"]
        mps = sorted({mp for mp, _ in S}); X = {mp: np.stack([S[mp, t] for t in self.teams]) for mp in mps}
        W0, G0, H0, HG, PF0 = np.zeros(K), np.zeros(K), np.zeros((K, K)), np.zeros((K, K)), np.zeros(K)
        todo = []
        for m in self.lg["schedule"]:
            h, a = m.get("home"), m.get("away")
            if m["mp"] > reg:
                continue
            if m["mp"] not in X:
                for s in (h, a):
                    if s:
                        PF0[T[s["team"]]] += s["pts"]
            if not (h and a):
                continue
            i, j = T[h["team"]], T[a["team"]]
            G0[[i, j]] += 1; HG[i, j] += 1; HG[j, i] += 1
            if m["mp"] in X:
                todo.append((m["mp"], i, j))
            else:
                r = .5 if h["pts"] == a["pts"] else float(h["pts"] > a["pts"])
                W0[i] += r; W0[j] += 1 - r; H0[i, j] += r; H0[j, i] += 1 - r
        rng = self._rng("shuffle"); B = n // self.blocks; base = np.arange(n).reshape(self.blocks, B)
        acc = {k: np.zeros((K, n)) for k in ("wins", "playoffs", "title", "final", "pf")}; seeds = np.zeros((K, K, n))
        for sh in range(shuffles + 1):
            if sh:
                perm = np.stack([np.stack([b[rng.permutation(B)] for b in base]).ravel() for _ in range(K)])
                Y = {mp: np.take_along_axis(x, perm, 1) for mp, x in X.items()}
            else:
                Y = X
            W = np.repeat(W0[:, None], n, 1); H = np.repeat(H0[:, :, None], n, 2); PF = np.repeat(PF0[:, None], n, 1)
            for mp in mps:
                if mp <= reg:
                    PF += Y[mp]
            for mp, i, j in todo:
                r = np.where(Y[mp][i] == Y[mp][j], .5, Y[mp][i] > Y[mp][j])
                W[i] += r; W[j] += 1 - r; H[i, j] += r; H[j, i] += 1 - r
            pct = np.round(W/G0[:, None], 6)
            tied = (pct[:, None] == pct[None]) & ~np.eye(K, dtype=bool)[:, :, None]
            hg = (tied*HG[:, :, None]).sum(1)
            h2h = np.divide((tied*H).sum(1), hg, out=np.full((K, n), .5), where=hg > 0)
            order = np.argsort(-(pct*1e8 + h2h*1e4 + PF*.01), 0, kind="stable")      # order[s] = team index of seed s+1
            col = np.arange(n)
            for s in range(K):
                seeds[order[s], s, col] += 1
            po = [mp for mp in mps if mp > reg]
            acc["wins"] += W; acc["pf"] += PF
            for s in range(PLAYOFF_TEAMS):
                acc["playoffs"][order[s], col] += 1
            if len(po) == 2:
                win = lambda hi, lo, mp: np.where(Y[mp][hi, col] >= Y[mp][lo, col], hi, lo)
                rank = np.empty((K, n), int); np.put_along_axis(rank, order, np.arange(K)[:, None], 0)
                f1, f2 = win(order[0], order[3], po[0]), win(order[1], order[2], po[0])
                swap = rank[f1, col] > rank[f2, col]
                ch = win(np.where(swap, f2, f1), np.where(swap, f1, f2), po[1])
                acc["final"][f1, col] += 1; acc["final"][f2, col] += 1; acc["title"][ch, col] += 1
        for d in acc.values():
            d /= shuffles + 1
        return acc, seeds/(shuffles + 1)

    def season(self, rosters=None):
        acc, seeds = self._season(self._scores(self.filled(rosters)))
        return {t: {"p_playoffs": float(acc["playoffs"][k].mean()), "p_final": float(acc["final"][k].mean()), "p_title": float(acc["title"][k].mean()),
                    "se_title": self._se(acc["title"][k]), "wins": float(acc["wins"][k].mean()), "pf": float(acc["pf"][k].mean()),
                    "p_seed": [round(float(x), 4) for x in seeds[k].mean(1)]} for k, t in enumerate(self.teams)}

    def compare(self, base=None, new=None, team=None):
        """What changing rosters does to `team` (default: ours). Rosters are {team id: ids}, or a plain list for `team`.
        Both sides are made legal the same way (see `filled`); "rosters" in the result says who was dropped or picked up."""
        team = int(team or self.lg["teamId"]); k = self.teams.index(team)
        base, new = ({team: x} if isinstance(x, (list, tuple, set)) else dict(x or {}) for x in (base, new))
        lb, ln = {}, {}; fb = self.filled(base, log=lb); fn = self.filled({**base, **new}, base=fb, given=base, log=ln)
        Sb, Sn = self._scores(fb), self._scores(fn)
        ab, an = self._season(Sb)[0], self._season(Sn)[0]
        mp = min([m for m, _ in Sb if self.left(m)] or [max(m for m, _ in Sb)]); opp = next((x[o]["team"] for x in self.lg["schedule"] if x["mp"] == mp and x.get("home") and x.get("away")
                                               for s, o in (("home", "away"), ("away", "home")) if x[s]["team"] == team), None)
        win = lambda S: (S[mp, team] > S[mp, opp]) + .5*(S[mp, team] == S[mp, opp]) if opp else np.zeros(self.n)
        rows = {"p_win_week": (win(Sb), win(Sn)), "p_title": (ab["title"][k], an["title"][k]), "p_playoffs": (ab["playoffs"][k], an["playoffs"][k]),
                "wins": (ab["wins"][k], an["wins"][k]), "points_week": (Sb[mp, team], Sn[mp, team]),
                "points_season": (sum(Sb[m, team] for m, t in Sb if t == team), sum(Sn[m, team] for m, t in Sn if t == team))}
        out = {q: {"base": float(x.mean()), "new": float(y.mean()), "change": float((y - x).mean()), "se": self._se(y - x)} for q, (x, y) in rows.items()}
        out["rosters"] = {t: {"base": lb[t], "new": ln[t]} for t in self.teams if set(fb[t]) != set(fn[t])}
        return out


# ---------------------------------------------------------------- league history: who was on which roster, how well managed
STREAKS = [(0, 0), (1, 1), (2, 4), (5, 14), (15, 999)]


def espn_to_nhl(league, sk, gk):
    """ESPN id -> NHL id by name and position type (enough for rostered players this season)."""
    ids = {}
    for df, g in ((sk, 0), (gk, 1)):
        for p, n, q in df[["p", "n"]].assign(q=df.pos if not g else "G").drop_duplicates("p").itertuples(index=False):
            ids.setdefault((panel.norm(n), g), []).append((int(p), "G" if g else "D" if q == "D" else "F"))
    out = {}
    for p in [x for r in league["rosters"].values() for x in r] + league["available"]:
        q = pos_of(p); c = ids.get((panel.norm(p["name"]), int(q == "G")), [])
        c = [i for i, k in c if k == q] or [i for i, _ in c]
        if len(c) == 1:
            out[p["id"]] = c[0]
    return out


class History:
    """This season so far: daily points of every fantasy team, and rosters rebuilt day by day.

    league.json lists adds, and drops that came with an add, but not drops made alone, and two trades came without players.
    Rolling back from today's rosters is therefore wrong in places. The daily team totals are exact to 0.1, so they are used
    to repair it: a missing (or surplus) player-stint is put in (taken out) when that makes clearly more daily totals match
    the best lineup of the rebuilt roster."""

    def __init__(self, league, sk, gk):
        self.lg = league; self.N = espn_to_nhl(league, sk, gk)
        self.d1 = d2i(panel.schedule().date.min()); self.last = league["sp"]
        self.P = {p["id"]: p for r in league["rosters"].values() for p in r} | {p["id"]: p for p in league["available"]}
        self.pos = {i: pos_of(p) for i, p in self.P.items()}
        self.fp = {}
        for df in (sk, gk[gk.toi > 0]):
            for p, dt, f in zip(df.p, df.date, df.fp):
                self.fp.setdefault(int(p), {})[d2i(dt) - self.d1 + 1] = round(float(f), 1)
        self.teams = sorted(int(t) for t in league["rosters"]); self.actual = {t: {} for t in self.teams}
        for m in league["schedule"]:
            for s in ("home", "away"):
                if m.get(s):
                    for k, v in (m[s]["bySp"] or {}).items():
                        self.actual[m[s]["team"]][int(k)] = round(v, 1)
        self.mean = {i: float(np.mean(list(self.fp[n].values()))) for i, n in self.N.items() if n in self.fp}
        self._rollback(); self.raw_exact = self.exact(); self._repair()

    def games(self, i):
        return self.fp.get(self.N.get(i), {})

    def best(self, ids, day, key=None):
        """(points of the lineup chosen by `key`, or with hindsight) among those who really played that day."""
        L = [(self.pos[i], (self.games(i)[day] if key is None else key.get(i, 0.)), self.games(i)[day]) for i in ids if day in self.games(i)]
        if not L:
            return 0.
        L.sort(key=lambda x: -x[1]); c = {"F": 9, "D": 5, "G": 2}; u, t = 1, 0.
        for q, v, f in L:
            if v < 0: break
            if c[q]: c[q] -= 1; t += f
            elif q != "G" and u: u = 0; t += f
        return round(t, 1)

    def _rollback(self):
        R = {int(k): {p["id"] for p in r} for k, r in self.lg["rosters"].items()}; self.rost, self.orphans = {}, []
        for day in range(self.last, 0, -1):
            self.rost[day] = {k: set(v) for k, v in R.items()}
            for t in reversed([x for x in self.lg["tx"] if x["sp"] == day]):
                for i in t["items"] or []:
                    a, b, p = i["fromTeamId"], i["toTeamId"], i["playerId"]
                    if b in R:
                        if p not in R[b]: self.orphans.append((b, p, day))      # added, later gone without a recorded drop
                        R[b].discard(p)
                    if a in R: R[a].add(p)

    def _fit(self, t, day, ids):
        e = abs(self.best(ids, day, self.mean) - self.actual[t].get(day, 0.))
        return 1. if e < .05 else -.04*min(e, 10)

    def exact(self):
        return {t: round(float(np.mean([self._fit(t, x, self.rost[x][t]) == 1 for x in self.actual[t]])), 3) for t in self.teams}

    def _repair(self, min_gain=1.5, rounds=60):
        self.repairs = []
        for _ in range(rounds):
            owned = {x: set().union(*r.values()) for x, r in self.rost.items()}; ops = []
            for t in self.teams:
                now = {x: self._fit(t, x, self.rost[x][t]) for x in self.rost}
                for p in self.mean:
                    for add, a in [(True, 1)] + [(True, x) for u, q, x in self.orphans if u == t and q == p] + [(False, 1)]:
                        cum, top = 0., (0., None)
                        for x in range(a, self.last + 1):
                            if (p in owned[x]) if add else (p not in self.rost[x][t]): break
                            if x in self.games(p):
                                r = self.rost[x][t]; cum += self._fit(t, x, r | {p} if add else r - {p}) - now[x]
                                if cum > top[0]: top = (cum, x)
                        if top[1]:
                            ops.append((top[0] + .8*(a > 1), add, t, p, a, top[1]))
            ops.sort(key=lambda o: -o[0]); used = set()
            for g, add, t, p, a, b in ops:
                if g < min_gain: break
                if t in used or (add and any(p in owned[x] for x in range(a, b + 1))): continue
                used.add(t); self.repairs.append((t, p, "in" if add else "out", a, b, round(g, 2)))
                for x in range(a, b + 1):
                    (self.rost[x][t].add if add else self.rost[x][t].discard)(p)
                    if add: owned[x].add(p)
            if not used:
                break

    def span(self, mp):
        w = self.lg["matchupPeriods"][str(mp)]
        return range(max(7*w[0] - 7, 1), 7*w[-1])

    def adds(self, t, mp):
        return sum(i["type"] == "ADD" and i["toTeamId"] == t for x in self.lg["tx"] if x["sp"] in self.span(mp) for i in x["items"] or [])


def fit_teams(h, keys, weeks, skip=None):
    """Lineup efficiency and streaming gain per team, shrunk to the league mean (empirical Bayes on team-weeks).
    keys[mp]: {espn id: pregame expected fp} as known on the first day of that week.
      efficiency = real points / points of the best pregame lineup of the roster actually held each day
      streaming  = best lineup of the daily roster - best lineup of the first-day roster, per week (what adds brought in)
    Days on which the team scored more than its rebuilt roster could have even with hindsight are proof of a wrong roster
    and are left out. So are whole weeks with more than 5% of such team-days: there the rebuilt rosters are unreliable and
    their errors would pass for bad management (weeks 1-6 of 2026-27: 0.92 against 0.97 afterwards)."""
    rows = []
    wrong = {mp: np.mean([h.actual[t].get(x, 0.) > h.best(h.rost[x][t], x) + .05 for t in h.teams for x in h.span(mp)]) for mp in weeks}
    good = [mp for mp in weeks if wrong[mp] <= .05]
    weeks = good if len(good) >= 3 else weeks
    for mp in weeks:
        if mp == skip: continue
        for t in h.teams:
            act = ideal = first = bad = 0.
            for x in h.span(mp):
                y = h.actual[t].get(x, 0.); r = h.rost[x][t]
                if y > h.best(r, x) + .05: bad += 1; continue
                act += y; ideal += h.best(r, x, keys[mp]); first += h.best(h.rost[h.span(mp)[0]][t], x, keys[mp])
            if ideal > 20:
                rows.append((t, mp, act, ideal, first, h.adds(t, mp), bad))
    a = np.array(rows, float)
    lost, gain = a[:, 2] - a[:, 3], a[:, 3] - a[:, 4]
    E = a[:, 2].sum()/a[:, 3].sum()

    def shrink(x):                                       # team means of x -> (posterior mean, posterior sd)
        g = [x[a[:, 0] == t] for t in h.teams]; m = np.array([v.mean() for v in g]); k = np.array([len(v) for v in g])
        s2 = sum(((v - v.mean())**2).sum() for v in g)/max(len(x) - len(g), 1)
        between = max(m.var(ddof=1) - (s2/k).mean(), 0.); w = between/(between + s2/k)
        return x.mean() + w*(m - x.mean()), np.sqrt(w*s2/k + (1 - w)**2*s2/len(x)), w, m
    base = a[:, 3].mean()
    L, Ls, wl, raw = shrink(lost); G, Gs, wg, graw = shrink(gain)
    adds = np.array([a[a[:, 0] == t, 5].mean() for t in h.teams])
    slope = float((a[:, 5]*gain).sum()/max((a[:, 5]**2).sum(), 1))
    return {"eff": float(E), "eff_sd": float(max(Ls.max()/base, .01)), "stream_pts": float(max(E*gain.mean(), 0)), "points_per_add": slope, "weeks": list(map(int, weeks)), "bad_days": int(a[:, 6].sum()),
            "teams": {str(t): {"eff": float(1 + L[k]/base), "eff_sd": float(Ls[k]/base), "eff_raw": float(1 + raw[k]/base), "stream_pts": float(max(E*G[k], 0)),
                               "stream_raw": float(E*graw[k]), "adds_per_week": float(adds[k]), "weight": float(wl[k]), "stream_weight": float(wg[k])}
                      for k, t in enumerate(h.teams)}}, rows


def past_forecasts(league, weeks, d1, build=None):
    """The real models' forecast on the first day of each past week. Today's injury labels would leak, so everybody is
    'ACTIVE' and only the current absence streak speaks; a player's NHL team is today's."""
    if build is None:
        from quant.run import build
    lg = json.loads(json.dumps(league))
    for p in [x for r in lg["rosters"].values() for x in r] + lg["available"]:
        p["inj"] = "ACTIVE"
    return {w: build(lg, asof=i2d(d1 + max(7*w - 7, 1) - 1)) for w in weeks}


def fit_drift(h, forecasts, params, n=1000, B=2000, min_origins=3):
    """How fast a frozen roster goes out of date. Everything is relative to the league's average that week, because a gain all
    teams make cancels in matchups; that common gain is reported as `mean_gain` and NOT simulated.
      moves  variance between teams of (lineup of the roster held k weeks later - lineup of the roster held at the start), both
             valued by the forecast of the later week
      error  variance of (real - simulated) points k weeks ahead, minus the variance the simulator already gives
    Both are fitted as slope x k. `error` holds everything that is missing but is very noisy (7 teams, overlapping windows), so
    the answer is `moves` plus the part of the difference that stands out from its bootstrap error (teams resampled)."""
    T, W, lg = h.teams, sorted(forecasts), h.lg; p = {**params, "drift_var": 0.}; M, E, V = {}, {}, {}
    real = {(m["mp"], m[z]["team"]): m[z]["pts"] for m in lg["schedule"] for z in ("home", "away") if m.get(z)}
    first = lambda w: h.span(w)[0]; days = lambda w: [h.d1 + x - 1 for x in h.span(w)]
    for o in W:
        s = Sim(forecasts[o], {**lg, "rosters": {str(t): [{**h.P[i], "slot": 0} for i in h.rost[first(o)][t]] for t in T}}, n=n, params=p)
        for w in [x for x in W if x >= o]:
            x = np.stack([s.score(t, s.rosters[t], days(w)) for t in T])
            E[o, w] = np.array([real[w, t] for t in T]) - x.mean(1); V[o, w] = float((x - x.mean(0)).var(1).sum()/(len(T) - 1))
        for q in [x for x in W if x <= o]:
            M[q, o] = np.array([s.ideal(map(str, h.rost[first(q)][t]), days(o))[0].sum(0).mean() for t in T])
    ks = [k for k in range(len(W)) if len(W) - k >= min_origins]; w = np.array([len(W) - k for k in ks], float); K = np.array(ks, float)

    def slopes(ix):
        var = lambda d: float(((d[:, ix] - d[:, ix].mean(1, keepdims=True))**2).sum()/(len(d)*(len(ix) - 1)))
        mv = np.array([var(np.stack([M[o + k, o + k] - M[o, o + k] for o in W if o + k in W])) for k in ks])
        ex = np.array([var(np.stack([E[o, o + k] for o in W if o + k in W])) - np.mean([V[o, o + k] for o in W if o + k in W]) for k in ks])
        kb = (w*K).sum()/w.sum()
        return (w*K*mv).sum()/(w*K*K).sum(), (w*(K - kb)*ex).sum()/(w*(K - kb)**2).sum(), mv, ex
    a, e, mv, ex = slopes(np.arange(len(T))); rng = np.random.default_rng(0)
    # bootstrap copies understate the spread by (n-1)/n
    b = np.array([slopes(rng.integers(0, len(T), len(T)))[:2] for _ in range(B)])*len(T)/(len(T) - 1); d = e - a; se = float((b[:, 1] - b[:, 0]).std())
    keep = max(1 - se*se/max(d*d, 1e-9), 0.) if d > 0 else 0.
    gain = [float(np.mean([M[o + k, o + k] - M[o, o + k] for o in W if o + k in W])) for k in ks]
    return {"drift_var": float(a + keep*d), "drift_fit": {"moves": float(a), "moves_se": float(b[:, 0].std()), "error": float(e), "error_se": float(b[:, 1].std()), "kept": float(keep),
            "weeks_ahead": ks, "mean_gain": gain, "sd_moves": [float(np.sqrt(x)) for x in mv], "excess_var": [float(x) for x in ex], "sim_var": [float(np.mean([V[o, o + k] for o in W if o + k in W])) for k in ks]}}


# ---------------------------------------------------------------- stand-in forecast (season averages), until run.py's exists
def fit_avail(sk, gm, seasons):
    """P(a regular dresses h team games ahead | how many in a row he has just missed): table [streak][h-1], h = 1..25."""
    num, den = np.zeros((len(STREAKS), 25)), np.zeros((len(STREAKS), 25))
    for s in seasons:
        a, g = sk[sk.season == s], gm[gm.season == s]
        for t in sorted(a.t.unique()):
            gid = list(g[(g.home == t) | (g.away == t)].gid)
            m = a[a.t == t].assign(v=1).pivot_table(index="p", columns="gid", values="v", fill_value=0).reindex(columns=gid, fill_value=0).values
            for r in m:
                run = 0
                for j in range(10, len(gid) - 1):
                    run = 0
                    while run < j and not r[j-1-run]: run += 1
                    if r[:j-run].sum() < max(8, .6*(j - run)): continue
                    k = next(i for i, (lo, hi) in enumerate(STREAKS) if lo <= run <= hi); f = r[j:j+25]
                    num[k, :len(f)] += f; den[k, :len(f)] += 1
    return (num/np.maximum(den, 1)).round(3).tolist()


def standin(league, asof, sk, gk, params, season=panel.CURRENT, ids=None, until="2027-04-04"):
    """forecast.json-shaped input from games before `asof`: season average shrunk to last season (evaluate.blend_baseline),
    availability from the current absence streak, goalie starts from the share of the last 10. Average opponent throughout."""
    from quant import evaluate
    ids = ids or espn_to_nhl(league, sk, gk); sched = panel.schedule()
    st = gk[gk.st == 1]; m_sk = evaluate.blend_baseline(sk, season, asof)
    last = panel.SEASONS[panel.SEASONS.index(season) - 1]
    cur, cg = sk[(sk.season == season) & (sk.date < asof)], st[(st.season == season) & (st.date < asof)]
    gp = cur.groupby("p").size(); team = cur.groupby("p").t.last(); abb = league["sched_sp"]["abbrev"]
    old = sk[sk.season == last].groupby("p").fp.agg(["mean", "size"]); old = old["mean"][old["size"] >= 20]
    lg_g = st[st.season == last].fp.mean() if (st.season == last).any() else 3.3
    a = st[st.season.isin([last]) | ((st.season == season) & (st.date < asof))].copy(); a["w"] = np.where(a.season == season, 1., .5)
    gs = (a.w*a.fp).groupby(a.p).sum(); gw = a.w.groupby(a.p).sum(); m_g = (gs + 25*lg_g)/(gw + 25)
    played, dates = {}, {}
    for t, x in cur.groupby("t"):
        dates[t] = sorted(x.date.unique())
    for p, x in cur.groupby("p"):
        played[p] = set(x.date)
    lib = params["library"]; sd = {q: np.polyfit([b["mean"] for b in v], [b["sd"] for b in v], 1) for q, v in lib.items()}
    out = {}
    fut = sched[(sched.date >= asof) & (sched.date <= until)]
    tg = {}
    for dt, h, w in zip(fut.date, fut.home, fut.away):
        tg.setdefault(h, []).append([dt, w, 1]); tg.setdefault(w, []).append([dt, h, 0])
    info = [x for r in league["rosters"].values() for x in r] + league["available"]
    for p in info:
        n, q = ids.get(p["id"]), pos_of(p)
        if n is None: continue
        if q == "G":
            mine = cg[cg.p == n]
            t = mine.t.iloc[-1] if len(mine) else ESPN2NHL.get(abb[str(p["proTeam"])], abb[str(p["proTeam"])])
            l10 = cg[cg.t == t].tail(10)
            before = float((st[(st.season == last)].p == n).sum())/82                # until his team has played 10, lean on last season
            ps = ((l10.p == n).sum() + before*(10 - len(l10)))/10; mu = float(m_g.get(n, lg_g)); s = float(np.polyval(sd[q], mu))
            G = [[*g, mu, ps] for g in tg.get(t, [])]; av = [1.]*len(G); tau = s/np.sqrt(gw.get(n, 0) + 25)
        else:
            if n not in m_sk.index and n not in old.index: continue
            t = team[n] if n in team.index else ESPN2NHL.get(abb[str(p["proTeam"])], abb[str(p["proTeam"])])
            mu = float(m_sk[n]) if n in m_sk.index else float(old[n]); s = float(np.polyval(sd[q], mu)); run = 0
            for x in reversed(dates.get(t, [])):
                if x in played.get(n, ()): break
                run += 1
            k = next(i for i, (lo, hi) in enumerate(STREAKS) if lo <= run <= hi)
            G = [[*g, 1.] for g in tg.get(t, [])]; av = [params["avail"][k][min(j, 24)] for j in range(len(G))]; tau = s/np.sqrt(gp.get(n, 0) + 25)
        out[str(p["id"])] = {"nhl": int(n), "pos": q, "team": t, "inj": p["inj"], "mu": mu, "tau": float(tau), "sigma": s, "avail": av, "games": G}
    return {"date": asof, "players": out}


# ---------------------------------------------------------------- calibration on the matchups already played
def validate(league, sk, gk, params, weeks, n=2000, h=None, seed=0, corr=True, forecasts=None):
    """Forecast every completed week from games before its first day and the roster held that day.
    forecasts: {week: forecast} (e.g. past_forecasts); default the stand-in. Manager parameters are refitted without the week being forecast. Returns (team-week rows, matchup rows)."""
    h = h or History(league, sk[sk.season == panel.CURRENT], gk[gk.season == panel.CURRENT])
    fcs = forecasts or {mp: standin(league, i2d(h.d1 + h.span(mp)[0] - 1), sk, gk, params, ids=h.N) for mp in weeks}
    keys = {mp: {int(i): (np.mean([g[3] for g in p["games"]] or [0]) if p["pos"] == "G" else p["mu"]) for i, p in f["players"].items()} for mp, f in fcs.items()}
    tw, mu = [], []
    for mp in weeks:
        first = h.span(mp)[0]
        lg = {**league, "rosters": {str(t): [{**h.P[i], "slot": 0} for i in h.rost[first][t]] for t in h.teams}}
        s = Sim(fcs[mp], lg, n=n, seed=seed, params={**params, **fit_teams(h, keys, weeks, skip=mp)[0]}, corr=corr)
        days = [h.d1 + x - 1 for x in h.span(mp)]; S = {t: s.score(t, s.rosters[t], days) for t in h.teams}
        real = {}
        for m in league["schedule"]:
            if m["mp"] != mp: continue
            for z in ("home", "away"):
                if m.get(z): real[m[z]["team"]] = m[z]["pts"]
        for t in h.teams:
            x = S[t]; tw.append((mp, t, real[t], float(x.mean()), float(x.std()), float((x < real[t]).mean() + .5*(x == real[t]).mean())))
        for m in league["schedule"]:
            if m["mp"] == mp and m.get("home") and m.get("away"):
                a, b = m["home"], m["away"]; d = S[a["team"]] - S[b["team"]]; y = a["pts"] - b["pts"]
                mu.append((mp, a["team"], b["team"], round(y, 1), float(d.mean()), float(d.std()), float((d < y).mean() + .5*(d == y).mean()), float((d > 0).mean() + .5*(d == 0).mean())))
    return tw, mu


def calibration(tw, mu, B=4000):
    """Spread, interval coverage and Brier score, with bootstrap intervals over rows.
    Rows of one week share players and league-wide scoring, so the intervals are somewhat too narrow."""
    rng = np.random.default_rng(0); t, m = np.array(tw, float), np.array(mu, float)
    ci = lambda f, x: [round(float(v), 3) for v in np.quantile([f(x[rng.integers(0, len(x), len(x))]) for _ in range(B)], (.025, .975))]
    out = {}
    for name, x, y, mean, sd, pit in (("team_week", t, 2, 3, 4, 5), ("margin", m, 3, 4, 5, 6)):
        z = lambda a: float(np.sqrt((((a[:, y] - a[:, mean])/a[:, sd])**2).mean()))
        o = {"n": len(x), "bias": round(float((x[:, y] - x[:, mean]).mean()), 2), "predicted_sd": round(float(x[:, sd].mean()), 2),
             "rmse": round(float(np.sqrt(((x[:, y] - x[:, mean])**2).mean())), 2), "z_rms": round(z(x), 3), "z_rms_ci": ci(z, x)}
        for c in (.5, .8, .9):
            f = lambda a, c=c: float((abs(a[:, pit] - .5) <= c/2).mean()); o[f"cover{int(c*100)}"] = (round(f(x), 3), ci(f, x))
        out[name] = o
    w = np.where(m[:, 3] == 0, .5, m[:, 3] > 0); p = m[:, 7]; r = np.column_stack([p, w])
    br = lambda a: float(((a[:, 0] - a[:, 1])**2).mean())
    out["win"] = {"n": len(m), "brier": round(br(r), 4), "brier_ci": ci(br, r), "coin_flip": .25, "gain_ci": ci(lambda a: .25 - br(a), r),
                  "expected_brier": round(float((p*(1 - p)).mean()), 4), "favourite_won": round(float(np.where(p > .5, w, 1 - w).mean()), 3), "mean_favourite_p": round(float(np.maximum(p, 1 - p).mean()), 3)}
    return out


def fit(path=None):
    """Fit everything the simulator needs and write quant/data/out/sim_params.json."""
    sk, gk, gm, _ = panel.load(); hs = [s for s in HIST]
    H = lambda d: d[d.season.isin(hs)]
    r = residuals(H(sk), H(gk)); corr, f = fit_correlation(r); lags, rho = fit_persistence(H(sk), H(gm), hs)
    p = {"library": fit_library(r), **f, "rho_avail": rho, "correlations": corr, "avail_lags": lags, "avail": fit_avail(H(sk), H(gm), hs), "seasons": hs}
    past = f"{panel.DATA}/league.json"; h = None
    if not os.path.exists(past):                         # no league history: how rivals run their teams keeps its defaults
        return _save(p, path), h
    lg = json.load(open(past)); h = History(lg, sk[sk.season == panel.CURRENT], gk[gk.season == panel.CURRENT])
    weeks = list(range(1, lg["mp"])); keys = {}
    for mp in weeks:
        fc = standin(lg, i2d(h.d1 + h.span(mp)[0] - 1), sk, gk, p, ids=h.N)["players"]
        keys[mp] = {int(i): (np.mean([g[3] for g in x["games"]] or [0]) if x["pos"] == "G" else x["mu"]) for i, x in fc.items()}
    p.update(fit_teams(h, keys, weeks)[0])
    return _save(p, path), h


def _save(p, path=None):
    os.makedirs(OUT, exist_ok=True); f = path or f"{OUT}/sim_params.json"
    if os.path.exists(f):                                # the drift is fitted separately (needs the real models): keep it
        p.update({k: v for k, v in json.load(open(f)).items() if k in ("drift_var", "drift_fit")})
    with open(f + ".tmp", "w") as o:
        json.dump(p, o)
    os.replace(f + ".tmp", f)
    return p


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fit":
        p, h = fit(); print(json.dumps({k: v for k, v in p.items() if k not in ("library", "avail")}, indent=1)); h and print("exact days before/after repair", h.raw_exact, h.exact())
    elif cmd == "validate":
        sk, gk, _, _ = panel.load(); lg = json.load(open(f"{panel.DATA}/league.json")); p = json.load(open(f"{OUT}/sim_params.json"))
        print(json.dumps(calibration(*validate(lg, sk, gk, p, list(range(1, lg["mp"])))), indent=1))
    elif cmd == "drift":
        sk, gk, _, _ = panel.load(); lg = json.load(open(f"{panel.DATA}/league.json")); f = f"{OUT}/sim_params.json"; p = json.load(open(f))
        h = History(lg, sk[sk.season == panel.CURRENT], gk[gk.season == panel.CURRENT])
        p.update(fit_drift(h, past_forecasts(lg, range(1, lg["mp"]), h.d1), p)); json.dump(p, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
        print(json.dumps({k: p[k] for k in ("drift_var", "drift_fit")}, indent=1))
    else:
        print("usage: python -m quant.sim fit | drift | validate")
