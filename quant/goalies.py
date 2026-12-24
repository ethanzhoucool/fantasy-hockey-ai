"""Goalie forecasts: fantasy points for every future team game of every NHL goalie.

  m = GoalieModel().fit(train_seasons); m.predict(season, origin, out=None); m.team_games(season, origin)

Three parts, all "as of" the origin (only games with date < origin):
1. Team strength. Every regulation team-game gives three numbers against a goalie: expected goals (a logistic shot
   model), goals, shots on goal. Each is a ridge regression on attack(team) + defence(opponent) + home + back-to-backs,
   with older games fading and last season's games carried over at a discount, so early-season ratings are last season's
   shrunk to average.
2. Goalie skill. Goals saved above expected per expected goal faced, shrunk by K expected goals.
3. P(start). A conditional logit over the team's goalies (plus "somebody else"), fitted per horizon bucket.
Then a start's win, OT loss, goals, saves and shutout chances are small regressions on parts 1-2, and
mean fp = 4 P(W) - 2 E(GA) + .2 E(SV) + 3 P(SO) + P(OTL)."""
import functools
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from quant import panel

HP = dict(half=90.0,       # days for a game's weight to halve in the team ratings
          carry=0.4,      # extra discount on games from an earlier season
          ridge=8.0,      # ridge on team ratings, in games
          ridge_sog=10.0,
          xg_weight=0.6,  # share of expected goals (vs actual goals) in the scoring signal
          skill_k=300.0,   # expected goals of league-average play mixed into a goalie's record
          skill_half=1000.0)  # days for goalie-skill evidence to halve
BUCKETS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 30), (31, 99)]  # horizon in team games
TYPES = ["snap", "slap", "tip-in", "backhand", "deflected", "wrap-around"]
MOVED = {"ARI": "UTA"}


def _prev(season, n=1):
    i = panel.SEASONS.index(season) - n
    return panel.SEASONS[i] if i >= 0 else None


def _days(d):
    return pd.to_datetime(pd.Series(np.asarray(d))).values.astype("datetime64[D]").astype(int)


# ---------- shots and expected goals ----------
def shot_features(sh):
    """Unblocked attempts at a goalie, with an oriented location. Returns (rows, feature matrix)."""
    d = sh.copy()
    d["sgn"] = np.sign(d.groupby(["gid", "team", "per"]).x.transform("median")).replace(0, 1)
    same = (d.gid == d.gid.shift()) & (d.team == d.team.shift()) & (d.per == d.per.shift())
    gap = (d.sec - d.sec.shift()).where(same & (d.res.shift() != "G"), 99)
    d["reb"] = (gap <= 3).astype(float)
    d = d[(d.res != "B") & (d.net == 1)].copy()
    x, y = (d.x * d.sgn).fillna(60).to_numpy(float), d.y.fillna(0).abs().to_numpy(float)
    dx = np.maximum(89 - x, 0.5)
    dist, ang = np.hypot(89 - x, y), np.degrees(np.arctan2(y, dx))
    cols = [dist / 30, np.log(dist + 3), ang / 45, (ang / 45) ** 2, d.reb, d.reb * np.minimum(dist, 60) / 30,
            (d.adv > 0), (d.adv > 1), (d.adv < 0), (d.per > 3)]
    cols += [(d.type == t) for t in TYPES] + [(d.type == "tip-in") * dist / 30]
    return d, np.column_stack([np.asarray(c, float) for c in cols])


def fit_xg(sh):
    from sklearn.linear_model import LogisticRegression
    d, X = shot_features(sh)
    m = LogisticRegression(max_iter=2000).fit(X, (d.res == "G").astype(int))
    return [float(m.intercept_[0])] + [float(v) for v in m.coef_[0]]


# ---------- game tables ----------
def b2b_flags(gm):
    """One row per team-game with rest facts known from the schedule: 2nd night / 1st night of a back-to-back."""
    a = pd.concat([gm[["gid", "date", "home", "away"]].set_axis(["gid", "date", "t", "o"], axis=1).assign(h=1),
                   gm[["gid", "date", "away", "home"]].set_axis(["gid", "date", "t", "o"], axis=1).assign(h=0)])
    a = a.sort_values(["t", "date", "gid"]).reset_index(drop=True)
    dn = _days(a.date)
    gap = np.diff(dn, prepend=-10**6)
    first = (a.t != a.t.shift()).to_numpy()
    a["b2"] = ((gap == 1) & ~first).astype(int)
    a["b1"] = np.append(a.b2.to_numpy()[1:] * (a.t.to_numpy()[1:] == a.t.to_numpy()[:-1]), 0).astype(int)
    a["day"] = dn
    a = a.merge(a[["gid", "t", "b2"]].rename(columns={"t": "o", "b2": "ob2"}), on=["gid", "o"], how="left")
    return a.sort_values(["day", "gid", "h"], kind="stable").reset_index(drop=True)


def team_table(gm, sh, xg):
    """Per team-game (t attacks): regulation goals, xG and shots on goal against a goalie."""
    d, X = shot_features(sh)
    d["xg"] = expit(xg[0] + X @ np.array(xg[1:]))
    d["goal"], d["on"] = (d.res == "G").astype(float), d.res.isin(["G", "S"]).astype(float)
    reg = d[d.per <= 3].groupby(["gid", "team"])[["goal", "xg", "on"]].sum()
    a = b2b_flags(gm)
    a = a.join(reg, on=["gid", "t"]).fillna({"goal": 0.0, "xg": 0.0, "on": 0.0})
    g = d.dropna(subset=["goalie"]).groupby(["gid", "goalie"])[["xg", "goal"]].sum().reset_index()
    g["goalie"] = g.goalie.astype(int)
    return a, g


class Season:
    """Everything the forecasts need for one season: its games plus the ones before it, and its full schedule."""

    def __init__(self, season, xg, tables=None):
        self.season, prevs = season, [s for s in (_prev(season, 2), _prev(season)) if s]
        tt, gg, kk = [], [], []
        for s in prevs + [season]:
            a, g, k = (tables or season_tables)(s, tuple(xg))
            tt.append(a), gg.append(g), kk.append(k)
        self.tt = pd.concat(tt, ignore_index=True)
        self.gg = pd.concat(gg, ignore_index=True).merge(
            pd.concat(kk)[["gid", "date"]].drop_duplicates("gid"), on="gid")
        self.gg["day"] = _days(self.gg.date)
        self.k = kk[-1]
        self.kprev = kk[-2] if len(kk) > 1 else kk[-1].iloc[:0]
        sch = panel.schedule(season) if season == panel.CURRENT else None
        self.sched = b2b_flags(sch) if sch is not None else tt[-1].drop(columns=["goal", "xg", "on"])


@functools.lru_cache(maxsize=16)
def season_tables(season, xg):
    _, gk, gm, sh = panel.load((season,))
    a, g = team_table(gm, sh, xg)
    a["season"] = season
    for c in ("t", "o"):
        a[c] = a[c].replace(MOVED)
    k = gk[["gid", "season", "date", "p", "n", "t", "o", "h", "st", "toi", "ga", "sv", "sa", "dec", "so", "fp"]].copy()
    k["t"], k["o"] = k.t.replace(MOVED), k.o.replace(MOVED)
    return a, g, k


# ---------- part 1: team ratings ----------
def ratings(S, origin, hp):
    """Ridge ratings from games before the origin: {metric: (intercept, home, own b2b, opponent b2b, attack, defence)}."""
    day = _days([origin])[0]
    d = S.tt[S.tt.date < origin]
    start = S.sched.day.min()
    cur = (d.season == S.season).to_numpy()
    # the summer doesn't count as elapsed time: earlier seasons get `carry` per season instead
    last = d.groupby("season").day.transform("max").to_numpy()
    back = np.where(cur, day - d.day, max(day - start, 0) + last - d.day)
    nback = panel.SEASONS.index(S.season) - d.season.map(panel.SEASONS.index).to_numpy()
    w = 0.5 ** (np.maximum(back, 0) / hp["half"]) * hp["carry"] ** nback
    teams = sorted(set(S.sched.t) | set(d.t))
    ix = {t: i for i, t in enumerate(teams)}
    n, m = len(teams), len(d)
    X = np.zeros((m, 4 + 2 * n))
    X[:, 0], X[:, 1], X[:, 2], X[:, 3] = 1, d.h - .5, d.b2, d.ob2
    r = np.arange(m)
    X[r, 4 + d.t.map(ix).to_numpy()] = 1
    X[r, 4 + n + d.o.map(ix).to_numpy()] = 1
    XtW = X.T * w
    A = XtW @ X
    level = (w * d.goal).sum() / (w * d.xg).sum()
    a = hp["xg_weight"]  # and xG is rescaled to goals with the same weights
    out = {"teams": teams}
    for name, y, lam in (("g", a * level * d.xg + (1 - a) * d.goal, hp["ridge"]), ("s", d.on, hp["ridge_sog"])):
        # home and back-to-back effects are small, so they get a few hundred games of shrinkage of their own
        P = np.diag(np.r_[1e-6, 20, 20, 20, np.full(2 * n, lam)])
        out[name] = np.linalg.solve(A + P, XtW @ y.to_numpy())
    return out


def project(R, t, o, h, b2, ob2):
    """Expected regulation goals and shots for team t against o."""
    ix = {x: i for i, x in enumerate(R["teams"])}
    n = len(ix)
    i, j = np.array([ix[x] for x in t]), np.array([ix[x] for x in o])
    f = lambda b: b[0] + b[1] * (h - .5) + b[2] * b2 + b[3] * ob2 + b[4 + i] + b[4 + n + j]
    return np.maximum(f(R["g"]), .8), np.maximum(f(R["s"]), 12.)


# ---------- part 2: goalie skill ----------
def skills(S, origin, hp):
    """{goalie: share of expected goals he saves above average}, shrunk."""
    day = _days([origin])[0]
    g = S.gg[S.gg.date < origin]
    if not len(g):
        return {}
    w = 0.5 ** ((day - g.day) / hp["skill_half"])
    level = (w * g.goal).sum() / (w * g.xg).sum()
    d = pd.DataFrame({"p": g.goalie, "x": w * g.xg * level, "s": w * (g.xg * level - g.goal)}).groupby("p").sum()
    return (d.s / (d.x + hp["skill_k"])).to_dict()


# ---------- part 3: who starts ----------
FEATS = ["other", "l_short", "l_mid", "l_dressed", "l_last", "started_last", "last_x_leg2", "mid_x_leg2", "mid_x_leg1",
         "miss1", "miss3", "miss10", "streak", "never", "skill", "l_season"]


def goalie_state(S, origin, skill, out=None, teams=None):
    """{team: [candidate dict]} from the goalies each team dressed before the origin."""
    k = S.k[S.k.date < origin]
    if k.empty or k.t.nunique() < S.sched.t.nunique():  # opening days: fall back on how last season ended
        missing = set(S.sched.t) - set(k.t)
        k = pd.concat([S.kprev[S.kprev.t.isin(missing)], k])
    team_of = k.groupby("p").t.last()
    ps = S.kprev[S.kprev.st == 1].groupby("p").size()
    res = {t: [] for t in k.t.unique()}
    for t, d in k.groupby("t"):
        gids = d.drop_duplicates("gid").gid.to_numpy()
        N = len(gids)
        pos = {g: i for i, g in enumerate(gids)}
        last_day = d.date.iloc[-1]
        for p, x in d.groupby("p"):
            if team_of[p] != t:
                continue
            dressed = np.array([pos[g] for g in x.gid])
            starts = np.array([pos[g] for g in x.gid[x.st == 1]], int)
            c = {"p": int(p), "n": x.n.iloc[-1], "miss": N - 1 - dressed[-1], "prev": ps.get(p, 0) / 82 if len(ps) else .4,
                 "skill": skill.get(p, 0.), "last_day": last_day, "gs": len(starts), "team_n": N}
            # what last season says about his share: his own starts, or a backup's share if he had few
            # (the first season in the data has no season before it)
            prior = float(np.clip(ps.get(p, 0) / 82, .12, .75)) if len(ps) else .4
            c["now"] = _shares(dressed, starts, N, prior)
            # had he never left: the same numbers at his last dressed game, for a known return date
            c["back"] = _shares(dressed, starts, dressed[-1] + 1, prior)
            if c["miss"] > 25 and not (out and int(p) in out):
                continue
            res.setdefault((teams or {}).get(int(p), t), []).append(c)  # just traded: his old share, on the new team
    return res


def _shares(dressed, starts, N, prior):
    """Start shares over a short, middle and season-long window, each mixed with a few games of last season's share."""
    sw = lambda half, k: float((0.5 ** ((N - 1 - starts) / half)).sum() + k * prior) / float((0.5 ** (np.arange(N) / half)).sum() + k)
    streak = 0
    while N - 1 - streak in set(starts.tolist()):
        streak += 1
    return {"short": sw(3, 1), "mid": sw(12, 3), "season": sw(60, 6), "dressed": (len(starts) + 4 * prior) / (len(dressed) + 4.),
            "last": float(len(starts) > 0 and starts[-1] == N - 1), "streak": min(streak, 6) / 6, "never": float(len(starts) == 0)}


def cand_matrix(cands, back=None):
    """Static features per candidate (last row = somebody else). back: set of ids treated as returned to health."""
    F = np.zeros((len(cands) + 1, len(FEATS)))
    F[-1, 0] = 1
    for i, c in enumerate(cands):
        ret = back and c["p"] in back
        s = c["back"] if ret else c["now"]
        m = 0 if ret else c["miss"]
        F[i, 1:6] = np.log(s["short"] + .03), np.log(s["mid"] + .03), np.log(s["dressed"]), np.log((c["prev"] + .08) / .48), s["last"] * (not ret)
        F[i, 9:15] = 1 <= m <= 2, 3 <= m <= 9, m >= 10, s["streak"] * (not ret), s["never"], 10 * c["skill"]
        F[i, 15] = np.log(s["season"] + .03)
    return F


def game_matrix(F, leg1, leg2, k):
    """Add the features that depend on the game: nights of a back-to-back."""
    G = F.copy()
    G[:-1, 6] = F[:-1, 5] * leg2 * (k == 1)
    G[:-1, 7] = F[:-1, 2] * leg2
    G[:-1, 8] = F[:-1, 2] * leg1
    return G


def _softmax(G, b):
    u = G @ b
    e = np.exp(u - u.max())
    return e / e.sum()


def fit_softmax(X, grp, y, w, l2=2.0):
    """Conditional logit. X rows, grp = group number per row (contiguous), y = chosen row, w = weight per group."""
    st = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
    gi = np.cumsum(np.r_[True, grp[1:] != grp[:-1]]) - 1

    def f(b):
        u = X @ b
        u = u - np.maximum.reduceat(u, st)[gi]
        e = np.exp(u)
        p = e / np.add.reduceat(e, st)[gi]
        ll = (w[gi] * y * np.log(np.maximum(p, 1e-12))).sum()
        return -ll + l2 * (b @ b) / 2, -(X.T @ (w[gi] * (y - p))) + l2 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


# ---------- small regressions ----------
def glm(X, y, w, kind, l2=1e-3):
    """Weighted Poisson / logistic / linear regression with an intercept."""
    X = np.column_stack([np.ones(len(X)), X])
    y, w = np.asarray(y, float), np.asarray(w, float) / np.mean(w)
    pen = np.r_[0, np.full(X.shape[1] - 1, l2 * len(y))]
    if kind == "lin":
        return np.linalg.solve((X.T * w) @ X + np.diag(pen), (X.T * w) @ y)

    def f(b):
        u = np.clip(X @ b, -30, 30)
        if kind == "pois":
            m = np.exp(u); v = (w * (m - y * u)).sum()
        else:
            m = expit(u); v = (w * (np.logaddexp(0, u) - y * u)).sum()
        return (v + (pen * b * b).sum() / 2) / len(y), (X.T @ (w * (m - y)) + pen * b) / len(y)
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500}).x


def ev(b, X, kind):
    u = b[0] + X @ np.asarray(b[1:])
    return u if kind == "lin" else np.exp(np.clip(u, -30, 30)) if kind == "pois" else expit(u)


PARTS = {"ga": "pois", "sv": "lin", "win": "logit", "otl": "logit", "so": "logit", "var": "pois", "neg": "logit"}


def start_X(d):
    """Regressors of a start's outcome. xga/xgf/sa = team-level forecasts, z = his shrunken skill."""
    z = 30 * d.z  # about one sd, so the small ridge in glm treats it like the rest
    edge = np.log(d.xgf) - np.log(d.xga)
    return {"ga": np.column_stack([np.log(d.xga / 2.8), z]),
            "sv": np.column_stack([d.sa - 28, d.xga - 2.8, z]),
            "win": np.column_stack([edge, z]),
            "otl": np.column_stack([edge, np.abs(edge)]),
            "so": np.column_stack([np.log(d.xga / 2.8), d.sa - 28, z]),
            "var": np.column_stack([np.log(d.xga / 2.8), edge]),
            "neg": np.column_stack([np.log(d.xga / 2.8), edge, d.sa - 28, z])}


def season_origins(season, step=14):
    y = int(season[:4])
    return [x.strftime("%Y-%m-%d") for x in pd.date_range(f"{y}-10-18", f"{y+1}-04-05", freq=f"{step}D")]


class GoalieModel:
    def __init__(self, **hp):
        self.hp = {**HP, **hp}
        self.xg = self.start = self.team = None
        self.soft, self.back = {}, 0.0

    # ----- fitting -----
    def fit(self, train_seasons):
        train = [s for s in panel.SEASONS if s in set(train_seasons)]
        self.train = train
        if self.xg is None:
            self.xg = fit_xg(pd.concat([panel.load((s,))[3] for s in train], ignore_index=True))
        self._S = {}
        P = pd.concat([self.start_pairs(s) for s in train], ignore_index=True)
        self.fit_parts(P)
        self.fit_starts(train)
        self.back = self.fit_return(train)
        return self

    def data(self, season):
        if not hasattr(self, "_S"):
            self._S = {}
        if season not in self._S:
            self._S[season] = Season(season, self.xg)
        return self._S[season]

    def start_pairs(self, season, step=14, origins=None):
        """Every later start as forecast from each origin, with its outcome and weight 1 / forecasts of that start."""
        S, rows = self.data(season), []
        st = S.k[S.k.st == 1].drop(columns="sa")  # `sa` below is the forecast
        for o in origins or season_origins(season, step):
            g = self.team_view(S, o)
            z = skills(S, o, self.hp)
            f = st[st.date >= o].merge(g.drop(columns=["date", "o", "h"]), on=["gid", "t"])
            f["z"], f["origin"] = f.p.map(z).fillna(0.0), o
            rows.append(f)
        P = pd.concat(rows, ignore_index=True)
        P["w"] = 1 / P.groupby(["gid", "t"]).gid.transform("size")
        P["hz"] = _days(P.date) - _days(P.origin)
        return P

    def fit_parts(self, P):
        X = start_X(P)
        y = {"ga": P.ga, "sv": P.sv, "win": P.dec == "W", "otl": P.dec == "O", "so": P.so.fillna(0), "neg": P.fp < 0}
        self.start = {k: list(map(float, glm(X[k], y[k], P.w, PARTS[k]))) for k in y}
        mu = self.outcomes(P, var=False)["mu_start"]
        self.start["var"] = list(map(float, glm(X["var"], (P.fp - mu) ** 2, P.w, "pois")))
        # team-level win and OT-loss chances (whoever is in goal): symmetric, home ice is already in the ratings
        won, ot = self._results(P)
        e = np.column_stack([np.log(P.xgf) - np.log(P.xga), P.h - .5])
        self.team = {"win": list(map(float, glm(e, won, P.w, "logit"))), "otl": list(map(float, glm(e, ot, P.w, "logit")))}

    def _results(self, P):
        r = []
        for s in P.season.unique():
            gm = panel.load((s,))[2]
            for t, u, a, b in (("home", "away", "hs", "as"), ("away", "home", "as", "hs")):
                r.append(pd.DataFrame({"gid": gm.gid, "t": gm[t].replace(MOVED), "won": gm[a] > gm[b],
                                       "otl": (gm[a] < gm[b]) & (gm["last"] != "REG")}))
        m = P[["gid", "t"]].merge(pd.concat(r), on=["gid", "t"], how="left")
        return m.won.to_numpy(float), m.otl.to_numpy(float)

    def fit_starts(self, train):
        X, grp, y, w, kk, n = [], [], [], [], [], 0
        for s in train:
            S = self.data(s)
            who = S.k[S.k.st == 1].set_index(["gid", "t"]).p.to_dict()
            for o in season_origins(s, 5):
                cands = goalie_state(S, o, skills(S, o, self.hp))
                fut = S.sched[S.sched.date >= o]
                for t, d in fut.groupby("t"):
                    if t not in cands:
                        continue
                    c = cands[t]
                    F = cand_matrix(c)
                    ids = [z["p"] for z in c]
                    for k, (gid, l1, l2) in enumerate(zip(d.gid, d.b1, d.b2), 1):
                        p = who.get((gid, t))
                        if p is None:
                            continue
                        yy = np.zeros(len(F)); yy[ids.index(p) if p in ids else -1] = 1
                        X.append(game_matrix(F, l1, l2, k)); y.append(yy); kk.append(k)
                        grp.append(np.full(len(F), n)); n += 1
        kk, sizes = np.array(kk), np.array([len(a) for a in y])
        X, y, grp = np.vstack(X), np.concatenate(y), np.concatenate(grp)
        kr = np.repeat(kk, sizes)
        self.soft = {}
        for i, (a, b) in enumerate(BUCKETS):
            m = (kr >= a) & (kr <= b)
            ng = ((kk >= a) & (kk <= b)).sum()
            # the same goalie-season is seen from many origins, so rows count for less than one each
            self.soft[str(i)] = list(map(float, fit_softmax(X[m], grp[m], y[m], np.full(ng, 1 / (1 + (b - a) / 2)))))

    def fit_return(self, train):
        """Daily chance that a regular who hasn't dressed for 3+ team games dresses again (constant hazard)."""
        back = days = 0
        for s in train:
            S = self.data(s)
            dressed = {p: _days(d) for p, d in S.k.groupby("p").date}
            for o in season_origins(s):
                now = _days([o])[0]
                for c in itertools.chain.from_iterable(goalie_state(S, o, {}).values()):
                    if c["miss"] >= 3 and c["back"]["season"] >= .3:
                        later = dressed[c["p"]][dressed[c["p"]] >= now]
                        back += len(later) > 0
                        days += (later[0] if len(later) else S.sched.day.max()) - now + 1
        return back / max(days, 1)

    # ----- forecasting -----
    def team_view(self, S, origin):
        """One row per (team, game on or after the origin)."""
        f = S.sched[S.sched.date >= origin].copy()
        R = ratings(S, origin, self.hp)
        h, b2, ob2 = f.h.to_numpy(), f.b2.to_numpy(), f.ob2.to_numpy()
        f["xgf"], f["sf"] = project(R, f.t, f.o, h, b2, ob2)
        f["xga"], f["sa"] = project(R, f.o, f.t, 1 - h, ob2, b2)
        if self.team:
            e = np.column_stack([np.log(f.xgf) - np.log(f.xga), h - .5])
            f["p_win"], f["p_otl"] = ev(self.team["win"], e, "logit"), ev(self.team["otl"], e, "logit")
            f["p_win"] /= f.groupby("gid").p_win.transform("sum")
        return f.drop(columns=["season"], errors="ignore")

    def team_games(self, season, origin):
        f = self.team_view(self.data(season), origin)
        return f.rename(columns={"t": "team", "o": "opp", "h": "home"})[
            ["gid", "date", "team", "opp", "home", "xgf", "xga", "sf", "sa", "p_win", "p_otl", "b2", "ob2"]].reset_index(drop=True)

    def outcomes(self, d, var=True):
        X = start_X(d)
        e = {k: ev(self.start[k], X[k], PARTS[k]) for k in PARTS if k != "var" or var}
        r = {"p_win": e["win"], "p_otl": e["otl"], "p_so": e["so"], "ga": e["ga"], "sv": e["sv"], "p_neg": e["neg"],
             "mu_start": 4 * e["win"] - 2 * e["ga"] + .2 * e["sv"] + 3 * e["so"] + e["otl"]}
        if var:
            r["sd_start"] = np.sqrt(e["var"])
        return pd.DataFrame(r, index=d.index)

    def p_start(self, S, origin, out=None, skill=None, teams=None):
        """Long table (p, n, t, gid, p_start), candidates only; what is missing from 1 is somebody else."""
        now = _days([origin])[0]
        out = {int(p): d for p, d in (out or {}).items()}
        cands = goalie_state(S, origin, skill if skill is not None else skills(S, origin, self.hp), out, teams)
        rows = []
        for t, d in S.sched[S.sched.date >= origin].groupby("t"):
            c = cands.get(t) or []
            if not c:
                continue
            cache, ids = {}, {x["p"] for x in c}
            unsure = [p for p in ids if p in out and out[p] is None]
            for k, (gid, date, day, l1, l2) in enumerate(zip(d.gid, d.date, d.day, d.b1, d.b2), 1):
                b = np.array(self.soft[str(next(i for i, (_, z) in enumerate(BUCKETS) if k <= z))])
                gone0 = {p for p in ids if out.get(p) and date < out[p]}
                pb = 1 - np.exp(-self.back * (day - now))  # an injured goalie without a date may be back by then
                P = np.zeros(len(c))
                for r in range(len(unsure) + 1):
                    for away in itertools.combinations(unsure, r):
                        gone = frozenset(gone0.union(away))
                        if gone not in cache:
                            keep = [i for i, x in enumerate(c) if x["p"] not in gone]
                            # an injured goalie counts as healthy, with his old share, once he is back
                            cache[gone] = keep, cand_matrix([c[i] for i in keep], {p for p in out if p not in gone})
                        keep, F = cache[gone]
                        P[keep] += (1 - pb) ** r * pb ** (len(unsure) - r) * _softmax(game_matrix(F, l1, l2, k), b)[:-1]
                rows += [(x["p"], x["n"], t, gid, k, v) for x, v in zip(c, P)]
        return pd.DataFrame(rows, columns=["p", "n", "t", "gid", "k", "p_start"])

    def predict(self, season, origin, out=None, teams=None):
        """out: {goalie: return date or None} for the injured; teams: {goalie: team} for those traded since they dressed."""
        S = self.data(season)
        z = skills(S, origin, self.hp)
        f = self.p_start(S, origin, out, z, teams).merge(self.team_view(S, origin), on=["gid", "t"])
        f["z"] = f.p.map(z).fillna(0.0)
        f = pd.concat([f.drop(columns=["p_win", "p_otl"]), self.outcomes(f)], axis=1)
        return f[["p", "n", "t", "gid", "date", "o", "h", "p_start", "mu_start", "sd_start", "p_win", "p_otl", "p_so",
                  "p_neg", "ga", "sv", "z", "k", "b2", "ob2"]].sort_values(["date", "gid", "t", "p"]).reset_index(drop=True)

    # ----- storage -----
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"hp": self.hp, "xg": self.xg, "start": self.start, "team": self.team, "soft": self.soft,
                       "back": self.back, "train": self.train}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        m = cls(**d["hp"])
        m.xg, m.start, m.team, m.soft, m.back, m.train = (d[k] for k in ("xg", "start", "team", "soft", "back", "train"))
        return m
