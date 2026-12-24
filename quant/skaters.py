"""Skater forecast: mean fantasy points per game played, for the next 7 days and for the rest of the season.

  m = SkaterModel().fit(["20222023", ...]);  m.save(path);  SkaterModel.load(path).predict("20262027", "2026-12-24")

How it works
1. Every per-game rate (goals, assists, PP points, shots, hits, blocks, ice time, expected goals, PP attempts) is a decayed
   average: a game counts half as much after 80 more games, everything before a season boundary counts half again, and K
   pseudo-games of the position's mean pull small samples in. Ice time and PP role also get a fast version (8 games).
2. One ridge per component corrects those averages, trained at weekly origins through the whole season, not only early on.
   mu is the scoring-weighted sum of the components, so the component rates and mu always agree.
3. `game_multiplier` turns mu (average opponent, half home, no back-to-back) into one game's mean.
4. sigma is the game-to-game sd. tau is the sd of our error about the true mean, with the target's sampling noise removed.
There is deliberately no "hot last 15/30 days" input: on 2022-25 it added nothing once the season average was known.
Ages come from birth.json; a player missing there gets one guessed from his NHL id."""
import functools
import json
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "2")

import numpy as np
import pandas as pd

from quant import panel

W = {"g": 2, "a": 1, "ppp": .5, "shp": .5, "sog": .1, "hit": .1, "blk": .5}
COMP = list(W)
K = {"fp": 5, "g": 20, "a": 10, "ppp": 10, "shp": 30, "sog": 5, "hit": 3, "blk": 10, "toi": 2, "xg": 5, "ppsa": 5, "att": 5,
     "tpp": 5, "pim": 10}
STATS = list(K)
LONG, FAST, CARRY = 80, 8, .5   # half-lives in games; weight kept across a season boundary
OPP_K, OPP_CARRY = 20, .3       # opponent strength: pseudo-games of league average, weight of last season's games
LAM, NOISE_N, CLIP = .1, 25, .005
DRAFT = [(8467000, 2000), (8469000, 2001.5), (8470600, 2003), (8471214, 2004), (8471675, 2005), (8473604, 2006), (8474141, 2007),
         (8474564, 2008), (8475166, 2009), (8475791, 2010), (8476455, 2011), (8476850, 2012), (8477492, 2013), (8477934, 2014),
         (8478402, 2015), (8479318, 2016), (8480002, 2017), (8480839, 2018), (8481559, 2019), (8482109, 2020), (8482700, 2021),
         (8483515, 2022), (8484144, 2023), (8484801, 2024), (8485400, 2025), (8486100, 2026)]
SHOTS = ["snap", "slap", "tip-in", "backhand", "deflected", "wrap-around"]


@functools.lru_cache(maxsize=1)
def _births():
    f = f"{panel.DATA}/birth.json"
    d = json.load(open(f)) if os.path.exists(f) else {}
    return pd.Series({int(k): int(v[:4]) + (int(v[5:7]) - 1) / 12 + (int(v[8:10]) - 1) / 365 for k, v in d.items() if v}, dtype=float)


def age_on_oct1(p, season):
    """From the birth date; without one, from the NHL id (issued roughly in draft order) as if drafted at 18."""
    y = int(season[:4])
    guess = y - np.interp(p, [a for a, _ in DRAFT], [b for _, b in DRAFT]) + 18.3
    real = y + .75 - _births().reindex(p).values
    return np.where(np.isfinite(real), real, guess)


def _day(s):
    return pd.to_datetime(s).values.astype("datetime64[D]").astype(int)


# ---- expected goals from unblocked shot attempts ----
def _shots(sh):
    s = sh[sh.res != "B"].sort_values(["gid", "per", "sec"], kind="stable")
    side = np.sign(s.groupby(["gid", "team", "per"]).x.transform("mean")).replace(0, 1)  # the end this team attacks
    dx = 89 - s.x * side
    d, ang = np.hypot(dx, s.y), np.degrees(np.arctan2(s.y.abs(), dx.clip(lower=.5)))
    reb = (s.sec - s.groupby(["gid", "per", "team"]).sec.shift(1)) <= 3
    en = (s.net == 0) * 1.
    X = [1. + 0 * d, d / 30, (d / 30) ** 2, np.log1p(d), ang / 45, (ang / 45) ** 2, d * ang / 1350, (s.adv > 0) * (1 - en),
         (s.adv < 0) * (1 - en), reb * 1., en, en * d / 30] + [(s.type == t) * 1. for t in SHOTS]
    return s, np.column_stack(X)


def fit_xg(sh):
    s, X = _shots(sh)
    y, b, pen = (s.res == "G").values * 1., np.zeros(X.shape[1]), np.eye(X.shape[1])
    pen[0, 0] = 0
    for _ in range(12):  # penalised Newton steps
        p = 1 / (1 + np.exp(-X @ b))
        b = b + np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + pen, X.T @ (y - p) - pen @ b)
    return b


def enrich(sk, sh, xb):
    """Add each skater-game's expected goals, unblocked attempts and his team's PP attempts."""
    s, X = _shots(sh)
    a = s.assign(xg=1 / (1 + np.exp(-X @ np.asarray(xb)))).groupby(["gid", "shooter"]).xg.agg(["sum", "size"]).reset_index()
    a.columns = ["gid", "p", "xg", "att"]
    sk = sk.merge(a, on=["gid", "p"], how="left")
    sk[["xg", "att"]] = sk[["xg", "att"]].fillna(0.)
    sk["tpp"] = sk.groupby(["gid", "t"]).ppsa.transform("sum")
    return sk.sort_values(["p", "date", "gid"], kind="stable").reset_index(drop=True)


class _States:
    """Decayed sums after every game of every player, so an origin only has to look up each player's last game before it."""

    def __init__(self, sk):
        self.ps, i = np.unique(sk.p.values, return_inverse=True)
        k = sk.groupby("p").cumcount().values
        P, G = len(self.ps), k.max() + 1
        self.day, self.sea = np.full((P, G), 10 ** 7), np.zeros((P, G), int)
        self.day[i, k], self.sea[i, k] = _day(sk.date), sk.season.str[:4].astype(int)
        X = np.zeros((len(STATS) + 1, P, G))
        X[-1, i, k] = 1
        for c, name in enumerate(STATS):
            X[c, i, k] = sk[name]
        self.S = {}
        for h, H in (("l", LONG), ("s", FAST)):
            S, d = X.copy(), .5 ** (1 / H)
            for j in range(1, G):
                S[:, :, j] += S[:, :, j - 1] * d * CARRY ** np.clip(self.sea[:, j] - self.sea[:, j - 1], 0, 9)
            self.S[h] = S
        self.isD = sk.groupby("p").isD.last().values

    def at(self, season, origin, players=None):
        """Players whose last game is in this season or the one before (or exactly `players`), with their sums."""
        y, j = int(season[:4]), (self.day < _day([origin])[0]).sum(1) - 1
        r = np.arange(len(self.ps))
        last = np.where(j >= 0, self.sea[r, j], 0)
        i = np.flatnonzero(last >= y - 1) if players is None else np.searchsorted(self.ps, players)
        out = pd.DataFrame({"p": self.ps[i], "isD": self.isD[i], "age": age_on_oct1(self.ps[i], season),
                            "gp": ((self.sea[i] == y) & (self.day[i] < _day([origin])[0])).sum(1)})
        for h, S in self.S.items():
            v = S[:, i, j[i]] * CARRY ** (y - last[i])
            for c, name in enumerate(STATS + ["n"]):
                out[f"{h}_{name}"] = v[c]
        return out


# ---- features and ridge ----
def _shrunk(R, h, c, mean):
    return (R[f"{h}_{c}"] + K[c] * np.where(R.isD == 1, mean["1"][c], mean["0"][c])) / (R[f"{h}_n"] + K[c])


def design(R, mean, usual=True):
    """Features at an origin. usual=False (no training season had an earlier season) leaves out the sample-size terms."""
    X = {f"l_{c}": _shrunk(R, "l", c, mean) for c in STATS}
    for c in ("toi", "ppsa", "tpp"):
        X[f"s_{c}"] = _shrunk(R, "s", c, mean) - X[f"l_{c}"]
    for c in ("g", "a", "sog", "hit", "blk", "fp", "xg"):
        X[f"r_{c}"] = X[f"l_{c}"] / X["l_toi"] * 1000
    X["toi_rate"] = (X["s_toi"]) * X["l_fp"] / X["l_toi"]
    X["pp_share"] = R.l_ppsa / (R.l_tpp + 3)
    X["pp_share_new"] = R.s_ppsa / (R.s_tpp + 3) - X["pp_share"]
    X["isD"], X["age"] = R.isD * 1., (R.age - 27) / 5
    X["young"], X["old"] = np.maximum(0, 23 - R.age), np.maximum(0, R.age - 31)
    if usual:
        X["few"] = 20 / (R.l_n + 20)
        X["few_fp"], X["few_young"] = X["l_fp"] * X["few"], X["young"] * X["few"]
    return pd.DataFrame(X)


def _ridge(X, Y, w, lam=None):
    lam = LAM if lam is None else lam
    lo, hi = X.quantile(CLIP).values, X.quantile(1 - CLIP).values
    Z = np.clip(X.values, lo, hi)
    w = w / w.sum()
    m, ym = w @ Z, w @ Y
    s = np.sqrt(w @ (Z - m) ** 2) + 1e-9
    Z = (Z - m) / s
    B = np.linalg.solve((Z * w[:, None]).T @ Z + lam * np.eye(Z.shape[1]), (Z * w[:, None]).T @ (Y - ym))
    return {"cols": list(X), "lo": lo, "hi": hi, "m": m, "s": s, "b0": ym, "B": B}


def _apply(f, X):
    return f["b0"] + (np.clip(X[f["cols"]].values, f["lo"], f["hi"]) - f["m"]) / f["s"] @ f["B"]


OUT = COMP + ["toi"]


def _offset(X):
    """Starting point the ridge corrects: the shrunk component rates, scaled so they add up to the shrunk fp rate."""
    o = X[[f"l_{c}" for c in OUT]].values.copy()
    o[:, :len(COMP)] *= (X.l_fp.values / (o[:, :len(COMP)] @ np.array([W[c] for c in COMP])))[:, None]
    return o


def _mu(Y):
    return np.maximum(.1, Y[:, :len(COMP)] @ np.array([W[c] for c in COMP]))


# ---- opponent strength ----
def _team_games(sk):
    g = sk.groupby(["season", "date", "gid", "t", "o"]).xg.sum().reset_index()
    a = g.rename(columns={"t": "o", "o": "t", "xg": "xga"})  # what team t allowed
    a["t"] = a.t.replace("ARI", "UTA")
    return a.sort_values(["t", "date"], kind="stable").reset_index(drop=True)


def _allowed(a, league):
    """Each team-game's as-of xG allowed relative to the league's, before that game."""
    v = (a.xga / a.season.map(league) - 1).values
    r, S, N, pt, ps = np.zeros(len(a)), 0., 0., None, None
    for i, (t, s) in enumerate(zip(a.t.values, a.season.values)):
        if t != pt:
            S = N = 0.
        elif s != ps:
            S, N = S * OPP_CARRY, N * OPP_CARRY
        r[i] = S / (N + OPP_K)
        S, N, pt, ps = S + v[i], N + 1, t, s
    return r


class SkaterModel:
    def _rows(self, sk, season, st, step=7):
        """Training rows: weekly origins from Oct 25 to Mar 22, players active in their team's last 10 games."""
        y, d = int(season[:4]), sk[sk.season == season]
        dates = {t: np.sort(x.unique()) for t, x in d.groupby("t").date}
        out = []
        for o in pd.date_range(f"{y}-10-25", f"{y+1}-03-22", freq=f"{step}D").strftime("%Y-%m-%d"):
            past, fut = d[d.date < o], d[d.date >= o]
            last = past.groupby("p")[["t", "date"]].last()
            cut = last.t.map({t: x[x < o][-10:][0] for t, x in dates.items() if (x < o).any()})
            r = st.at(season, o, last.index[last.date >= cut].values)
            wk = fut[fut.date < (pd.Timestamp(o) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")]
            for nm, f in (("ros", fut), ("week", wk)):
                g = f.groupby("p")
                r = r.join(g[OUT + ["fp"]].mean().add_prefix(f"{nm}_"), on="p").join(g.size().rename(f"{nm}_n"), on="p")
            out.append(r.assign(season=season, origin=o))
        return pd.concat(out, ignore_index=True).fillna({"ros_n": 0, "week_n": 0})

    def _train(self, R):
        """The two ridges (rest of season, next 7 days) on these rows."""
        X, f = design(R, self.mean, self.usual), {}
        for nm, lo in (("ros", 5), ("week", 1)):
            q = (R[f"{nm}_n"] >= lo).values
            n = R[f"{nm}_n"].values[q]
            f[nm] = _ridge(X[q], R.loc[q, [f"{nm}_{c}" for c in OUT]].values - _offset(X[q]), n / (n + NOISE_N))
        return f

    def _rates(self, f, R):
        X = design(R, self.mean, self.usual)
        return _offset(X) + _apply(f, X)

    def fit(self, train_seasons, data=None):
        S = sorted(train_seasons)
        sk, _, _, sh = data or panel.load(tuple(S))
        sk, sh = sk[sk.season.isin(S)], sh[sh.season.isin(S)]
        self.trained = S
        self.xg = fit_xg(sh)
        sk = enrich(sk, sh, self.xg)
        # the first season on file has no earlier season behind it, so it only supplies history when there are others
        use, self.usual = (S[1:], True) if len(S) > 1 else (S, False)
        self.mean = {str(d): (q[STATS].mean()).to_dict() for d, q in sk[sk.season.isin(use)].groupby("isD")}
        st = _States(sk)
        R = pd.concat([self._rows(sk, s, st) for s in use], ignore_index=True)
        self.f = self._train(R)
        self._fit_noise(sk[sk.season.isin(use)], R, use)
        self._fit_games(sk, use)
        return self

    def _fit_noise(self, sk, R, use):
        # sigma^2 = quadratic in the mean, by position, from game-to-game variance within player-seasons
        v = sk.groupby(["season", "p"]).agg(m=("fp", "mean"), v=("fp", "var"), n=("fp", "size"), D=("isD", "last"))
        v = v[v.n >= 20]
        self.sig = {}
        for d, q in v.groupby("D"):
            A, w = np.column_stack([np.ones(len(q)), q.m, q.m ** 2]), np.sqrt(q.n.values) / (.3 + q.m.values)
            self.sig[str(d)] = np.linalg.lstsq(A * w[:, None], q.v.values * w, rcond=None)[0]
        # tau^2: squared error on seasons left out of the ridge, minus the target's own sampling noise
        E = []
        for s in use:
            a, b = R[R.season != s] if len(use) > 1 else R, R[(R.season == s) & (R.ros_n >= 10)]
            mu = _mu(self._rates(self._train(a)["ros"], b))
            E.append(pd.DataFrame({"mu": mu, "gp": b.gp.values, "n": b.ros_n.values, "isD": b.isD.values, "e": mu - b.ros_fp.values}))
        E = pd.concat(E)
        s2 = self._sigma(E.mu.values, E.isD.values) ** 2 / E.n.values
        A, w = self._tau_x(E.mu.values, E.gp.values), 1 / (.05 + s2)
        self.tau = np.linalg.lstsq(A * w[:, None], (E.e.values ** 2 - s2) * w, rcond=None)[0]

    @staticmethod
    def _tau_x(mu, gp):
        u = 10 / (np.asarray(gp) + 10)
        return np.column_stack([np.ones(len(u)), mu, u, u * mu])

    def _sigma(self, mu, isD):
        A = np.column_stack([np.ones(len(mu)), mu, np.asarray(mu) ** 2])
        return np.sqrt(np.maximum(.2, np.where(np.asarray(isD) == 1, A @ self.sig["1"], A @ self.sig["0"])))

    def _fit_games(self, sk, use):
        """Per position: how a game's fp / the player's mean moves with opponent, home ice and back-to-backs."""
        a = _team_games(sk)
        a["opp"] = _allowed(a, a.groupby("season").xga.mean())
        a["b2b"] = (_day(a.date) - a.groupby(["season", "t"]).date.shift(1).pipe(lambda x: pd.to_datetime(x).fillna(pd.Timestamp("2000-01-01"))).pipe(_day) == 1) * 1.
        d = sk[sk.season.isin(use)].assign(t0=lambda x: x.t.replace("ARI", "UTA"), o0=lambda x: x.o.replace("ARI", "UTA"))
        d = d.merge(a[["gid", "t", "b2b"]].rename(columns={"t": "t0"}), on=["gid", "t0"])
        d = d.merge(a[["gid", "t", "opp", "b2b"]].rename(columns={"t": "o0", "b2b": "ob2b"}), on=["gid", "o0"])
        g = d.groupby(["season", "p"]).fp
        n, tot = g.transform("size"), g.transform("sum")
        d = d.assign(mu=.8 * (tot - d.fp) / (n - 1).clip(lower=1) + .2 * d.isD.map({0: self.mean["0"]["fp"], 1: self.mean["1"]["fp"]}))[n >= 20]
        self.b2b_rate = float(d.b2b.mean())
        self.mult = {}
        for pos, q in d.groupby("isD"):
            m, w = q.mu.values, 1 / (.3 + q.mu.values)
            X = np.column_stack([m * q.opp, m * (q.h - .5), m * (q.b2b - self.b2b_rate), m * (q.ob2b - self.b2b_rate), m])
            b = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ q.fp.values)
            self.mult[str(pos)] = (b[:4] / b[4]).tolist()

    # ---- use ----
    def opponents(self, season, origin, data=None):
        """{team: xG allowed relative to the league, shrunk} from games before the origin (0.05 = 5% more than average)."""
        i = panel.SEASONS.index(season)
        sk, _, _, sh = data or panel.load(tuple(panel.SEASONS[max(0, i - 3):i + 1]))
        keep = panel.SEASONS[max(0, i - 1):i + 1]
        sk, sh = sk[sk.season.isin(keep) & (sk.date < origin)], sh[sh.season.isin(keep) & (sh.date < origin)]
        return self._opponents(enrich(sk, sh, self.xg), season)

    def _opponents(self, sk, season):
        a = _team_games(sk)
        lg, out = a.groupby("season").xga.mean(), {}
        for t, q in a.groupby("t"):
            w = np.where(q.season == season, 1., OPP_CARRY)
            out[t] = float((w * (q.xga / q.season.map(lg) - 1)).sum() / (w.sum() + OPP_K))
        return out

    def game_multiplier(self, opp, home, isD=0, b2b=0, opp_b2b=0):
        """One game's mean as a multiple of mu. opp: a team abbreviation (strength as of the last predict) or the number
        from `opponents`. Teams we know nothing about count as average."""
        s = self.opp.get(opp, 0.) if isinstance(opp, str) else opp
        b = self.mult[str(int(isD))]
        return 1 + b[0] * s + b[1] * (home - .5) + b[2] * (b2b - self.b2b_rate) + b[3] * (opp_b2b - self.b2b_rate)

    def predict(self, season, origin, data=None):
        """Everyone who played this season or last. Uses only games before the origin."""
        i = panel.SEASONS.index(season)
        S = panel.SEASONS[max(0, i - 3):i + 1]
        sk, _, _, sh = data or panel.load(tuple(S))
        sk, sh = sk[sk.season.isin(S) & (sk.date < origin)], sh[sh.season.isin(S) & (sh.date < origin)]
        sk = enrich(sk, sh, self.xg)
        self.opp = self._opponents(sk[sk.season.isin(S[-2:])], season)
        R = _States(sk).at(season, origin)
        ros, week = self._rates(self.f["ros"], R), self._rates(self.f["week"], R)
        last = sk.groupby("p")[["n", "t"]].last().reindex(R.p)
        out = pd.DataFrame({"n": last.n.values, "t": last.t.values, "isD": R.isD.values, "gp": R.gp.values,
                            "mu_ros": _mu(ros), "mu_week": _mu(week)}, index=pd.Index(R.p.values, name="p"))
        out["tau"] = np.sqrt(np.maximum(.06 ** 2, self._tau_x(out.mu_ros.values, out.gp.values) @ self.tau))
        out["sigma"] = self._sigma(out.mu_ros.values, out.isD.values)
        for j, c in enumerate(OUT):
            out[c] = np.maximum(0, ros[:, j])
        return out

    def save(self, path):
        enc = lambda o: o.tolist() if isinstance(o, (np.ndarray, np.generic)) else o
        d = {k: getattr(self, k) for k in ("trained", "xg", "usual", "mean", "f", "sig", "tau", "mult", "b2b_rate")}
        with open(f"{path}.tmp", "w") as h:
            json.dump(d, h, default=enc)
        os.replace(f"{path}.tmp", path)

    @classmethod
    def load(cls, path):
        m = cls()
        for k, v in json.load(open(path)).items():
            setattr(m, k, v)
        m.f = {n: {k: v if k == "cols" else np.array(v) for k, v in f.items()} for n, f in m.f.items()}
        m.opp = {}
        return m
