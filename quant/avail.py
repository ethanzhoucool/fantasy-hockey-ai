"""Will he play? P(a skater dresses for each of his team's coming games).

Two models, both logistic in the state on the morning of the origin and in the horizon h (1 = his team's next game):
  healthy  he played his team's last game
  absent   he has missed the last k >= 1 team games (injury, scratch, suspension, minors: the data can't tell which)
ESPN's status is not in the history, so `p_play` lays rules over these curves. ASSUMED below marks each one."""
import functools
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from quant import panel

HS = (1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 38, 50)
KNOTS = np.log([1, 2, 3, 5, 10, 20, 40])
FEAT = ["old", "young", "isD", "toi", "low", "miss_now", "miss_last", "new", "run"]

# ASSUMED: nothing below is measured (the history has no injury labels).
ASSUMED = {"dtd_p_miss_next": .5,   # a day-to-day player who hasn't missed a game yet sits the next one this often
           "dtd_max_k": 2,          # still day-to-day after more misses than this: closer to returning than k says, so use this k
           "ir_min_days": 7,        # NHL rule: injured reserve is at least 7 days from the injury
           "return_ramp": (.6, .8, .9),  # P(plays) in the 1st, 2nd, 3rd game on or after ESPN's return date, times the healthy rate
           "active_ramp": (.8, .9),      # a regular ESPN calls ACTIVE although he missed his last game(s): about to return
           "active_max_k": 10,  # ACTIVE after a longer absence says nothing: he is unsigned, scratched or mislabelled
           "suspension_games": 3}
REGULAR = (14, 18)                  # minutes a game that make a regular: forwards, defensemen
# MEASURED (2021-22 to 2024-25): fantasy points a game against his own later level, after missing 5+ games
# MEASURED (2022-23 to 2025-26): days off heal. A regular who missed 1-10 games is likelier to be back when his team has rested
# more than 3 days: log-odds +REST a day (up to 4) for its next game, half that for the one after, a third for the third.
# Held out by season it helped every time; for part-timers there was nothing.
REST, REST_FREE, REST_MAX, REST_MAX_K = .3, 3, 4, 10
RETURN_MULT, RETURN_MIN_MISSED, RETURN_GAMES = .93, 5, 3


def return_multiplier(missed, game_back):
    """Multiply mu by this in his 1st, 2nd, ... game back from an absence of `missed` team games."""
    return RETURN_MULT if missed >= RETURN_MIN_MISSED and 1 <= game_back <= RETURN_GAMES else 1.0

# Rough birth year from the NHL id: ids are handed out by draft class (undrafted players look a few years too young).
_ID = [8465000, 8467300, 8468500, 8469450, 8470600, 8471214, 8471675, 8473419, 8474141, 8474564, 8475166, 8475791, 8476453, 8476873, 8477492,
       8477934, 8478402, 8479318, 8480012, 8480839, 8481559, 8482116, 8482665, 8483431, 8484144, 8484801, 8485370, 8486100]
_BY = [1980.] + list(np.arange(2000, 2027) - 18.0)


def age_from_id(p, season):
    """Age on Oct 1, estimated from the id. Only for ids without a birth date."""
    return int(season[:4]) + .75 - (np.interp(p, _ID, _BY) + .3)


@functools.lru_cache(maxsize=1)
def births():
    """{NHL id (string): "YYYY-MM-DD"} from data/birth.json, empty if the file is missing."""
    f = f"{panel.DATA}/birth.json"
    if not os.path.exists(f):
        return {}
    with open(f) as h:
        return json.load(h)


def ages(ids, season, birth=None):
    """Age on Oct 1 from real birth dates (birth=None: data/birth.json; {}: none), else the estimate from the id."""
    birth = births() if birth is None else birth
    a = age_from_id(np.asarray(ids, float), season)
    for i, p in enumerate(ids):
        b = birth.get(str(int(p)))
        if b:
            a[i] = int(season[:4]) - int(b[:4]) + (10 - int(b[5:7]) - (int(b[8:10]) - 1) / 31) / 12
    return a


def last_season(sk, gm, season):
    """Per player: share of his last team's games he missed last season after his first appearance, his minutes, games."""
    i = panel.SEASONS.index(season)
    s = sk[sk.season == panel.SEASONS[i-1]] if i else sk.iloc[:0]
    if not len(s):
        return pd.DataFrame(columns=["miss", "toi", "gp"], dtype=float)
    n = pd.concat([gm.home[gm.season == panel.SEASONS[i-1]], gm.away[gm.season == panel.SEASONS[i-1]]]).value_counts()
    d = s.groupby("p").agg(gp=("gid", "size"), toi=("toi", "mean"), t=("t", "last"))
    d["miss"] = (1 - d.gp / d.t.map(n.to_dict()).astype(float)).clip(0, 1); d["toi"] /= 60
    return d


def states(sk, gm, season, origin=None, birth=None, every=1):
    """State before each team game i (or only at `origin`), one row per player and team game after his first appearance
    for that team. `y` holds the outcomes at HS (NaN = unknown: not played yet, or he had changed teams)."""
    s = sk[sk.season == season]
    g = gm[gm.season == season]
    long = pd.concat([g[["gid", "date", "home"]].rename(columns={"home": "t"}), g[["gid", "date", "away"]].rename(columns={"away": "t"})])
    long = long.sort_values(["t", "date", "gid"]); long["i"] = long.groupby("t").cumcount()
    ix = long.set_index(["gid", "t"]).i
    N = long.groupby("t").size(); dates = {t: d.values for t, d in long.groupby("t").date}
    s = s.assign(i=ix.reindex(pd.MultiIndex.from_arrays([s.gid, s.t])).values)
    ls = last_season(sk, gm, season)
    rows, Y = [], []
    for p, d in s.groupby("p", sort=False):
        t, i, toi = d.t.values, d.i.values.astype(int), d.toi.values / 60
        cut = np.r_[0, np.nonzero(t[1:] != t[:-1])[0] + 1, len(t)]
        for a, b in zip(cut[:-1], cut[1:]):
            T, ii = t[a], i[a:b]
            end = N[T] if b == len(t) else ii[-1] + 1     # after a trade the old team's games say nothing
            played = np.zeros(end, bool); played[ii] = True
            js = np.arange(ii[0] + 1, end + (origin is not None and b == len(t)))
            if origin is not None:
                j = int(np.searchsorted(dates[T], origin))
                js = js[js == j]
            elif every > 1:
                js = js[(js + p) % every == 0]
            if not len(js):
                continue
            c = np.searchsorted(ii, js)                    # games played for T before each state
            k = js - ii[c-1] - 1
            cs = np.r_[0, np.cumsum(toi)]
            hi = a + c; lo = np.maximum(hi - 10, 0)
            m10 = (cs[hi] - cs[lo]) / (hi - lo)
            gaps = np.r_[0, np.diff(ii) > 1]; lastgap = np.maximum.accumulate(np.where(gaps, np.arange(len(ii)), 0))
            run = c - lastgap[c-1]
            missed = (js - ii[0]) - c - k                  # missed since he joined, before the current absence
            Yj = np.full((len(js), len(HS)), np.nan)
            for q, h in enumerate(HS):
                f = js + h - 1; ok = f < end
                Yj[ok, q] = played[f[ok]]
            rows.append(np.c_[np.full(len(js), p), js, k, m10, hi, run, missed / (js - ii[0] + 10), np.full(len(js), d.isD.values[-1]),
                              np.full(len(js), list(N.index).index(T))])
            Y.append(Yj)
    cols = ["p", "i", "k", "toi10", "gp", "run_n", "miss_now", "isD", "t"]
    if not rows:
        return pd.DataFrame(columns=cols), np.zeros((0, len(HS)))
    X = pd.DataFrame(np.concatenate(rows), columns=cols)
    X["t"] = N.index.values[X.t.astype(int)]; X["p"] = X.p.astype(int); X["season"] = season
    X["date"] = origin or [dates[t][int(i)] for t, i in zip(X.t, X.i)]
    X["left"] = X.t.map(N).values - X.i
    X["age"] = ages(X.p.values, season, birth)
    L = ls.reindex(X.p)
    X["lgp"] = L.gp.fillna(0).values.astype(float) if len(ls) else np.nan   # NaN: we hold no earlier season
    X["miss_last"] = np.where(X.lgp > 0, L.miss.values.astype(float), np.nan)
    ltoi = np.where(X.lgp >= 20, L.toi.values.astype(float), X.toi10)
    w = np.minimum(X.gp, 10) / 10
    X["toi_m"] = w * X.toi10 + (1 - w) * ltoi
    return X, np.concatenate(Y)


def design(X):
    """Raw state columns -> model features (all roughly unit scale)."""
    f = pd.DataFrame(index=X.index)
    f["old"] = np.maximum(X.age - 30, 0) / 5
    f["young"] = np.maximum(24 - X.age, 0) / 3
    f["isD"] = X.isD.astype(float)
    z = X.toi_m - np.where(X.isD == 1, 19.5, 15.5)
    f["toi"] = np.clip(z, -8, 8) / 4
    f["low"] = np.clip(-z - 2, 0, 6) / 3
    f["miss_now"] = X.miss_now * 3
    f["miss_last"] = np.where(np.isfinite(X.miss_last.astype(float)), X.miss_last.astype(float) - .25, 0) * 2
    f["new"] = (X.lgp < 20).astype(float)
    f["run"] = np.log(np.minimum(X.run_n, 40)) - 2
    return f[FEAT].values.astype(float)


def _hb(h):
    l = np.log(np.asarray(h, float)); return np.c_[np.ones_like(l), l, l * l / 4]


def _kb(k):
    """Piecewise-linear in log k."""
    x = np.clip(np.log(np.maximum(np.asarray(k, float), 1)), 0, KNOTS[-1])
    return np.stack([np.interp(x, KNOTS, e) for e in np.eye(len(KNOTS))], 1)


def _cross(F, H):
    return (F[:, :, None] * H[:, None, :]).reshape(len(F), -1)


class Avail:
    def __init__(self, C=.3, birth=None):
        self.C, self.birth, self.coef = C, birth, {}

    @staticmethod
    def _x(F, k, h, absent):
        H = _hb(h)
        base = _kb(k) if absent else np.ones((len(F), 1))
        extra = F if not absent else np.c_[F, F[:, [FEAT.index("toi"), FEAT.index("low")]] * np.log(np.maximum(k, 1))[:, None] / 2]
        return _cross(np.c_[base, extra], H)

    def fit(self, seasons, sk, gm, every=3):
        P = [states(sk, gm, s, birth=self.birth, every=every) for s in seasons]
        X = pd.concat([a for a, _ in P], ignore_index=True); Y = np.concatenate([b for _, b in P])
        F = design(X); k = X.k.values
        for name, m in (("healthy", k == 0), ("absent", k > 0)):
            xs, ys = [], []
            for q, h in enumerate(HS):
                ok = m & np.isfinite(Y[:, q])
                if not ok.any():
                    continue
                xs.append(self._x(F[ok], k[ok], np.full(ok.sum(), h), name == "absent")); ys.append(Y[ok, q])
            r = LogisticRegression(C=self.C, max_iter=400, fit_intercept=False).fit(np.concatenate(xs), np.concatenate(ys))
            self.coef[name] = r.coef_[0]
        self.typ = {int(d): X[(X.isD == d) & (X.k == 0)][["age", "toi_m", "miss_now", "run_n"]].median().to_dict() for d in (0, 1)}
        return self

    def prob(self, X, h, k=None):
        """P(plays) for each state row at horizon h (scalar or one per row)."""
        k = X.k.values.astype(float) if k is None else np.broadcast_to(np.asarray(k, float), len(X))
        h = np.broadcast_to(np.asarray(h, float), len(X)); F = design(X); out = np.zeros(len(X))
        for name, m in (("healthy", k == 0), ("absent", k > 0)):
            if m.any():
                z = self._x(F[m], k[m], np.minimum(h[m], HS[-1]), name == "absent") @ self.coef[name]
                out[m] = 1 / (1 + np.exp(-z))
        return out

    def predict(self, sk, gm, season, origin, hs=range(1, 16)):
        """State and P(plays) for the next games of everyone who has appeared this season. Ignores ESPN's status."""
        X, _ = states(sk[sk.date < origin], gm, season, origin=origin, birth=self.birth)
        P = {f"h{h}": self.prob(X, h) for h in hs}
        return pd.concat([X.set_index("p"), pd.DataFrame(P, index=X.p)], axis=1)

    def _row(self, age, isD, toi, miss_now, miss_last, run, lgp=None):
        t = self.typ[int(isD)]; g = lambda v, d: d if v is None or v != v else v
        return pd.DataFrame([dict(age=g(age, t["age"]), isD=int(isD), toi_m=g(toi, t["toi_m"]), miss_now=g(miss_now, t["miss_now"]),
                                  miss_last=g(miss_last, np.nan), lgp=g(lgp, 60), run_n=g(run, t["run_n"]), k=0)])

    def p_play(self, status, missed_so_far, return_date, age, isD, toi, horizon_dates, last_played=None, miss_now=None, miss_last=None, run=None, lgp=None, rest=0):
        """P(plays) for each date in horizon_dates (his team's coming games, in order, the next one first).
        status: ESPN's label or None; missed_so_far: consecutive team games missed; return_date: "YYYY-MM-DD" or None;
        toi: minutes a game; rest: days from his team's last game to its next one; last_played: date of his last game (only used for the 7-day IR rule).
        MEASURED: the healthy and absent curves. ASSUMED: how a label picks a curve (see ASSUMED)."""
        n, k = len(horizon_dates), int(missed_so_far or 0)
        if not n:
            return np.zeros(0)
        A, st = ASSUMED, (status or "ACTIVE").upper()
        row = self._row(age, isD, toi, miss_now, miss_last, run, lgp)
        R = row.loc[row.index.repeat(n)]; h = np.arange(1, n + 1)
        healthy = self.prob(R, h, 0)

        def absent(k):
            p = self.prob(R, h, k)
            extra = REST*min(max(rest - REST_FREE, 0), REST_MAX)
            if not extra or k > REST_MAX_K or row.toi_m.iloc[0] < REGULAR[int(isD)]:
                return p
            z = np.log(p/(1 - p)) + np.where(h <= 3, extra/h, 0)
            return np.maximum(p, np.minimum(1/(1 + np.exp(-z)), healthy))

        def ramp(on, steps):
            return healthy * np.r_[0, steps, 1.0][np.minimum(np.cumsum(on), len(steps) + 1)]
        if return_date and (st != "ACTIVE" or return_date > horizon_dates[0]):     # ASSUMED ramp after ESPN's date
            return ramp(np.array([d >= return_date for d in horizon_dates]), A["return_ramp"])
        if st == "ACTIVE":
            if k == 0:
                return healthy
            back = row.toi_m.iloc[0] >= REGULAR[int(isD)] and k <= A["active_max_k"]
            return ramp(np.ones(n, bool), A["active_ramp"]) if back else absent(k)
        if st == "DAY_TO_DAY":                             # the measured curve for someone who has missed 1-2 games
            if k:
                return absent(min(k, A["dtd_max_k"]))
            out = (1 - A["dtd_p_miss_next"]) * healthy
            out[1:] += A["dtd_p_miss_next"] * self.prob(R.iloc[1:], h[1:] - 1, 1) if n > 1 else 0
            return out
        m = 1                                              # ASSUMED: OUT / IR surely miss the next game
        if st == "SUSPENSION":
            m = max(1, A["suspension_games"] - k)
        elif st == "INJURY_RESERVE" and last_played:
            free = (pd.Timestamp(last_played) + pd.Timedelta(days=A["ir_min_days"])).strftime("%Y-%m-%d")
            m = max(1, sum(d < free for d in horizon_dates))
        out = np.zeros(n)
        if m < n:
            q = np.arange(m, n)
            out[q] = healthy[q] if st == "SUSPENSION" else self.prob(R.iloc[q], h[q] - m, k + m)
        return out

    def save(self, path):
        json.dump({"C": self.C, "coef": {k: list(map(float, v)) for k, v in self.coef.items()}, "typ": {str(k): v for k, v in self.typ.items()},
                   "feat": FEAT, "hs": HS}, open(path, "w"))

    @classmethod
    def load(cls, path):
        d = json.load(open(path)); o = cls(d["C"])
        assert d["feat"] == FEAT and tuple(d["hs"]) == HS, "saved with a different model layout"
        o.coef = {k: np.array(v) for k, v in d["coef"].items()}; o.typ = {int(k): v for k, v in d["typ"].items()}
        return o


def spells(sk, gm, season):
    """Every absence between two games for the same team in one season: length in team games, and the players' games around it."""
    s, g = sk[sk.season == season], gm[gm.season == season]
    long = pd.concat([g[["gid", "date", "home"]].rename(columns={"home": "t"}), g[["gid", "date", "away"]].rename(columns={"away": "t"})]).sort_values(["t", "date", "gid"])
    long["i"] = long.groupby("t").cumcount()
    s = s.merge(long[["gid", "t", "i"]], on=["gid", "t"]).sort_values(["p", "date", "gid"])
    s["n"] = s.groupby("p").cumcount(); same = (s.p == s.p.shift()) & (s.t == s.t.shift())
    s["gap"] = np.where(same, s.i - s.i.shift() - 1, 0)
    return s
