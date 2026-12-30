"""Decisions for one team: adds, drops, streams and trades, valued through the lineup.

  b = Board.from_forecast(forecast, weeks)      # arrays: pregame value v and P(plays) q for every player and day
  plan_week(b, roster, pool, ...)               # beam search over the days left in the week -> Plan
  rank_moves(sim, league, state)                # every legal swap, screened exactly in expectation, best ones simulated
  value_trade(sim, league, give, get, ...)      # P(title), P(win), points for both sides, P(trade helps)
  daily(forecast, league, state)                # everything a morning needs

How a roster is valued. The lineup rule is a matroid, so its expected value on a day when players dress independently is exact:
sum over players of value x P(he dresses and fewer than the slots allow of the better ones do). `profile` computes that with
Poisson-binomial counts for thousands of roster-days at once. From it follow a newcomer's marginal points (0 when the slots
are full, the upgrade when he bumps someone, everything when a slot is empty) without re-solving the lineup.

After this week a roster spot is worth, week by week, the better of (a) what its player adds to the lineup and (b) what a
free agent rented for that week would add (`future`). Once given up a player is gone, so his worth is the best date to stop
holding him. That charges a dropped asset his rest-of-season cost NET of what the pool gives back, and credits a freed spot.

Weights: points of week w count omega[w] (1 each in the backtest; live, the change in P(title) + EPS_WIN x wins per point,
from the simulator, scaled so an average regular-season week is 1).
APPROXIMATE: availability independent across players within a day (same-team goalies too); future worth is additive over
players; free agents in later weeks are today's pool at today's forecasts."""
import datetime as dt
import json
import os
import sys
import time

import numpy as np
from scipy.special import ndtr

from quant import panel

F, D, G, OPEN = 0, 1, 2, 3                                               # OPEN: an empty roster spot, dropped for free
POS = {"F": F, "D": D, "G": G}
MIN_POS = (9, 5, 2)
CLAIMS, CLAIM_TOP = 1.3, 15     # rivals add 9 players a week in this league (measured); ASSUMED spread evenly over the best 15 free agents
RULES = {"max_per_day": 2, "reserve": 1, "floor": 2.05, "floor_g": 3.5, "max_loss": 10., "readd_days": 7}   # as the live service enforces
PARAMS = {"theta": 0.5,     # points every add must bring beyond the winner's-curse correction
          "kappa": 1.0,     # worth of a rented spot relative to holding one good free agent for the week
          "curse": 0.1,     # share of tau that is un-shrunk noise. Added players fell short by -.09 tau +- .28 (2023-24) and .28 +- .23 (2024-25),
                          # and the best of ~270 noisy picks is ~2.5 sd lucky, so about 0 to .1
          "spots": None,    # limit on spots rented at once. A limit of 10 scored a little lower in every test, so it is off
          "tie": .02,       # share of a player's points if held to the end that breaks ties between rental spots
          "wait": 0.,       # don't move today when waiting costs less than this many points; .1 scored a little lower, so it is off
          "half": 6.,       # weeks for a far week's weight to halve: of our league's bottom seven roster spots, half turn over in 6 weeks.
                            # Without it the playoff weights (10-13x) let a bench swap today hang on games in late March
          "width": 5, "branch": 6}
MAX_WEIGHT = 4.             # a playoff week counts at most this many normal weeks. The simulator says 10-13, but in backtests 11 cost 2.5 points a week in the
                            # regular season (+-2.0) and won nothing back; 4 cost nothing measurable (-.4 +- 1.5; playoff weeks +2.4 +- 4.7)
EPS_WIN = .02               # one regular-season win counts as this much P(title) besides what it does for seeding


# ---------------------------------------------------------------- players x days
class Board:
    def __init__(self, ids, pos, days, week, v, q, mu, tau, names=None):
        self.ids, self.pos, self.days, self.week = list(ids), np.asarray(pos), np.asarray(days), np.asarray(week)
        q = np.where(v < 0, 0., q)                                      # a goalie expected to lose points is benched
        self.v, self.q, self.mu, self.tau = np.maximum(v, 0.), q, np.asarray(mu, float), np.asarray(tau, float)
        self.ix = {i: k for k, i in enumerate(self.ids)}; self.names = names or {}
        self.raw = (self.v*self.q).sum(1)                               # points if he always started

    @classmethod
    def from_forecast(cls, fc, weeks):
        """weeks: [(matchup period, [ordinal dates])]. Only those days are kept."""
        days = [x for _, w in weeks for x in w]; at = {x: k for k, x in enumerate(days)}
        P = fc["players"]; ids = list(P); v, q = np.zeros((len(ids), len(days))), np.zeros((len(ids), len(days)))
        for k, i in enumerate(ids):
            p = P[i]; g = p["pos"] == "G"
            for x, a in zip(p["games"], p["avail"]):
                j = at.get(dt.date.fromisoformat(x[0]).toordinal())
                if j is not None:
                    v[k, j] = x[3] if g else p["mu"]*x[3]; q[k, j] = a*(x[4] if g else 1.)
        return cls(ids, [POS[P[i]["pos"]] for i in ids], days, [mp for mp, w in weeks for _ in w], v, q,
                   [P[i]["mu"] for i in ids], [P[i]["tau"] for i in ids], {i: P[i].get("n", i) for i in ids})


    def with_open(self, k):
        """The same board plus k empty roster spots, as players who never play."""
        z = np.zeros((k, len(self.days))); n = [f"open{i + 1}" for i in range(k)]; add = lambda x: np.r_[x, np.zeros(k)]
        return Board(self.ids + n, np.r_[self.pos, np.full(k, OPEN)], self.days, self.week, np.vstack([self.v, z]), np.vstack([self.q, z]), add(self.mu), add(self.tau), {**self.names, **{i: "an open spot" for i in n}})


# ---------------------------------------------------------------- expected lineup, exactly
class Profile:
    """For n roster-days: expected points, each player's P(starts), and what any newcomer would add."""
    def __init__(self, pos, v, q):
        pos, v, q = np.broadcast_arrays(pos, v, q); n, k = v.shape
        key = np.where(q > 0, v, -1.); o = np.argsort(-key, 1, kind="stable"); K = int((q > 0).sum(1).max()) if n and k else 0
        o = o[:, :K]; r = np.arange(n)[:, None]
        self.vs, qs, ps = np.where(q[r, o] > 0, v[r, o], 0.), q[r, o], pos[r, o]
        f, d, g = np.zeros((n, 11)), np.zeros((n, 7)), np.zeros((n, 3)); f[:, 0] = d[:, 0] = g[:, 0] = 1
        self.u = np.empty((n, K + 1, 3))                                # u[:, r, p]: P(a player at p behind the best r still gets a slot)
        for s in range(K + 1):
            self.u[:, s, F] = f[:, :9].sum(1) + f[:, 9]*d[:, :6].sum(1)
            self.u[:, s, D] = d[:, :5].sum(1) + d[:, 5]*f[:, :10].sum(1)
            self.u[:, s, G] = g[:, :2].sum(1)
            if s < K:
                for x, z in ((f, F), (d, D), (g, G)):
                    a = (qs[:, s]*(ps[:, s] == z))[:, None]
                    y = x*(1 - a); y[:, 1:] += x[:, :-1]*a; y[:, -1:] += x[:, -1:]*a; x[:] = y
        st = qs*np.take_along_axis(self.u[:, :K], np.minimum(ps, G)[:, :, None], 2)[:, :, 0]
        self.starts = np.zeros((n, k)); np.put_along_axis(self.starts, o, st, 1)
        self.value = (st*self.vs).sum(1)
        lo = np.concatenate([self.vs, np.zeros((n, 1))], 1); hi = np.concatenate([np.zeros((n, 1)), self.vs], 1)
        step = self.u*(hi - lo)[:, :, None]; step[:, 0] = 0
        c = np.cumsum(step[:, ::-1], 1)[:, ::-1]                        # c[:, r]: integral of u below the r-th best value
        self.below = np.concatenate([c[:, 1:], np.zeros((n, 1, 3))], 1); self.lo = lo

    def gain(self, pos, v, q):
        """Expected points added by one newcomer: pos (m,), v and q (n, m) -> (n, m). = integral of P(slot open) from 0 to v."""
        r = (self.vs[:, :, None] > v[:, None, :]).sum(1); i = np.arange(len(v))[:, None]
        return q*(self.below[i, r, pos] + self.u[i, r, pos]*(v - self.lo[i, r]))


def rows(b, rosters, days):
    """Profile of every roster (equal lengths; -1 = empty spot) on every day; reshape results to (rosters, days)."""
    R = np.asarray(rosters); V, Q = b.v[R][:, :, days], b.q[R][:, :, days]*(R >= 0)[:, :, None]
    k = R.shape[1]
    return Profile(np.repeat(b.pos[R], len(days), 0), V.transpose(0, 2, 1).reshape(-1, k), Q.transpose(0, 2, 1).reshape(-1, k))


def without(roster):
    """The roster with each player in turn left out: (k, k), -1 marking the hole."""
    R = np.repeat(np.asarray(roster)[None], len(roster), 0); np.fill_diagonal(R, -1)
    return R


# ---------------------------------------------------------------- what a spot is worth after this week
class Future:
    """t[i]: weighted points player i brings from `start` (day index) to the end, if we may switch to rentals any week.
    spots: about this many roster spots can be on rentals in any week, since every rental takes an add. The limit is a price on
    each week's rentals (the usual multiplier for a shared budget), so spots beyond it are worth about what their
    players bring. tie: a small share of what a player would bring if held to the end, to order players who are all rental spots."""
    def __init__(self, b, roster, pool, start, omega=None, kappa=1., top=5, spots=None, tie=0., half=None):
        days = np.arange(start, len(b.days)); self.t = np.zeros(len(b.ids)); self.s = np.zeros(len(b.ids)); self.rent = np.zeros(0); self.hold = {}; self.price = 0.; self.weeks = []
        if not len(days):
            return
        wk = b.week[days]; names = list(dict.fromkeys(wk)); W = (wk[:, None] == np.array(names)[None]).astype(float); size = W.sum(0)/7
        om = np.array([1. if omega is None else omega.get(w, 0.) for w in names])
        if half:                                                        # we will swap again long before a far week comes
            om = om*np.array([.5**((days[wk == w][0] - start)/7/half) for w in names])
        roster, pool = list(roster), np.asarray(pool, int)
        full = rows(b, [roster], days).value; less = rows(b, without(roster), days).value.reshape(len(roster), -1)
        own = (full[None] - less) @ W                                   # (players, weeks)
        worst = int(np.argmin(own @ om)); p = rows(b, [[r for k, r in enumerate(roster) if k != worst]], days)
        fa = p.gain(b.pos[pool], b.v[pool][:, days].T, b.q[pool][:, days].T).T @ W if len(pool) else np.zeros((0, len(names)))
        k = min(top, len(pool)); self.weeks = names
        self.rent = kappa*np.sort(fa, 0)[-k:].mean(0) if k else np.zeros(len(names))
        cum = lambda h, r: np.concatenate([np.zeros((len(h), 1)), np.cumsum((h - r)*om, 1)], 1)       # by the week he is given up
        r = self.rent
        if spots is not None and spots < len(roster):                   # one price per week, moved until about `spots` are rented in each
            lam = np.zeros(len(names)); keep = []; live = om > 0
            for it in range(120):
                m = np.argmax(cum(own, np.maximum(self.rent - lam, 0.)), 1); over = np.array([(m <= w).sum() for w in range(len(names))]) - spots
                lam = np.clip(lam + live*over*self.rent*.04/np.sqrt(1 + it/10), 0, self.rent); keep += [lam] if it >= 60 else []
            lam = np.mean(keep, 0); self.price = float((lam*om).sum()/max(om.sum(), 1e-9)); r = np.maximum(self.rent - lam, 0.)
        for ix, h in ((roster, own), (pool, fa)):
            c = cum(h, r); self.t[ix] = (r*om).sum() + c.max(1) + tie*(h @ om); m = np.argmax(c, 1)        # m: weeks he is held before the spot is rented out
            e = np.concatenate([np.zeros((len(ix), 1)), np.cumsum(h*om, 1)], 1)[np.arange(len(ix)), m]
            self.s[ix] = e/np.maximum(b.mu[ix], .5)                     # weighted starts while held: d(worth)/d(talent)
        self.hold = dict(zip(roster, own @ om))


# ---------------------------------------------------------------- legality
def droppable(b, roster, r, protected=(), today=None):
    """Indices we may drop: under the core floor, not protected."""
    return [i for i in roster if i not in protected and b.mu[i] < (r["floor_g"] if b.pos[i] == G else r["floor"])]


def legal_shape(b, roster):
    c = np.bincount(b.pos[list(roster)], minlength=4)[:3]
    return all(c >= MIN_POS)


# ---------------------------------------------------------------- the week
class Plan:
    def __init__(self, value, moves, hold, wait, stay):
        self.value, self.moves, self.hold, self.wait, self.stay = value, moves, hold, wait, stay

    @property
    def today(self):
        return [(d, a) for x, d, a in self.moves if x == 0]


def prefilter(b, roster, pool, T, n, each=5):
    """Free agents worth searching: best over every span of days left (added on day a, useful through day z), future included."""
    pool = np.asarray(pool, int)
    if len(pool) <= 30:
        return pool
    p = rows(b, [roster], np.arange(n)); g = p.gain(b.pos[pool], b.v[pool][:, :n].T, b.q[pool][:, :n].T)
    c = np.concatenate([np.zeros((1, len(pool))), np.cumsum(g, 0)]); keep = set()
    for a in range(n):
        for z in range(a + 1, n + 1):
            keep.update(np.argsort(-(c[z] - c[a] + T[pool]))[:each])
    keep.update(np.argsort(-T[pool])[:each])
    return pool[sorted(keep)]


def plan_week(b, roster, pool, n, adds, T, omega=1., rules=RULES, params=PARAMS, protected=(), fresh=(), price=0., exact=False, locked=(), lose=None):
    """Best sequence of swaps over day indices 0..n-1 (today = 0), each made before that day's games.
    price: points charged per add, so only moves worth more than that enter the plan. adds: left this week; the reserve one only opens on the last day. T: worth of each player after the week (Future.t).
    fresh: players added earlier who haven't had a game for us yet (can't be dropped). locked: can't be dropped today.
    lose: per player, points lost if a rival claims him first; a move on day d is charged that x P(claimed within d days). exact=True never prunes (tests).
    Beam search: states are kept per (adds used, moved today or not), so waiting is never crowded out by acting early."""
    roster = tuple(sorted(roster)); prot, locked = set(protected), set(locked); raw = b.raw
    cand = np.asarray(pool, int) if exact else prefilter(b, roster, pool, T, n)
    memo = {}; risk = None if lose is None else [lose[cand]*(1 - (1 - CLAIMS/CLAIM_TOP)**d) for d in range(n)]

    def look(R, d):
        """Value of days d.. for R, day d alone, and the gain matrix (droppable x candidates) over days d..n-1."""
        if (R, d) not in memo:
            days = np.arange(d, n); full = rows(b, [R], days).value*omega
            dr = [i for i in droppable(b, R, rules, prot) if d or i not in locked]
            M = None
            if len(dr) and len(cand):
                W = np.array([[-1 if r == i else r for r in R] for i in dr]); p = rows(b, W, days)
                k = np.tile(days, len(dr))
                g = p.gain(b.pos[cand], b.v[cand][:, k].T, b.q[cand][:, k].T).reshape(len(dr), len(days), -1).sum(1)*omega
                M = p.value.reshape(len(dr), -1).sum(1)[:, None]*omega - full.sum() + g + T[cand][None] - T[dr][:, None] - price
                cnt = np.bincount(b.pos[list(R)], minlength=4)
                bad = np.isin(cand, R)[None] | ((cnt[b.pos[dr]] <= np.array((*MIN_POS, -1))[b.pos[dr]])[:, None] & (b.pos[dr][:, None] != b.pos[cand][None]))
                if rules.get("forbid") is not None:
                    bad = bad | rules["forbid"][np.ix_(dr, cand)]
                if rules["max_loss"] is not None:
                    bad = bad | (raw[dr][:, None] - raw[cand][None] > rules["max_loss"])
                M = np.where(bad, -np.inf, M)
            memo[R, d] = (full.sum(), full[0], dr, M)
        return memo[R, d]

    # state: (score = banked + rest of week + T, banked, roster, moves, gone, waiting = {added player: first game day})
    T0 = lambda R: float(T[list(R)].sum())
    s0 = look(roster, 0)[0] + T0(roster); game = b.q > 0
    first = lambda i, d: next((x for x in range(d, n) if game[i, x]), n)
    beam = [(s0, 0., roster, (), frozenset(), {i: first(i, 0) for i in fresh})]
    for d in range(n):
        cap = adds if d == n - 1 else adds - rules["reserve"]
        layer, seen = list(beam), {}
        for _ in range(rules["max_per_day"]):
            new = []
            for s, bank, R, mv, gone, wait in layer:
                if len(mv) >= cap:
                    continue
                _, _, dr, M = look(R, d)
                if M is None:
                    continue
                m = (M - risk[d]).ravel() if d and lose is not None else M.ravel()
                o = np.nonzero(m > -np.inf)[0] if exact else np.argsort(-m)[:params["branch"]*3]
                k = 0
                for z in o:
                    i, j = dr[z // len(cand)], int(cand[z % len(cand)])
                    if m[z] == -np.inf or (not exact and k >= params["branch"]):
                        break
                    if j in gone or (i in wait and wait[i] >= d):       # no re-adding; a new man plays before he goes
                        continue
                    k += 1
                    R2 = tuple(sorted([r for r in R if r != i] + [j]))
                    new.append((s + m[z], bank, R2, mv + ((d, i, j),), gone | {i}, {**{a: c for a, c in wait.items() if a != i}, j: first(j, d)}))
            layer = _prune(new, 10**9 if exact else params["width"], exact)
            beam = beam + layer
        beam = _prune(beam, 10**9 if exact else params["width"], exact)
        beam = [(s, bank + look(R, d)[1], R, mv, gone, wait) for s, bank, R, mv, gone, wait in beam]
    best = max(beam, key=lambda x: x[0]); still = max((x for x in beam if not x[3] or x[3][0][0] > 0), key=lambda x: x[0])
    return Plan(best[0], best[3], s0, still[0], still[3])


def _prune(L, width, exact=False):
    best = {}
    for x in L:                                                         # same roster, same adds used, same restrictions: keep the better
        k = (len(x[3]), bool(x[3]) and x[3][0][0] == 0, x[2], x[4]) + ((tuple(sorted(x[5].items())),) if exact else ())
        if k not in best or x[0] > best[k][0]:
            best[k] = x
    out, n = [], {}
    for x in sorted(best.values(), key=lambda x: -x[0]):
        k = (len(x[3]), bool(x[3]) and x[3][0][0] == 0)
        if n.get(k, 0) < width:
            n[k] = n.get(k, 0) + 1; out.append(x)
    return out


# ---------------------------------------------------------------- winner's curse
def optimism(gain, sd, curse=1., draws=400, seed=0):
    """How much the best of these noisy gains overstates itself: redraw the noise around the estimates, pick the best again,
    and average (its estimate - what it was redrawn from). Grows with the number of close rivals and with sd (from tau);
    it is 0 for one candidate. `curse` = the share of sd that is un-shrunk noise, measured in the backtest."""
    ok = np.isfinite(gain); g, s = np.asarray(gain, float)[ok], curse*np.asarray(sd, float)[ok]
    if len(g) < 2 or not s.any():
        return 0.
    k = np.argsort(-(g + 3*s))[:200]; g, s = g[k], s[k]
    e = np.random.default_rng(seed).standard_normal((draws, len(g)))*s; w = np.argmax(g + e, 1)
    return float(e[np.arange(draws), w].mean())


def pairs(b, roster, pool, n, T, rules=RULES, protected=(), omega=1., S=None):
    """Every legal one-for-one swap made now and held to the end of the week, future included.
    -> drops, pool, gain (drops x pool), sd of the gain from both players' tau: a talent error
    counts in every start he makes this week and (S = Future.s) for as long as we would hold him."""
    pool = np.asarray(pool, int); days = np.arange(n); dr = droppable(b, roster, rules, protected); R = tuple(roster)
    base = rows(b, [R], days); full = base.value.sum()*omega; st = dict(zip(R, base.starts.sum(0)))
    if not len(dr) or not len(pool):
        return dr, pool, np.zeros((len(dr), len(pool))), np.zeros((len(dr), len(pool)))
    p = rows(b, np.array([[-1 if r == i else r for r in R] for i in dr]), days); k = np.tile(days, len(dr))
    v, q = b.v[pool][:, k].T, b.q[pool][:, k].T; g = p.gain(b.pos[pool], v, q).reshape(len(dr), n, -1).sum(1)*omega
    M = p.value.reshape(len(dr), -1).sum(1)[:, None]*omega - full + g + T[pool][None] - T[dr][:, None]
    cnt = np.bincount(b.pos[list(R)], minlength=4)
    bad = (cnt[b.pos[dr]] <= np.array((*MIN_POS, -1))[b.pos[dr]])[:, None] & (b.pos[dr][:, None] != b.pos[pool][None])
    if rules.get("forbid") is not None:
        bad = bad | rules["forbid"][np.ix_(dr, pool)]
    if rules["max_loss"] is not None:
        bad = bad | (b.raw[dr][:, None] - b.raw[pool][None] > rules["max_loss"])
    share = np.divide(g, omega*(v*q).reshape(len(dr), n, -1).sum(1), out=np.zeros_like(g), where=g > 0).clip(0, 1)
    S = np.zeros(len(b.ids)) if S is None else S
    sj = b.tau[pool]*(omega*share*b.q[pool][:, :n].sum(1) + S[pool]); si = b.tau[dr]*(omega*np.array([st[i] for i in dr]) + S[dr])
    return dr, pool, np.where(bad, -np.inf, M), np.sqrt(sj**2 + si[:, None]**2)


def _future(b, roster, pool, n, omega, params):
    return Future(b, roster, pool, n, omega, params["kappa"], spots=params["spots"], tie=params["tie"], half=params.get("half"))


def decide(b, roster, pool, n, adds, omega=None, rules=RULES, params=PARAMS, protected=(), fresh=(), future=None, locked=()):
    """Today's moves. Every add is charged theta plus the winner's-curse correction inside the search, so a plan holds only moves
    that clear both. Delayed adds are charged the chance that a rival takes the man first. A move dated today is still left for
    later if that costs less than params["wait"] points: `regret` = the plan against the best plan that starts tomorrow or later,
    games missed and claims included. On his last useful day waiting costs the whole gain, so he is added then."""
    fut = future or _future(b, roster, pool, n, omega, params); om = 1. if omega is None else omega.get(b.week[0], 0.); pool = np.asarray(pool, int)
    dr, _, g, s = pairs(b, roster, pool, n, fut.t, rules, set(protected) | set(locked), om, fut.s); opt = 0.; best = np.full(len(pool), -np.inf)
    if g.size:
        j = np.argmax(np.where(np.isfinite(g), g, -1e9), 0); c = np.arange(g.shape[1]); best = g[j, c]; opt = optimism(best, s[j, c], params["curse"])   # each free agent with his best drop
    price = params["theta"] + opt; lose = np.zeros(len(b.ids))
    if params["wait"] > 0 and len(pool) > 1:                            # a rival takes one of the best free agents: we fall back on the next one
        o = np.argsort(-best); k = set(pool[np.argsort(-b.raw[pool])[:CLAIM_TOP]])
        for x, y in zip(o, o[1:]):
            if pool[x] in k: lose[pool[x]] = max(0., best[x] - max(best[y], 0.))
    go = lambda R, P, a, fr: plan_week(b, R, P, n, a, fut.t, om, rules, params, protected, fr, price, locked=locked, lose=lose)
    pl = go(roster, pool, adds, fresh); act, moves, regret = pl.today, pl.moves, pl.value - pl.wait
    if act and params["wait"] > 0:
        if regret < params["wait"]:
            act, moves = [], pl.stay
        elif len(act) > 1:                                              # perhaps only one of them can't wait
            for i, j in act:
                R = [r for r in roster if r != i] + [j]; q = go(R, pool[pool != j], adds - 1, tuple(fresh) + (() if b.q[j, 0] > 0 else (j,)))
                if pl.value - (q.wait - price) < params["wait"]:
                    act, moves = [(i, j)], ((0, i, j), *q.stay); break
    return {"plan": pl, "future": fut, "optimism": opt, "gain": pl.value - pl.hold, "regret": regret, "act": act, "moves": moves}


# ---------------------------------------------------------------- live: the simulator on top
LEFT_OUT = ("OUT", "INJURY_RESERVE", "SUSPENSION")


def _reg(league):
    return (league.get("schedSettings") or {}).get("matchupPeriodCount", 23)


def active(sim, team, ids=None):
    """The players of a roster who take one of the 22 spots (everyone but the one on IR)."""
    ids = [str(i) for i in (sim.rosters[team] if ids is None else ids)]; x = sim.on_ir(team, ids)
    return [i for i in ids if i != x]


def leverage(sim, team, step=8., eps=EPS_WIN):
    """What one more point in each undecided matchup is worth to `team`: {mp: (P(title), regular-season wins)} per point, from
    shifting its simulated scores by +-step (same draws), and omega = P(title) + eps x wins, scaled to average 1 over the
    regular season and capped at MAX_WEIGHT for a playoff week."""
    S = sim._scores(sim.filled()); k = sim.teams.index(team); reg = _reg(sim.lg); out = {}
    for mp in sorted({m for m, _ in S}):
        r = [sim._season({**S, (mp, team): S[mp, team] + x})[0] for x in (step, -step)]
        out[mp] = tuple(float((r[0][q][k].mean() - r[1][q][k].mean())/(2*step)) for q in ("title", "wins"))
    now = min(out); W = [m for m in out if now < m <= reg and out[m][1] > 1e-6]     # weeks with an opponent; a bye earns nothing
    if W:                                                               # single weeks differ by less than the noise: pool P(title) over them
        t = float(np.mean([out[m][0] for m in W])); out.update({m: (t, out[m][1]) for m in W})
    raw = {m: max(t, 0.) + eps*max(w, 0.) for m, (t, w) in out.items()}
    mean = lambda x: float(np.mean(x)) if x else 0.                     # playoff weeks weigh 10-13 times a normal week, so a last regular-season
    unit = max(mean([v for m, v in raw.items() if m <= reg]), mean([v for m, v in raw.items() if m > reg])/12) or 1.   # week that is already decided can't set the scale
    return out, {m: min(v/unit, MAX_WEIGHT) if m > reg else v/unit for m, v in raw.items()}


class State:
    """Our team this morning: board, roster, free agents, adds left, weights."""
    def __init__(self, sim, league, state=None):
        s = dict(state or {}); self.sim, self.lg = sim, league; self.team = int(s.get("team", league["teamId"])); self.rules = {**RULES, **s.get("rules", {})}
        mps = [int(m) for m in league["matchupPeriods"] if sim.left(int(m))]; self.mp = min(mps); reg = _reg(league)
        if self.mp > reg: self.rules["reserve"] = 0
        self.b = b = Board.from_forecast(sim.fc, [(m, sim.left(m)) for m in sorted(mps)]); self.n = len(sim.left(self.mp))
        self.lever, self.omega = s.get("leverage") or leverage(sim, self.team)
        self.roster = [b.ix[i] for i in active(sim, self.team) if i in b.ix]
        self.missing = [i for i in active(sim, self.team) if i not in b.ix]; k = max(0, 22 - len(active(sim, self.team)))
        self.spots = k
        if k and s.get("fill", True):                                   # empty spots: "dropping" one is free
            self.b = b = b.with_open(k); self.roster += [b.ix[f"open{i + 1}"] for i in range(k)]
        if s.get("forbidden"):                                          # {drop: [adds]} the live service would refuse
            self.rules["forbid"] = no = np.zeros((len(b.ids), len(b.ids)), bool)
            for i, js in s["forbidden"].items():
                if str(i) in b.ix: no[b.ix[str(i)], [b.ix[str(j)] for j in js if str(j) in b.ix]] = True
        self.locked = {b.ix[i] for i in s.get("locked", ()) if i in b.ix}
        for i in self.locked:                                           # his game is under way: he keeps his slot, and nothing we do today changes it
            if b.q[i, 0] > 0: b.v[i, 0], b.q[i, 0] = (99., 1.) if b.q[i, 0] >= .5 else (0., 0.)
        own = {i for r in sim.rosters.values() for i in r}; stop = {str(i) for i in s.get("blocked", ())}
        self.pool = np.array([b.ix[str(p["id"])] for p in league["available"] if str(p["id"]) in b.ix and str(p["id"]) not in own | stop
                              and p["status"] == "FREEAGENT" and p["inj"] not in LEFT_OUT], int)
        first = {x: k + 1 for k, x in enumerate(range(sim.sp1, sim.sp1 + 400))}; w = [first[x] for x in sim.week(self.mp)]
        used = sum(i["type"] == "ADD" and i["toTeamId"] == self.team for x in league["tx"] if x["sp"] in w for i in x["items"] or [])
        self.adds = int(s.get("adds_left", league.get("add_limit", 7) - league.get("adds_used", used))); ids = lambda k: tuple(b.ix[str(i)] for i in s.get(k, ()) if str(i) in b.ix)
        self.protected, self.fresh = ids("protected") + tuple(b.ix[str(i)] for i in league.get("in_trades", ()) if str(i) in b.ix), ids("fresh"); self.future = _future(b, self.roster, self.pool, self.n, self.omega, PARAMS)
        self.title = {m: v[0] for m, v in self.lever.items()}; self.title_future = _future(b, self.roster, self.pool, self.n, self.title, {**PARAMS, "tie": 0.})


def stash(league, forecast, team):
    """An OUT or INJURY_RESERVE player of ours can sit in an empty IR slot, which opens a roster spot; day-to-day players can't.
    -> (the league with the best such player moved there, [{"type": "ir_stash", ...}])"""
    team = str(team); key = next(k for k in league["rosters"] if str(k) == team); R = league["rosters"][key]; L = {str(x) for x in league.get("locked") or ()}
    c = [p for p in R if p["inj"] in ("OUT", "INJURY_RESERVE") and str(p["id"]) not in L and str(p.get("proTeam")) not in L]
    if not c or any(p["slot"] == 8 for p in R): return league, []
    x = max(c, key=lambda p: forecast["players"].get(str(p["id"]), {}).get("mu", 0.))
    return {**league, "rosters": {**league["rosters"], key: [{**p, "slot": 8} if p is x else p for p in R]}}, [{"type": "ir_stash", "player": str(x["id"]), "player_n": x["name"], "inj": x["inj"],
            "why": f"{x['name']} is {x['inj']}: move him to the empty IR slot, which opens a roster spot"}]


def healthy_on_ir(league, team):
    """ESPN may refuse adds while a healthy player sits in the IR slot. The GM decides who makes room for him."""
    R = next(r for k, r in league["rosters"].items() if str(k) == str(team))
    return [{"type": "ir_return", "player": str(p["id"]), "player_n": p["name"], "inj": p["inj"], "why": f"{p['name']} is {p['inj'] or 'ACTIVE'} but sits in the IR slot: "
             "activate him (and drop someone if the roster is full), or ESPN may refuse adds"} for p in R if p["slot"] == 8 and p["inj"] not in LEFT_OUT]


def with_locked(fc, league):
    """league["locked"]: NHL pro team ids or player ids whose game today has started -> (forecast without today's games for the free
    agents among them, all locked player ids). league["late"]: the day's first game has started, so no free agent can play for us today. Our own locked players keep their game in the simulator: it still counts for us."""
    L = {str(x) for x in league.get("locked") or ()}; own = [p for r in league["rosters"].values() for p in r]; free = league["available"]
    hit = lambda p: str(p["id"]) in L or str(p.get("proTeam")) in L; ids = {str(p["id"]) for p in own + free if hit(p)}
    if not ids and not league.get("late"): return fc, ids
    P = dict(fc["players"]); gone = {str(p["id"]) for p in free}
    for i in (gone if league.get("late") else gone & ids) & set(P):
        P[i] = {**P[i], "avail": [0. if g[0] == fc["date"] else a for g, a in zip(P[i]["games"], P[i]["avail"])]}
    return {**fc, "players": P}, ids


def full_roster(sim, team, now, base=None):
    """`now` (active players) plus whoever is on the team's IR and those without a forecast, who still hold a spot. At most 22 + 1."""
    old = sim.rosters[team] if base is None else base; act = active(sim, team, old)
    r = list(now) + [i for i in old if i not in now and (i not in act or i not in sim.pl)]
    k = len(active(sim, team, r)); assert len(set(r)) == len(r) and k <= 22, f"team {team}: {k} active players"
    return r


def rank_moves(sim, league, state=None, top=15, params=PARAMS):
    """Every legal single swap: exact expected lineup gain this week + future worth, best drop for each free agent, corrected
    for the winner's curse; the best `top` are then simulated with common random numbers. Points are weighted (omega);
    See `_record` for the two P(title) numbers."""
    s = state if isinstance(state, State) else State(sim, league, state); b = s.b; om = s.omega[s.mp]
    dr, pool, M, sd = pairs(b, s.roster, s.pool, s.n, s.future.t, s.rules, set(s.protected) | s.locked, om, s.future.s)
    if not len(dr): return []
    j = np.argmax(np.where(np.isfinite(M), M, -1e9), 0); c = np.arange(len(pool)); g, e = M[j, c], sd[j, c]; opt = optimism(g, e, params["curse"])
    out = []
    for z in np.argsort(-g)[:top]:
        if not np.isfinite(g[z]): break
        x = _record(s, sim, dr[j[z]], int(pool[z]), s.roster, params)
        x.update(gain=float(g[z]), sd=float(e[z]), gain_shrunk=float(g[z] - opt), clears=bool(g[z] - opt > params["theta"])); out.append(x)
    return out


def _record(s, sim, i, a, roster, params):
    """Swap i -> a on `roster`. Points this week are exact. Two values for P(title), which answer different questions:
      d_title_as_planned  he is kept only while he beats a rental, and so is the man he replaces (what the decision uses)
      d_title_if_held     he and the man he replaces are both held to the end of the season (simulated, paired draws)
    Filling an open spot has no paired simulation (the simulator fills it by itself), so its season numbers are exact expected
    points against leaving the spot empty, times the P(title) value of a point, without a standard error."""
    b = s.b; new = [x for x in roster if x != i] + [a]; days = np.arange(len(b.days)); ids = lambda R: [b.ids[x] for x in R if b.pos[x] != OPEN]; free = b.pos[i] == OPEN
    d = rows(b, [new], days).value - rows(b, [roster], days).value; wk = float(d[:s.n].sum()); T = s.title_future.t
    x = {"type": "add" if free else "swap", "add": b.ids[a], "add_n": b.names[b.ids[a]], "drop": None if free else b.ids[i], "drop_n": b.names[b.ids[i]], "pos": "FDG"[b.pos[a]], "points_week": wk,
         "d_title_as_planned": float(s.title[s.mp]*wk + T[a] - T[i])}
    if free or any(b.pos[k] == OPEN for k in roster):
        t = float(sum(d[k]*s.title.get(b.week[k], 0.) for k in days)); x.update(points_season=float(d.sum()), points_season_se=None, d_win_week=None, d_win_week_se=None, d_title_if_held=t, d_title_if_held_se=None)
    else:
        r = sim.compare({s.team: full_roster(sim, s.team, ids(roster))}, {s.team: full_roster(sim, s.team, ids(new))}, s.team)
        x.update(points_season=r["points_season"]["change"], points_season_se=r["points_season"]["se"], d_win_week=r["p_win_week"]["change"], d_win_week_se=r["p_win_week"]["se"],
                 d_title_if_held=r["p_title"]["change"], d_title_if_held_se=r["p_title"]["se"])
    if b.pos[a] == G:                                                   # simulated fp, so the skew of bad nights is real
        day, _, _, fp = sim._draw(b.ids[a])
        x["starts"] = [{"date": g[0], "opp": g[1], "p_start": g[4], "mean": g[3], "p_negative": float((fp[k] < 0).mean())} for k, g in enumerate(sim.pl[b.ids[a]]["games"]) if day[k] < sim.today + s.n]
    return x


def _season_value(b, R, pool, w, spare=2):
    """Points per matchup period of a roster whose `spare` weakest spots may be rented out, and expected starts (per player-week)."""
    days = np.arange(len(b.days)); f = Future(b, R, pool, 0); p = rows(b, [R], days); W = (b.week[:, None] == np.array(w)[None]).astype(float)
    own = (p.value[None] - rows(b, without(R), days).value.reshape(len(R), -1)) @ W; V = p.value @ W; low = np.argsort(own.sum(1))[:spare]
    use = f.rent[None] > own[low]; V = V + np.where(use, f.rent[None] - own[low], 0).sum(0)
    mult = np.where(b.pos[R] == G, 1., np.divide(b.v[R].T, np.maximum(b.mu[R], .1))[:, :].copy()).T
    st = (p.starts.T*mult) @ W                                          # points per unit of talent error
    for k, i in enumerate(low): st[i] = np.where(use[k], 0, st[i])
    return V, st


def value_trade(sim, league, give, get, drops=(), adds=(), partner=None, state=None):
    """give / get / drops / adds: espn ids, ours. Empty spots are filled with the free agent worth most to that lineup, a partner
    over the limit drops his weakest. P(helps): talent errors of everyone whose starts change (tau) make the change normal."""
    s = state if isinstance(state, State) else State(sim, league, state); b, us = s.b, s.team; S = lambda x: [str(i) for i in x]
    give, get, drops, adds = map(S, (give, get, drops, adds)); partner = partner or next(t for t, r in sim.rosters.items() if get and get[0] in r)
    w = list(dict.fromkeys(b.week)); reg = _reg(league); taken = set(adds); new, res, kept = {}, {}, {}
    act = lambda t: [i for i in active(sim, t) if i in b.ix]
    for t, out, inn in ((us, give + drops, get + adds), (partner, get, give)):
        kept[t] = [i for i in sim.rosters[t] if i not in out] + inn; use = active(sim, t, kept[t]); R = [i for i in use if i in b.ix]; size = 22 - (len(use) - len(R))
        cnt = lambda: np.bincount([b.pos[b.ix[i]] for i in R], minlength=4)[:3]; low = np.array(MIN_POS)
        while len(R) > size:                                            # the man worth least to this lineup, never one just acquired or needed for 9 F, 5 D, 2 G
            h = Future(b, [b.ix[i] for i in R], s.pool, 0, s.omega).hold; spare = cnt() > low
            c = [i for i in R if i not in inn and spare[b.pos[b.ix[i]]]] or [i for i in R if i not in inn]; R.remove(min(c, key=lambda i: h[b.ix[i]]))
        while len(R) < size:
            pool = np.array([j for j in s.pool if b.ids[j] not in taken]); short = low - cnt()
            if (short > 0).any(): pool = np.array([j for j in pool if short[b.pos[j]] > 0])           # positions below the minimum come first
            R.append(b.ids[pool[np.argmax(_future(b, [b.ix[i] for i in R], pool, 0, s.omega, PARAMS).t[pool])]]); taken.add(R[-1])
        if (cnt() < low).any(): raise ValueError(f"team {t} would have {cnt().tolist()} F, D, G; needs {MIN_POS}")
        new[t] = R
    full = {t: full_roster(sim, t, r, kept[t]) for t, r in new.items()}
    for t in (us, partner):
        r = sim.compare(None, full, t); A, a = _season_value(b, [b.ix[i] for i in act(t)], s.pool, w); B, c = _season_value(b, [b.ix[i] for i in new[t]], s.pool, w)
        ds = {b.ix[i]: -a[k] for k, i in enumerate(act(t))}
        for k, i in enumerate(new[t]): ds[b.ix[i]] = ds.get(b.ix[i], 0) + c[k]
        om = np.array([s.omega[m] for m in w]) if t == us else np.ones(len(w)); po = np.array(w) > reg; d = B - A
        sd = lambda q: float(np.sqrt(sum((b.tau[i]*(x*q).sum())**2 for i, x in ds.items()))); one = np.ones(len(w))
        res["us" if t == us else "partner"] = {**{k: (r[k]["change"], r[k]["se"]) for k in ("p_title", "p_win_week", "p_playoffs", "wins")}, "reg_points": float(d[~po].sum()), "playoff_points": float(d[po].sum()),
            "points_sd": sd(one), "p_helps_points": float(ndtr(d.sum()/max(sd(one), 1e-9))), "p_helps": float(ndtr((d*om).sum()/max(sd(om), 1e-9))), "roster_changes": sorted(set(new[t]) ^ set(act(t)))}
    for x in res.values():                                              # tau-based sign and simulated sign can differ: then neither is to be trusted alone
        c, e = x["p_title"]; x["disagree"] = bool((x["p_helps"] > .5) != (c > 0)); x["title_within_noise"] = bool(abs(c) < 2*e)
        if x["disagree"]: x["flag"] = f"P(helps) {x['p_helps']:.0%} but dP(title) {c:+.2%} +- {e:.2%}: the two disagree" + (", and the title change is within its noise" if x["title_within_noise"] else "")
    return res


def _why(x, s):
    g = f"{x['points_week']:+.1f} points this week, {x['points_season']:+.1f} over the season if held; P(title) {x['d_title_as_planned']:+.2%} as planned, {x['d_title_if_held']:+.2%} if held all season"
    bar = f"gain {x['gain_shrunk']:.1f} after correction, bar {PARAMS['theta']:g}"
    return f"{x['add_n']} for {x['drop_n']}: {g}; {bar}" + (f"; can wait until {x['wait_until']}" if x.get("wait_until") else "")


def daily(forecast, league, state=None, n=2000, top=10, width=20, branch=12):
    """The morning run: today's moves, the plan for the rest of the week and the best single swaps. Plain types only.
    A player who is out goes to an empty IR slot first, and the open spot that leaves is filled without a drop.
    state["fill"] False: only swaps, on the roster as it stands."""
    from quant.sim import Sim
    t = time.time(); league = {**league, "schedSettings": {"matchupPeriodCount": _reg(league)}}; state = dict(state or {})
    moved, ir = stash(league, forecast, state.get("team", league["teamId"])); ir += healthy_on_ir(league, state.get("team", league["teamId"])); league = moved if state.get("fill", True) else league; forecast, locked = with_locked(forecast, league); state["locked"] = locked
    sim = Sim(forecast, league, n=n); s = State(sim, league, state); b = s.b; par = {**PARAMS, "width": width, "branch": branch}
    d = decide(b, s.roster, s.pool, s.n, s.adds, s.omega, s.rules, par, s.protected, s.fresh, s.future, s.locked); nm = lambda i: b.names[b.ids[i]]; day = lambda x: dt.date.fromordinal(int(b.days[x])).isoformat()
    pid = lambda i: None if b.pos[i] == OPEN else b.ids[i]
    alt = rank_moves(sim, league, s, top, par); moves, R = [], list(s.roster)
    for i, j in d["act"]:                                               # today's moves, each on top of the ones before
        x = _record(s, sim, i, j, R, par); dr, _, g, e = pairs(b, R, [j], s.n, s.future.t, s.rules, set(s.protected) | s.locked, s.omega[s.mp], s.future.s); k = dr.index(i)
        x.update(gain=float(g[k, 0]), sd=float(e[k, 0]), gain_shrunk=float(g[k, 0] - d["optimism"]), clears=True, part_of_plan=len(d["moves"]) > 1); moves.append(x); R = [r for r in R if r != i] + [j]
    later = {b.ids[a]: day(x) for x, _, a in d["moves"] if x}
    for x in alt:
        if x["add"] in later: x["wait_until"] = later[x["add"]]
    for x in moves + alt: x["why"] = _why(x, s)
    return {"date": forecast["date"], "adds_left": s.adds, "days_left": s.n, "ir": ir, "open_spots": s.spots, "moves": moves,
            "week_plan": [{"date": day(x), "type": "add" if b.pos[i] == OPEN else "swap", "drop": pid(i), "drop_n": nm(i), "add": b.ids[j], "add_n": nm(j)} for x, i, j in d["moves"]],
            "plan_gain": float(d["gain"]), "cost_of_waiting": float(d["regret"]), "wait_below": PARAMS["wait"], "optimism": float(d["optimism"]), "threshold": PARAMS["theta"], "alternatives": alt,
            "week_weight": {str(k): round(float(v), 3) for k, v in s.omega.items()}, "title_per_point": {str(k): round(v[0], 6) for k, v in s.lever.items()},
            "rental_points": {str(k): round(float(v), 2) for k, v in zip(s.future.weeks, s.future.rent)}, "rental_price": round(float(s.future.price), 2), "no_forecast": s.missing, "seconds": round(time.time() - t, 1)}


def main():
    """league_live.json -> run.build -> decision.json"""
    from quant.run import build
    lg = json.load(open(f"{panel.DATA}/league_live.json")); t = time.time(); fc = build(lg); r = daily(fc, lg, {k: lg[k] for k in ("blocked", "fresh", "protected", "forbidden") if k in lg}); r["ts"] = lg.get("ts"); r.update(panel.freshness(fc["date"])); r["seconds_total"] = round(time.time() - t, 1)
    f = f"{panel.DATA}/out/decision.json"; json.dump(r, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
    print("\n".join([x["why"] for x in r["ir"]] + ([x["why"] for x in r["moves"]] or [f"no move today (waiting costs {r['cost_of_waiting']:.2f} points)"]) + [f"plan {x['date']}: {x['add_n']} for {x['drop_n']}" for x in r["week_plan"] if x["date"] != r["date"]]))


# ================================================================ backtest: forecasts of past mornings, drafted leagues, rivals
SCR = f"{panel.DATA}/scratch_decide"


def _ord(s):
    return dt.date.fromisoformat(s).toordinal()


def walk_forward(season):
    """The three final models, fitted on earlier seasons only."""
    from quant.avail import Avail
    from quant.goalies import GoalieModel
    from quant.skaters import SkaterModel
    d = f"{SCR}/m2_{season}"; tr = panel.SEASONS[:panel.SEASONS.index(season)]
    if not os.path.exists(f"{d}/avail.json"):
        os.makedirs(d, exist_ok=True); sk, _, gm, _ = panel.load()
        S = SkaterModel(); S.fit(tr); S.save(f"{d}/skaters.json"); M = GoalieModel(); M.fit(tr); M.save(f"{d}/goalies.json")
        A = Avail(); A.fit(tr, sk, gm); A.save(f"{d}/avail.json")
    return SkaterModel.load(f"{d}/skaters.json"), GoalieModel.load(f"{d}/goalies.json"), Avail.load(f"{d}/avail.json")


def morning(season, origin, models, data, keep=430):
    """run.build for a past morning, by NHL id. No injury labels exist, so a player who missed his team's last k games is
    called day-to-day (k <= 2) or out. `keep` skaters by forecast, all goalies likely to start sometimes."""
    from quant.avail import RETURN_GAMES, RETURN_MIN_MISSED, RETURN_MULT, ages, states
    from quant.run import _b2b
    S, M, A = models; allsk, gm, sched = data; sk = allsk[allsk.season == season]
    X = states(allsk[allsk.date < origin], gm, season, origin=origin)[0].set_index("p").to_dict("index")
    past = gm[gm.date < origin]; td = {}
    for d, h, a in zip(past.date, past.home, past.away):
        td.setdefault(h, []).append(d); td.setdefault(a, []).append(d)
    fut = sched[sched.date >= origin]; coming = {}
    for d, h, a in zip(fut.date, fut.home, fut.away):
        coming.setdefault(h, []).append((d, a, 1)); coming.setdefault(a, []).append((d, h, 0))
    b2b = _b2b(sched); cur = sk[sk.date < origin]; g = cur.groupby("p")
    last, team, isD = g.date.last(), g.t.last(), g.isD.last()
    pred = S.predict(season, origin); pred = pred[pred.index.isin(last.index)].sort_values("mu_ros", ascending=False).head(keep)
    age = dict(zip(pred.index, ages(pred.index, season))); week = (dt.date.fromisoformat(origin) + dt.timedelta(7)).isoformat(); P = {}
    for r in pred.itertuples():
        n = r.Index; t = team[n]; C = coming.get(t)
        if not C: continue
        q = int(isD[n]); k = sum(d > last[n] for d in td.get(t, [])); dates = [x[0] for x in C]
        z = X.get(n, {}); av = A.p_play("ACTIVE" if k == 0 else "DAY_TO_DAY" if k <= 2 else "OUT", k, None, float(age[n]), q, float(z.get("toi_m", 13.)), dates, last_played=last[n],
                      miss_now=z.get("miss_now"), miss_last=z.get("miss_last"), run=z.get("run_n"), lgp=z.get("lgp")); soft = np.ones(len(dates))
        if k >= RETURN_MIN_MISSED:
            soft -= (1 - RETURN_MULT)*np.clip((av - np.r_[np.zeros(RETURN_GAMES), av][:len(av)])/np.maximum(av, 1e-6), 0, 1)
        hot = float(np.clip(r.mu_week/max(r.mu_ros, .1), .8, 1.25))
        games = [[d, o, h, (hot if d < week else 1.)*soft[j]*float(S.game_multiplier(o, h, q, b2b.get((t, d), 0), b2b.get((o, d), 0)))]
                 for j, (d, o, h) in enumerate(C)]
        P[str(n)] = {"nhl": int(n), "n": str(n), "pos": "FD"[q], "team": t, "mu": float(r.mu_ros), "tau": float(r.tau), "avail": av, "games": games}
    for n, x in M.predict(season, origin).groupby("p"):
        if x.p_start.mean() > .1:
            P[str(n)] = {"nhl": int(n), "n": str(n), "pos": "G", "team": x.t.iloc[0], "mu": float(np.average(x.mu_start, weights=x.p_start + 1e-9)), "tau": .5,
                         "avail": [1.]*len(x), "games": [[a, b, int(c), float(m), float(s)] for a, b, c, m, s in zip(x.date, x.o, x.h, x.mu_start, x.p_start)]}
    return {"date": origin, "players": P}


class World:
    """One season as it looked every morning, and what then happened."""
    def __init__(self, season, last=None, build=False, first=21, keep=430):
        self.season = season; sk, gk, gm, _ = panel.load()
        self.sk, self.gm = sk[sk.season == season], gm[gm.season == season]; self.sched = panel.schedule(season)
        end = last or self.gm.date.max(); d0 = _ord(self.sched.date.min()); self.mon0 = d0 - (dt.date.fromordinal(d0).weekday())
        self.last = _ord(end); self.end = _ord(self.sched.date.max()); self.fp = {}
        for df in (self.sk, gk[(gk.season == season) & (gk.st == 1)]):
            for p, d, f in zip(df.p, df.date, df.fp):
                self.fp.setdefault(str(p), {})[_ord(d)] = float(f)
        self.cum = {p: (np.array(sorted(x)), np.cumsum([x[k] for k in sorted(x)])) for p, x in self.fp.items()}
        self.dir = f"{SCR}/b2_{season}"; os.makedirs(self.dir, exist_ok=True); self._b = {}
        if build:
            M = walk_forward(season)
            for x in range(self.mon0 + first, self.last + 1):
                f = f"{self.dir}/{x}.npz"
                if not os.path.exists(f):
                    b = Board.from_forecast(morning(season, dt.date.fromordinal(x).isoformat(), M, (sk[sk.season.isin(panel.SEASONS[max(panel.SEASONS.index(season) - 1, 0):panel.SEASONS.index(season) + 1])], self.gm, self.sched), keep), self.weeks(x))
                    np.savez(f + ".tmp.npz", ids=np.array(b.ids), pos=b.pos, days=b.days, week=b.week, v=b.v.astype(np.float32), q=b.q.astype(np.float32), mu=b.mu, tau=b.tau); os.replace(f + ".tmp.npz", f)

    def weeks(self, x):
        w = lambda d: (d - self.mon0)//7
        return [(k, [d for d in range(max(x, self.mon0 + 7*k), min(self.mon0 + 7*k + 6, self.end) + 1)]) for k in range(w(x), w(self.end) + 1)]

    def board(self, x):
        if x not in self._b:
            z = np.load(f"{self.dir}/{x}.npz")
            self._b[x] = Board(z["ids"].tolist(), z["pos"], z["days"], z["week"], z["v"].astype(float), z["q"].astype(float), z["mu"], z["tau"])
        return self._b[x]

    def average(self, p, x, min_gp=5):
        """His season average before day x."""
        d, c = self.cum.get(p, (np.zeros(0), None)); k = int(np.searchsorted(d, x))
        return c[k-1]/k if k >= min_gp else 0.

    def score(self, b, R, x):
        """Real points on day x of the lineup set that morning by forecast, scratches and the starting goalie known."""
        from quant.lineup import optimal
        L = [(i, "FDG"[b.pos[i]], b.v[i, 0]) for i in R if x in self.fp.get(b.ids[i], ()) and (b.pos[i] != G or b.v[i, 0] > 0)]
        return sum(self.fp[b.ids[i]][x] for i in optimal(L)[0])


def draft(w, x, rng, teams=7, noise=.1):
    """Snake draft of 22 on day x by forecast + noise (managers disagree), 13-14 F, 6 D, 2-3 G, healthy players only."""
    b = w.board(x); val = b.mu + rng.normal(0, noise, len(b.mu)); h = b.q[:, :10].max(1) > np.where(b.pos == G, .3, .6)
    val = np.where(b.pos == G, val*b.q.sum(1)/np.maximum((b.q > 0).sum(1), 1)*1.6, val); order = [i for i in np.argsort(-val) if h[i]]
    out = [[] for _ in range(teams)]; cap = [(14, 6, 2) if rng.random() < .4 else (13, 6, 3) for _ in range(teams)]; used = set()
    for r in range(22):
        for t in (range(teams) if r % 2 == 0 else range(teams - 1, -1, -1)):
            c = np.bincount(b.pos[out[t]], minlength=3) if out[t] else np.zeros(3, int)
            i = next(i for i in order if i not in used and c[b.pos[i]] < cap[t][b.pos[i]]); out[t].append(i); used.add(i)
    return [[b.ids[i] for i in t] for t in out]


def naive(w, b, R, pool, x, adds, rules):
    """Best season average with a game today and an open slot; drops the worst season average without a game today."""
    act, R = [], list(R); avg = {i: w.average(b.ids[i], x) for i in R}
    for _ in range(min(adds, rules["max_per_day"])):
        on = [i for i in R if b.q[i, 0] > .5 and b.pos[i] != G]; nf, nd = (sum(b.pos[i] == z for i in on) for z in (F, D)); full = (nf > 9) or (nd > 5)
        fit = [z for z, c, k in ((F, nf, 9), (D, nd, 5)) if c < k or not full]
        c = [(w.average(b.ids[j], x), j) for j in pool if b.pos[j] in fit and b.q[j, 0] > .5]
        n = np.bincount(b.pos[R], minlength=3)
        off = [(avg[i], i) for i in droppable(b, R, rules) if b.q[i, 0] == 0 and b.pos[i] != G]
        if not c or not off: break
        j = max(c)[1]; off = [z for z in off if n[b.pos[z[1]]] > MIN_POS[b.pos[z[1]]] or b.pos[z[1]] == b.pos[j]]
        if not off: break
        i = min(off)[1]; act.append((i, j)); R = [r for r in R if r != i] + [j]; avg[j] = max(c)[0]; pool = [p for p in pool if p != j]
    return act


def play(w, roster, others, x0, days, arm, rules=RULES, params=PARAMS, rivals=None, owned=None, log=None, hold_ir=False):
    """Run one arm day by day from x0. roster: ids. others: the rivals' rosters at the start; rivals: per day, a list of
    (team, uniform draw) for their claims (each drops that team's weakest player); or owned(day) -> ids not available that day (the real league). -> points per day."""
    R, out, gone, waiting, used, wk = list(roster), [], {}, {}, 0, None; others = [list(o) for o in others]
    for x in range(x0, x0 + days):
        b = w.board(x); k = (x - w.mon0)//7
        if k != wk: wk, used = k, 0
        n = sum(1 for z in b.week if z == b.week[0]); ids = [b.ix[i] for i in R if i in b.ix]
        lost = [i for i in R if i not in b.ix]                          # fell off the board (long injury): still holds his spot
        if hold_ir and len(R) >= 23 and not lost:
            ir = min(ids, key=lambda i: (b.q[i, :14].sum(), b.mu[i])); ids.remove(ir); lost = [b.ids[ir]]
        busy = {i for o in others for i in o} if owned is None else set(owned(x))
        blocked = {i for i, d in gone.items() if x - d < rules["readd_days"]}
        pool = [j for j, i in enumerate(b.ids) if i not in busy and i not in R and i not in blocked]
        fresh = [b.ix[i] for i in waiting if i in b.ix]; left = 7 - used; act = []
        if arm == "naive":
            act = naive(w, b, ids, pool, x, left, rules)
            if log is not None and act: log.append((x, 0., 0., len(act), [(b.ids[i], b.ids[j]) for i, j in act], [float(b.mu[j]) for _, j in act], [float(b.tau[j]) for _, j in act]))
        elif arm != "none" and left > 0:
            fut = None
            if arm == "myopic":                                         # this week only: nothing after Sunday counts
                fut = Future(b, ids, pool, len(b.days))
            a = decide(b, ids + [], np.array(pool, int), n, left, None, rules, params, (), fresh, fut)
            act = a["act"]
            if log is not None and act: log.append((x, a["gain"], a["optimism"], len(a["plan"].moves), [(b.ids[i], b.ids[j]) for i, j in act], [float(b.mu[j]) for _, j in act], [float(b.tau[j]) for _, j in act]))
        for i, j in act:
            ids = [r for r in ids if r != i] + [j]; gone[b.ids[i]] = x; used += 1; waiting[b.ids[j]] = 1; waiting.pop(b.ids[i], None)
        R = [b.ids[i] for i in ids] + lost; out.append(w.score(b, ids, x))
        waiting = {i: 1 for i in waiting if i in b.ix and b.q[b.ix[i], 0] == 0}
        if rivals is not None:                                          # rivals take good free agents, ours or not, on their own schedule
            worth = lambda i: b.raw[b.ix[i]] if i in b.ix else 0.
            for t, u in rivals[x - x0]:
                busy = {i for o in others for i in o} | set(R)
                free = [b.ids[j] for j in np.argsort(-b.raw)[:300] if b.ids[j] not in busy and gone.get(b.ids[j], 0) < x - 1]
                new = free[int(u*15)]; q = lambda i: b.pos[b.ix[i]] if i in b.ix else -1
                old = min((i for i in others[t] if q(i) in (-1, q(new))), key=worth, default=None)
                if old and worth(old) < worth(new): others[t].remove(old); others[t].append(new)
    return np.array(out), R


ARMS = {"none": {}, "naive": {}, "myopic": {}, "planner": {}}


def synthetic(season, reps, arms=ARMS, blocks=((4, 8), (12, 8), (20, 6)), seed=0, claims=1.3, noise=.1, progress=False):
    """Drafted leagues: arms play the same roster in the same league. arms: {name: PARAMS changes}; a name starting with one of
    play()'s arms picks it. claims = rival adds a day (the real league: 9 a week). -> rows (season, block, rep, arm, week, points, adds)"""
    w = World(season); out, logs = [], []
    for bi, (a, m) in enumerate(blocks):
        x0 = w.mon0 + 7*a
        for rep in range(reps):
            rng = np.random.default_rng([seed, int(season[:4]), bi, rep]); T = draft(w, x0, rng, noise=noise); us = int(rng.integers(7))
            rv = [[(int(rng.integers(6)), float(rng.random())) for _ in range(rng.poisson(claims))] for _ in range(7*m)]
            for name, ch in arms.items():
                lg = []; ch = dict(ch); ru = {**RULES, **ch.pop("rules", {})}
                p, R = play(w, T[us], [t for k, t in enumerate(T) if k != us], x0, 7*m, next(z for z in ("none", "naive", "myopic", "planner") if name.startswith(z)), ru, {**PARAMS, **ch}, rv, log=lg)
                n = [sum(len(l[4]) for l in lg if (l[0] - x0)//7 == k) for k in range(m)]
                end = w.board(min(x0 + 7*m, w.last)); v = sorted((end.mu[end.ix[i]] for i in R if i in end.ix), reverse=True)
                out += [(season, bi, 100*seed + rep, name, k, float(p[7*k:7*k+7].sum()), n[k], float(sum(v)/22)) for k in range(m)]; logs += [(season, bi, 100*seed + rep, name, *l) for l in lg]
            if progress: print(season, bi, rep, flush=True)
    return out, logs


def past_rosters(league):
    """sim.History plus what replay needs: h.raw (rosters before repair), and per day the players who weren't really free."""
    from quant.sim import History
    if not league.get("tx"): raise ValueError("no transactions in this league file: past rosters can't be rebuilt (use the research copy, not the live snapshot)")

    class H(History):
        def _repair(self, *a, **k):
            self.raw = {x: {t: set(v) for t, v in r.items()} for x, r in self.rost.items()}; super()._repair(*a, **k)
    sk, gk, _, _ = panel.load(); return H(league, sk[sk.season == panel.CURRENT], gk[gk.season == panel.CURRENT])


def replay(league, arms, first=2, whole=False, team=None, wait=2, h=None, w=None):
    """This season with no hindsight, for one team. Each week every arm restarts from the roster held the day before it began;
    whole=True plays straight through. "real" = the rosters really held. All arms get the same lineup rule, so only moves differ.
    Not free on a day: anyone on a rebuilt roster, before or after repair (they disagree in places); anyone a rival held in the
    last `wait` days (waivers); for a week after a repaired stint ends, that player; and, for every spot a rebuilt roster is short
    of 22, one more of the best free skaters. With 23 players one sits on IR. -> rows (team, week, arm, points, adds)"""
    h = h or past_rosters(league); us = int(team or league["teamId"]); w = w or World(panel.CURRENT, last=dt.date.fromordinal(h.d1 + h.last - 2).isoformat())
    nid = lambda S: {str(h.N[i]) for i in S if i in h.N}; mps = list(range(first, league["mp"])); runs = [mps] if whole else [[m] for m in mps]; out, memo = [], {}

    def owned(x):
        D = x - h.d1 + 1
        if D not in memo:
            z = set().union(*(nid(r) for r in h.raw[D].values()))
            for t, p, typ, _, e, _ in h.repairs:
                if typ == "in" and e < D <= e + 7 and p in h.N: z.add(str(h.N[p]))
            mine = nid(h.rost[D][us]); z -= mine
            for q in range(wait + 1):
                if D - q >= 1: z |= set().union(*(nid(r) for t, r in h.rost[D-q].items() if t != us))
            b = w.board(x); busy = z | mine; hl = b.q[:, :14].max(1) > .6; m = sum(max(0, 22 - len(r)) for r in h.rost[D].values())
            memo[D] = z | set([b.ids[j] for j in np.argsort(-b.mu) if b.ids[j] not in busy and hl[j] and b.pos[j] != G][:m])
        return memo[D]
    for r in runs:
        a, z = h.span(r[0])[0], h.span(r[-1])[-1]; x0 = h.d1 + a - 1; n = z - a + 1; real = []; start = sorted(nid(h.rost[max(a - 1, 1)][us]))
        for x in range(x0, x0 + n):
            b = w.board(x); real.append(w.score(b, [b.ix[i] for i in nid(h.rost[x - h.d1 + 1][us]) if i in b.ix], x))
        pts = {"real": (np.array(real), [h.adds(us, m) for m in r])}
        for name, ch in arms.items():
            lg = []; p, _ = play(w, start, [], x0, n, next(q for q in ("none", "naive", "myopic", "planner") if name.startswith(q)), RULES, {**PARAMS, **ch}, None, owned, lg, True)
            pts[name] = (p, [sum(len(l[4]) for l in lg if l[0] - h.d1 + 1 in h.span(m)) for m in r])
        for name, (p, ad) in pts.items():
            for k, m in enumerate(r): out.append((us, m, name, float(sum(p[h.d1 + d - 1 - x0] for d in h.span(m))), ad[k]))
    return out


def interval(d, group_a, group_b, B=4000, seed=0):
    """Mean of paired differences with a 95% interval, resampling rosters and calendar weeks at once (both repeat)."""
    d = np.asarray(d, float); rng = np.random.default_rng(seed); A, ia = np.unique(group_a, return_inverse=True); C, ic = np.unique(group_b, return_inverse=True); z = []
    for _ in range(B):
        wa = np.bincount(rng.integers(0, len(A), len(A)), minlength=len(A)); wc = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)); q = wa[ia]*wc[ic]
        if q.sum(): z.append((d*q).sum()/q.sum())
    return float(d.mean()), float(np.quantile(z, .025)), float(np.quantile(z, .975))


if __name__ == "__main__":
    if sys.argv[1:2] != ["boards"]:
        main(); sys.exit()
    World(sys.argv[2], build=True, first=int((sys.argv + [21])[3]), keep=int((sys.argv + [0, 430])[4] if len(sys.argv) > 4 else 430))
