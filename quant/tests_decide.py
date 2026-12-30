"""python -m quant.tests_decide"""
import itertools

import numpy as np

from quant import lineup
from quant import decide as dc

L = "FDG"


def enum_value(pos, v, q):
    """Expected best-lineup value by listing every combination of who dresses."""
    t = 0.
    for x in itertools.product((0, 1), repeat=len(v)):
        x = np.array(x, bool); w = np.prod(np.where(x, q, 1 - q))
        t += w*lineup.optimal([(i, L[pos[i]], v[i]) for i in np.nonzero(x)[0]])[1]
    return t


def test_expected_lineup():
    rng = np.random.default_rng(0)
    for trial in range(12):
        # crowd one position so the slot limits and UTIL matter
        pos = np.array([0]*11 + [1]*2 if trial % 3 == 0 else [1]*7 + [0]*4 if trial % 3 == 1 else [2]*4 + [1]*6)
        v, q = rng.uniform(.2, 4, len(pos)), rng.choice([.5, .9, 1.], len(pos))
        p = dc.Profile(pos[None], v[None], q[None]); full = enum_value(pos, v, q)
        assert abs(p.value[0] - full) < 1e-9
        k = trial % len(pos); r = np.delete(np.arange(len(pos)), k)     # his gain on top of the others = difference of two enumerations
        g = dc.Profile(pos[None, r], v[None, r], q[None, r]).gain(pos[[k]], v[None, [k]], q[None, [k]])[0, 0]
        assert abs(g - (full - enum_value(pos[r], v[r], q[r]))) < 1e-9
    print("expected lineup and marginal gain = full enumeration")


def test_planner(trials=40):
    """Tiny leagues with small lineups (slots cut by filling them with immovable stars)."""
    rng = np.random.default_rng(1); old = dc.MIN_POS; dc.MIN_POS = (0, 0, 0); gap = []; exact = []
    rules = {**dc.RULES, "floor": 9, "floor_g": 9, "max_loss": None, "max_per_day": 2}
    try:
        for t in range(trials):
            n = 4; m = 4; stars = 14; P = stars + 3 + m
            pos = np.r_[[0]*8, [1]*5, [2]*1, rng.choice([0, 1, 2], 3 + m)]
            v = np.vstack([np.full((stars, n), 9.), rng.uniform(.3, 3, (3 + m, n))]); q = np.vstack([np.ones((stars, n)), np.where(rng.random((3 + m, n)) < .5, rng.uniform(.5, 1, (3 + m, n)), 0)])
            b = dc.Board(range(P), pos, range(n), [1]*n, v, q, np.r_[[99.]*stars, v[stars:].mean(1)], np.full(P, .2))
            T = np.r_[np.zeros(stars), rng.uniform(0, 1.5, 3 + m)]; R = list(range(stars + 3)); pool = list(range(stars + 3, P))
            star = set(range(stars)); full = brute_small(b, R, star, pool, n, 3, T, rules)
            a = dc.plan_week(b, R, pool, n, 3, T, 1., rules, {"width": 20, "branch": 12}, protected=star)      # the live setting
            e = dc.plan_week(b, R, pool, n, 3, T, 1., rules, dc.PARAMS, protected=star, exact=True)
            gap.append(full - a.value); exact.append(abs(full - e.value)); assert a.value <= full + 1e-9
    finally:
        dc.MIN_POS = old
    print(f"planner vs brute force, {trials} cases: unpruned max error {max(exact):.1e}; beam optimal in {np.mean(np.array(gap) < 1e-9):.0%}, worst shortfall {max(gap):.3f} pts")
    print("  beam shortfalls", np.round(sorted(gap)[-6:], 3)); assert max(exact) < 1e-9; return np.mean(np.array(gap) < 1e-9) >= .95


def brute_small(b, R, star, pool, n, adds, T, rules):
    """brute() that never drops the stars."""
    best = [-1e9]; game = b.q > 0; memo = {}

    def val(S, d):
        if (S, d) not in memo:
            k = list(S); memo[S, d] = dc.Profile(b.pos[None, k], b.v[None, k, d], b.q[None, k, d]).value[0]
        return memo[S, d]

    def go(d, today, S, used, bank, gone, new):
        b2 = bank + val(S, d)
        if d == n - 1: best[0] = max(best[0], b2 + T[list(S)].sum())
        else: go(d + 1, 0, S, used, b2, gone, new)
        if today < rules["max_per_day"] and used < (adds if d == n - 1 else adds - rules["reserve"]):
            for i in S:
                if i in star or (i in new and not game[i, new[i]:d].any()): continue
                for j in pool:
                    if j not in S and j not in gone:
                        go(d, today + 1, tuple(sorted(set(S) - {i} | {j})), used + 1, bank, gone | {i}, {**new, j: d})
    go(0, 0, tuple(sorted(R)), 0, 0., frozenset(), {})
    return best[0]


def test_optimism():
    assert dc.optimism([1.], [1.]) == 0 and dc.optimism([1., 1.], [0., 0.]) == 0
    a = dc.optimism(np.zeros(100), np.ones(100), draws=20000)           # E[max of 100 standard normals] = 2.508
    assert abs(a - 2.508) < .02 and dc.optimism(np.zeros(5), np.ones(5)) < a
    print("winner's-curse correction matches the known maximum of 100 normals")


def league_board(seed=2, weeks=4, F=40):
    """A roster of 13 F, 6 D, 3 G and a pool, 7-day weeks, each player on about 3 games a week."""
    rng = np.random.default_rng(seed); pos = np.r_[[0]*13, [1]*6, [2]*3, [0]*F, [1]*10]; P, n = len(pos), 7*weeks
    mu = np.r_[np.linspace(3, 1.7, 13), np.linspace(2.4, 1.6, 6), [2, 1.8, 1.6], rng.uniform(1.2, 1.9, F + 10)]
    q = np.where(rng.random((P, n)) < .45, .95, 0.); return dc.Board([str(i) for i in range(P)], pos, range(n), np.repeat(range(weeks), 7), mu[:, None]*np.ones((1, n)), q, mu, np.full(P, .2)), list(range(22)), np.arange(22, P)


def test_rental_limit():
    b, R, pool = league_board(); free = dc.Future(b, R, pool, 7); own = {}
    for k in (7, 4, 2):
        f = dc.Future(b, R, pool, 7, spots=k); tied = np.sum(np.abs(f.t[R] - f.t[R].min()) < 1e-6); own[k] = f.price
        assert tied <= k + 1, (k, tied)                                   # prices are averaged, so one spot of slack
        assert (f.t <= free.t + 1e-9).all()                             # a limit never makes a spot worth more
    assert own[2] >= own[4] >= own[7] >= 0
    f = dc.Future(b, R, pool, 7, spots=4, tie=.02); assert len(np.unique(f.t[R].round(6))) == 22          # no coin flips left
    print("rental limit: never more rental spots than allowed, no ties left; price", {k: round(v, 2) for k, v in own.items()})


def test_waiting():
    """A free agent whose only games are on days 3 and 4: no reason to add him today; on day 3 there is."""
    b, R, pool = league_board(); b.q[R] = 0; b.q[pool] = 0; j = int(pool[0]); b.q[j, 3:5] = 1.; b.v[j] = 2.; b.raw = (b.v*b.q).sum(1); n = 7; par = {**dc.PARAMS, "wait": .1, "theta": .5, "curse": 0.}
    old = dc.CLAIMS; T = dc.Future(b, R, pool, len(b.days)); go = lambda b, n: dc.decide(b, R, pool, n, 7, None, dc.RULES, par, future=T)
    try:
        dc.CLAIMS = 0.; d = go(b, n); assert not d["act"] and d["moves"] and 0 < d["moves"][0][0] <= 3 and d["moves"][0][2] == j
        dc.CLAIMS = 15.; assert go(b, n)["act"]                         # a rival is sure to take him: act now
        dc.CLAIMS = 0.; c = dc.Board(b.ids, b.pos, b.days[3:], b.week[3:], b.v[:, 3:], b.q[:, 3:], b.mu, b.tau); assert go(c, 4)["act"][0][1] == j
        e = dc.Board(b.ids, b.pos, b.days[4:], b.week[4:], b.v[:, 4:], b.q[:, 4:], b.mu, b.tau); assert go(e, 3)["act"][0][1] == j      # his last useful day
    finally: dc.CLAIMS = old
    print("waits while waiting is free, acts on a likely claim and on the last useful day")


def test_locked_and_open():
    b, R, pool = league_board(); T = np.zeros(len(b.ids)); one = [i for i in R if b.mu[i] < 2.05]
    p = dc.plan_week(b, R, pool, 1, 1, T, 1., {**dc.RULES, "reserve": 0}, locked=one); assert not p.moves                                # nobody left to drop today
    assert dc.plan_week(b, R, pool, 1, 1, T, 1., {**dc.RULES, "reserve": 0}).moves
    c = b.with_open(1); S = R[:12] + R[13:] + [len(b.ids)]; T = np.zeros(len(c.ids)); assert dc.legal_shape(c, S)
    assert abs(dc.rows(c, [S], [0]).value[0] - dc.rows(b, [R[:12] + R[13:]], [0]).value[0]) < 1e-9                                      # an empty spot scores nothing
    p = dc.plan_week(c, S, pool, 7, 7, T, 1.); assert any(i == len(b.ids) for _, i, _ in p.moves)
    no = np.zeros((len(b.ids), len(b.ids)), bool); T = np.zeros(len(b.ids)); p = dc.plan_week(b, R, pool, 7, 7, T, 1.); no[p.moves[0][1], p.moves[0][2]] = True      # a pair the live service refuses
    r = {**dc.RULES, "forbid": no}; q = dc.plan_week(b, R, pool, 7, 7, T, 1., r); assert q.moves and not any(no[i, j] for _, i, j in q.moves)
    e = dc.Board(b.ids, b.pos, b.days, b.week, b.v.copy(), b.q.copy(), b.mu, b.tau); f = dc.rows(e, [R], [0]).starts[0]; busy = [R[k] for k in np.argsort(-f)[:17]]    # 17 starters under way
    e.v[busy, 0] = 99.; e.q[busy, 0] = 1.; h = dc.rows(e, [R], [0]).gain(e.pos[pool], e.v[pool][:, [0]].T, e.q[pool][:, [0]].T); full = [c for c, m in ((0, 10), (1, 6), (2, 2)) if (b.pos[busy] == c).sum() >= m]
    assert full and all(h[0, b.pos[pool] == c].max(initial=0) < 1e-9 for c in full)                                                                      # a started game never opens a slot
    dr, _, g, _ = dc.pairs(b, R, pool, 7, T, r); assert g[dr.index(p.moves[0][1]), list(pool).index(p.moves[0][2])] == -np.inf
    print("locked players stay today; an open spot is filled without a drop")


def test_ir_and_locks():
    P = lambda i, inj="ACTIVE", slot=0, team=1: {"id": i, "name": str(i), "inj": inj, "slot": slot, "proTeam": team}
    fc = {"date": "2026-12-24", "players": {str(i): {"mu": i/10, "avail": [.9, .9], "games": [["2026-12-24", "X", 1, 1.], ["2026-12-26", "X", 1, 1.]]} for i in (101, 102, 103, 201, 202)}}
    L = lambda *r: {"rosters": {"4": list(r)}, "available": [P(201, team=9), P(202, team=8)]}
    a, m = dc.stash(L(P(101, "OUT"), P(102, "INJURY_RESERVE"), P(103, "DAY_TO_DAY")), fc, 4); assert m[0]["type"] == "ir_stash" and m[0]["player"] == "102" and a["rosters"]["4"][1]["slot"] == 8
    assert [x["player"] for x in dc.healthy_on_ir(L(P(101, "ACTIVE", 8), P(102, "OUT", 8)), 4)] == ["101"]
    assert dc.stash(L(P(103, "DAY_TO_DAY")), fc, 4)[1] == [] and dc.stash(L(P(101, "OUT"), P(102, "OUT", 8)), fc, 4)[1] == []            # not eligible; slot taken
    f, ids = dc.with_locked(fc, {**L(P(101, team=9)), "locked": [9]}); assert ids == {"101", "201"} and f["players"]["201"]["avail"] == [0., .9] and f["players"]["101"]["avail"] == [.9, .9]
    assert dc.with_locked(fc, {**L(P(101)), "locked": [202]})[1] == {"202"} and fc["players"]["201"]["avail"] == [.9, .9]
    f, ids = dc.with_locked(fc, {**L(P(101, team=9)), "locked": [], "late": True}); assert not ids and all(f["players"][i]["avail"] == [0., .9] for i in ("201", "202")) and f["players"]["101"]["avail"] == [.9, .9]
    print("IR stash only for OUT / IR into an empty slot; locks by team or player id")


def test_live():
    """On the real snapshot (skipped if it isn't there): trade minimums, the disagreement flag, both title numbers, open spots."""
    import json, os
    from quant import panel
    from quant.sim import Sim
    g = [f"{panel.DATA}/{x}" for x in ("league.json", "out/forecast.json")]
    if not all(map(os.path.exists, g)): return print("live test skipped: no snapshot")
    lg, fc = (json.load(open(x)) for x in g); us = str(lg["teamId"]); sim = Sim(fc, lg, n=400); s = dc.State(sim, lg); b = s.b; D = [b.ids[i] for i in s.roster if b.pos[i] == 1]; other = next(t for t in sim.teams if t != s.team)
    get = [i for i in dc.active(sim, other) if i in b.ix and b.pos[b.ix[i]] == 0][:1]
    try:
        v = dc.value_trade(sim, lg, D[:3], get, partner=other, state=s); new = (set(dc.active(sim, s.team)) ^ set(v["us"]["roster_changes"])); c = np.bincount([b.pos[b.ix[i]] for i in new], minlength=3)
        assert all(c >= dc.MIN_POS), c
    except ValueError as e: assert "needs" in str(e)
    for x in v.values(): assert x["disagree"] == ((x["p_helps"] > .5) != (x["p_title"][0] > 0)) and ("flag" in x) == x["disagree"]
    lg2 = json.loads(json.dumps(lg)); q = next(p for p in lg2["rosters"][us] if p["slot"] != 8); q["inj"] = "OUT"
    if not any(p["slot"] == 8 for p in lg["rosters"][us]):
        r = dc.daily(fc, lg2, n=400, top=3, width=5, branch=6); assert r["ir"][0]["type"] == "ir_stash" and r["open_spots"] == 1 and all(x["drop"] is None for x in r["week_plan"] if x["type"] == "add"); json.dumps(r)
        assert any(x["type"] == "add" for x in r["week_plan"] + r["alternatives"])
        r = dc.daily(fc, lg2, {"fill": False}, n=400, top=3, width=5, branch=6); assert r["ir"] and all(x["drop"] for x in r["week_plan"] + r["moves"] + r["alternatives"])    # the service can only swap
    assert all({"d_title_as_planned", "d_title_if_held"} <= set(x) for x in dc.rank_moves(sim, lg, s, 2)); print("live snapshot: trades keep 9 F, 5 D, 2 G; disagreement flagged; IR stash opens a spot; both title numbers")


def test_replay_needs_history():
    try: dc.replay({"tx": [], "teamId": 4, "mp": 13}, {})
    except ValueError as e: print("replay refuses a league file without transactions")
    else: raise AssertionError


if __name__ == "__main__":
    for t in (test_expected_lineup, test_optimism, test_rental_limit, test_waiting, test_locked_and_open, test_ir_and_locks, test_replay_needs_history, test_live): t()
    assert test_planner() >= .95
