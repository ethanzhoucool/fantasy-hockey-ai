"""Tests for the lineup rule and the simulator. No network, no league data: .venv/bin/python -m quant.tests_sim"""
import datetime
import itertools
import unittest

import numpy as np

from quant import lineup, sim

TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]


def brute(pos, value, plays):
    """Best total value over every feasible lineup (benching allowed)."""
    i = [k for k in range(len(pos)) if plays[k]]; best = 0.
    g = sorted((max(value[k], 0) for k in i if pos[k] == "G"), reverse=True)[:2]
    F, D = [k for k in i if pos[k] == "F"], [k for k in i if pos[k] == "D"]
    for f in range(len(F) + 1):
        for d in range(len(D) + 1):
            if max(f - 9, 0) + max(d - 5, 0) > 1: continue
            for a in itertools.combinations(F, f):
                va = sum(value[k] for k in a)
                for b in itertools.combinations(D, d):
                    best = max(best, va + sum(value[k] for k in b))
    return best + sum(g)


def library():
    q = np.random.default_rng(1).gamma(1.5, size=20000); t = np.quantile(q, (np.arange(512) + .5)/512); t = ((t - t.mean())/t.std()).tolist()
    return {k: [{"lo": -99, "hi": 1.5, "q": t}, {"lo": 1.5, "hi": 99, "q": t}] for k in "FDG"}


def world(params=None, n=2000, start="2027-02-22", **kw):
    """Seven equal fantasy teams, last two weeks of the season plus playoffs left."""
    rng = np.random.default_rng(3); d0 = datetime.date.fromisoformat(start); end = datetime.date(2027, 4, 4)
    games = {t: [] for t in TEAMS}
    for k in range((end - d0).days + 1):
        if k % 2: continue
        o = rng.permutation(TEAMS)
        for a, b in zip(o[::2], o[1::2]):
            dt = (d0 + datetime.timedelta(k)).isoformat(); games[a].append([dt, b, 1, 1.]); games[b].append([dt, a, 0, 1.])
    pl, ros, c = {}, {t: [] for t in range(1, 8)}, 100
    for t in list(range(1, 8)) + [0]*3:
        for j, q in enumerate("F"*12 + "D"*7 + "G"*3):
            c += 1; T = TEAMS[c % 8]
            pl[str(c)] = {"nhl": c, "pos": q, "team": T, "inj": "ACTIVE", "mu": 1.8 if t else 1., "tau": .2, "sigma": 7. if q == "G" else 1.6,
                          "avail": [.93]*len(games[T]) if q != "G" else [1.]*len(games[T]),
                          "games": [g if q != "G" else [*g[:3], 4., .2] for g in games[T]]}
            if t: ros[t].append({"id": c, "slot": 0})
    sch = []
    for mp in range(1, 24):
        o = np.roll(np.arange(1, 8), mp)
        for a, b in ((0, 1), (2, 3), (4, 5)):
            z = lambda i: {"team": int(o[i]), "pts": 100. + int(o[i]) if mp < 22 else 0., "bySp": {}}
            sch.append({"mp": mp, "home": z(a), "away": z(b)})
        sch.append({"mp": mp, "home": z(6), "away": None})
    lg = {"teamId": 4, "start": "2026-09-29", "rosters": ros, "schedule": sch, "matchupPeriods": {**{str(m): [m] for m in range(1, 24)}, "24": [24, 25], "25": [26, 27]},
          "schedSettings": {"matchupPeriodCount": 23}}
    p = {"library": library(), "eff": 1., "eff_sd": 0., "stream_pts": 0., **(params or {})}
    return sim.Sim({"date": start, "players": pl}, lg, n=n, params=p, **kw)


class Lineup(unittest.TestCase):
    def test_brute_force(self):
        rng = np.random.default_rng(0)
        for trial in range(150):
            nf, nd, ng = (rng.integers(6, 12), rng.integers(2, 8), rng.integers(0, 5)) if trial < 100 else (rng.integers(0, 4), rng.integers(6, 9), 3)
            pos = np.array(list("F"*nf + "D"*nd + "G"*ng)); rng.shuffle(pos)
            v = np.round(rng.gamma(3, .6, len(pos)), 2); v[pos == "G"] = rng.normal(2, 4, ng)
            pl = rng.random((len(pos), 4)) < .85; s = lineup.starters(pos, v, pl)
            self.assertFalse((s & ~pl).any())
            for k in range(4):
                a = s[:, k]; f, d, g = ((pos == q) @ a.astype(int) for q in "FDG")
                self.assertLessEqual(max(f - 9, 0) + max(d - 5, 0), 1); self.assertLessEqual(g, 2)
                self.assertAlmostEqual(float(v[a].sum()), brute(pos, v, pl[:, k]), 6)

    def test_negative_goalie(self):
        a = lineup.starters(["G", "F"], [-1., 1.], np.ones((2, 1), bool)); b = lineup.starters(["G", "F"], [-1., 1.], np.ones((2, 1), bool), False)
        self.assertEqual(a[:, 0].tolist(), [False, True]); self.assertEqual(b[:, 0].tolist(), [True, True])


class Draws(unittest.TestCase):
    def test_moments(self):
        s = world(n=20000); d, m, pl, fp = s._draw("101")
        self.assertAlmostEqual(float(pl.mean()), .93, delta=.01)
        self.assertAlmostEqual(float(fp.mean()), 1.8, delta=.02); self.assertAlmostEqual(float(fp.std()), np.hypot(1.6, .2), delta=.03)
        self.assertGreater(np.corrcoef(pl[0], pl[1])[0, 1], .5)

    def test_one_goalie_per_team(self):
        s = world({}); g = {}
        for i, p in s.pl.items():
            if p["pos"] == "G":
                for x, r in zip(s._draw(i)[0], s._draw(i)[2]): g.setdefault((p["team"], int(x)), []).append(r)
        self.assertTrue(all(np.sum(v, 0).max() <= 1 for v in g.values()))

    def test_factor_correlation(self):
        s = world({"b": .3}, n=20000); a, b = [i for i, p in s.pl.items() if p["team"] == "AAA" and p["pos"] != "G"][:2]
        self.assertAlmostEqual(np.corrcoef(s._draw(a)[3][0], s._draw(b)[3][0])[0, 1], .09*.93, delta=.025)

    def test_matches_a_plain_loop(self):
        s = world(n=100); ids = s.rosters[2]; days = s.left(22); pts, _ = s.ideal(ids, days)
        for k, x in enumerate(days):
            for r in range(0, 100, 9):
                L = [(i, s.pl[i]["pos"], s._draw(i)[1][j], s._draw(i)[3][j, r]) for i in ids for j, y in enumerate(s._draw(i)[0]) if y == x and s._draw(i)[2][j, r]]
                st = lineup.optimal([(i, q, v) for i, q, v, _ in L])[0]
                self.assertAlmostEqual(float(pts[k, r]), float(sum(f for i, _, _, f in L if i in st)), 3)


class Season(unittest.TestCase):
    def test_probabilities_add_up(self):
        r = world().season()
        self.assertAlmostEqual(sum(x["p_title"] for x in r.values()), 1, 6); self.assertAlmostEqual(sum(x["p_playoffs"] for x in r.values()), 4, 6)
        self.assertAlmostEqual(sum(x["p_final"] for x in r.values()), 2, 6)
        for x in r.values(): self.assertAlmostEqual(sum(x["p_seed"]), 1, 3)

    def test_against_a_plain_replay(self):
        """Seeds (with ties) and bracket, one draw at a time, against the vectorised version without re-pairing."""
        s = world(n=200); S = s._scores(s.filled()); S = {k: np.round(v, -1) for k, v in S.items()}   # coarse scores force ties
        acc, seeds = s._season(S, shuffles=0)
        for r in range(200):
            W, G, H, HG, PF = ({t: 0. for t in s.teams}, {t: 0 for t in s.teams}, {}, {}, {t: 0. for t in s.teams})
            for m in s.lg["schedule"]:
                pts = {x["team"]: float(S[m["mp"], x["team"]][r]) if (m["mp"], x["team"]) in S else x["pts"] for x in (m["home"], m["away"]) if x}
                for t, v in pts.items(): PF[t] += v
                if len(pts) == 2:
                    a, b = pts; w = .5 if pts[a] == pts[b] else float(pts[a] > pts[b])
                    for t, u, y in ((a, b, w), (b, a, 1 - w)):
                        W[t] += y; G[t] += 1; H[t, u] = H.get((t, u), 0) + y; HG[t, u] = HG.get((t, u), 0) + 1
            pct = {t: round(W[t]/G[t], 6) for t in s.teams}
            def key(t):
                u = [x for x in s.teams if x != t and pct[x] == pct[t]]; g = sum(HG.get((t, x), 0) for x in u)
                return (-pct[t], -(sum(H.get((t, x), 0) for x in u)/g if g else .5), -PF[t])
            o = sorted(s.teams, key=key); win = lambda x, y, mp: x if S[mp, x][r] >= S[mp, y][r] else y
            f = sorted((win(o[0], o[3], 24), win(o[1], o[2], 24)), key=o.index); ch = win(*f, 25)
            self.assertEqual([s.teams[int(np.argmax(seeds[:, k, r]))] for k in range(7)], o)
            self.assertEqual(s.teams[int(np.argmax(acc["title"][:, r]))], ch)

    def test_matchup(self):
        s = world(); d = s.left(22); m = s.matchup(1, 2, d); w = s.matchup(1, 2, d, banked=(300., 0.)); r = s.matchup(2, 1, d)
        self.assertAlmostEqual(m["p_win"] + m["p_tie"] + r["p_win"], 1, 6); self.assertEqual(w["p_win"], 1.)
        self.assertEqual(s.matchup(1, 2, [], (10., 10.))["p_tie"], 1.)

    def test_compare(self):
        s = world(); base = s.rosters[4]; same = s.compare(base, list(base))
        self.assertTrue(all(v["change"] == 0 for k, v in same.items() if k != "rosters") and not same["rosters"])
        f = next(i for i in base if s.pl[i]["pos"] == "F"); s.pl["9999"] = {**s.pl[f], "mu": 5.}
        up = s.compare(base, [i for i in base if i != f] + ["9999"])
        self.assertGreater(up["p_title"]["change"], 3*up["p_title"]["se"]); self.assertGreater(up["points_season"]["change"], 0)

    def test_order_does_not_matter(self):
        a, b = world(), world(); b._draw("250"); b.score(3, b.rosters[3], b.left(23))
        self.assertTrue(np.array_equal(a.score(1, a.rosters[1], a.left(22)), b.score(1, b.rosters[1], b.left(22))))

    def test_fill(self):
        s = world(); r = s.filled({4: s.rosters[4][2:]})
        self.assertEqual(len(r[4]), 22); self.assertEqual(len({i for v in r.values() for i in v}), 7*22)
        with self.assertRaises(ValueError): s.filled({4: s.rosters[4] + [s.rosters[1][0]]})


class Rosters(unittest.TestCase):
    """The roster rules: 22 active, one IR slot, pickups that stay put."""
    def ir_world(self, away=.0, back=1., **kw):
        """World where team 1 holds a 23rd player on IR who is out for ten games."""
        s = world(**kw); f = next(i for i in s.rosters[1] if s.pl[i]["pos"] == "F"); s.pl["900"] = {**s.pl[f], "mu": 3.}
        g = len(s.pl["900"]["games"]); s.pl["900"]["avail"] = [away]*10 + [back]*(g - 10); s.rosters[1].append("900"); s.ir.add("900"); s.home["900"] = 1
        return s

    def test_trim_to_22(self):
        s = world(); x = [i for i in s.pl if int(i) > 254 and s.pl[i]["pos"] == "F"][:2]; log = {}
        s.pl[s.rosters[4][0]]["mu"] = .1                                  # plainly the least useful man
        r = s.filled({4: s.rosters[4] + x[:1]}, log=log)[4]
        self.assertEqual(len(r), 22); self.assertEqual(log[4]["dropped"], [s.rosters[4][0]])
        self.assertEqual(len(s.filled({4: s.rosters[4] + x})[4]), 22)
        both = s.compare(s.rosters[4] + x[:1], s.rosters[4] + x[:1]); self.assertEqual(both["p_title"]["change"], 0)

    def test_costs_against_removal(self):
        """The fast removal cost equals re-running the lineup without the player; it keeps a goalie `value` would drop."""
        s = world(n=200); ids = s.rosters[2]; days = [x for mp in range(22, 26) for x in s.left(mp)]; c = s.costs(ids)
        def pts(r):
            t = 0.
            for x in days:
                L = [(i, j) for i in r for j, y in enumerate(s._draw(i)[0]) if y == x]
                if L:
                    v = np.array([s._draw(i)[1][j] for i, j in L]); a = lineup.starters([s.pl[i]["pos"] for i, _ in L], v, np.stack([s._draw(i)[2][j] for i, j in L])); t += (a*v[:, None]).sum(0).mean()
            return t
        for i in ids[::4]: self.assertAlmostEqual(c[i], pts(ids) - pts([j for j in ids if j != i]), 3)
        for i, p in s.pl.items():
            if p["pos"] == "G": p["games"] = [[*g[:3], 6., .2] for g in p["games"]]
        s._player.clear(); self.assertEqual(s.pl[min(ids, key=s.value)]["pos"], "G"); self.assertNotEqual(s.pl[s.weakest(ids)]["pos"], "G")

    def test_one_ir_man(self):
        s = self.ir_world(); self.assertEqual(s.on_ir(1, s.rosters[1]), "900"); self.assertEqual(len(s.filled()[1]), 23)
        t2 = s.rosters[2][:-1] + ["900"]                                   # an empty IR slot can take him, so one more man comes in
        self.assertEqual(len(s.filled({1: s.rosters[1][:-1], 2: t2})[2]), 23)
        s.pl["901"] = dict(s.pl["900"]); s.rosters[2].append("901"); s.ir.add("901"); s.home["901"] = 2     # now it is full
        r = s.filled({1: s.rosters[1][:-1], 2: s.rosters[2] + ["900"]})[2]
        self.assertEqual(len(r), 23); self.assertEqual(s.on_ir(2, s.rosters[2] + ["900"]), "901")

    def test_ir_return_costs_a_spot(self):
        s = self.ir_world(); ids = s.rosters[1]; w, back = s.ir_leaver(1, ids); days = [int(x) for x in s._draw("900")[0]]
        self.assertNotEqual(w, "900"); self.assertTrue((back == days[10]).all())
        before, after = days[4:5], days[12:20]
        self.assertTrue(np.array_equal(s.score(1, ids, before), s.score(1, ids[:-1], before)))
        self.assertTrue(np.array_equal(s.score(1, ids, after), s.score(1, [i for i in ids if i != w], after)))
        s = self.ir_world(back=0.); self.assertTrue((s.ir_leaver(1, s.rosters[1])[1] > 10**6).all())

    def test_other_teams_keep_their_pickups(self):
        s = world(); s.rosters[2] = s.rosters[2][1:]; me = s.rosters[4]     # team 2 has a hole in the base
        log = {}; b = s.filled({4: me[1:]}, log=log); n = s.filled({4: me[2:]}, base=b, given={4: me[1:]})
        self.assertEqual(b[2], n[2]); self.assertEqual(b[1], n[1])
        r = s.compare(me[1:], me[2:]); self.assertEqual(set(r["rosters"]), {4}); self.assertEqual(s.compare(None, me[2:])["p_title"], s.compare(me, me[2:])["p_title"])
        x = log[2]["added"][0]; n = s.filled({4: me[1:] + [x]}, base=b, given={4: me[1:]})                  # we take their pickup
        self.assertNotIn(x, n[2]); self.assertEqual(len(n[2]), 22)


class Persistence(unittest.TestCase):
    def test_drift(self):
        s = world({"drift_var": 9.}, n=20000); z = world({"drift_var": 0.}, n=20000); r = s.rosters[1]
        self.assertTrue(np.array_equal(s.score(1, r, s.left(22)), z.score(1, r, z.left(22))))             # nothing this week
        for mp, sd in ((23, 3.), (24, 3*np.sqrt(4*2 + 3 - 2)), (25, 3*np.sqrt(4*4 + 5 - 4))):             # random walk: weeks 1, 2+3, 4+5
            d = s.drift(1, s.left(mp)); self.assertAlmostEqual(float(d.std()), sd, delta=.03*sd); self.assertAlmostEqual(float(d.mean()), 0, delta=.3)
        self.assertLess(abs(np.corrcoef(s.drift(1, s.left(25)), s.drift(2, s.left(25)))[0, 1]), .03)
        q = s.score(1, r, s.left(23)) - s.score(1, r[1:], s.left(23)); w = z.score(1, r, z.left(23)) - z.score(1, r[1:], z.left(23))
        self.assertLess(float(abs(q - w).max()), .21)                                                      # cancels in a comparison

    def test_goalie_starts(self):
        s, z = world(n=20000), world({"rho_start": 0.}, n=20000)
        for i in [i for i, p in s.pl.items() if p["pos"] == "G"][:6]:
            a, b = s._draw(i)[2], z._draw(i)[2]
            self.assertLess(abs(a.mean(1) - b.mean(1)).max(), .02)
            self.assertGreater(a.sum(0).std(), 1.02*b.sum(0).std())
        i = [i for i, p in s.pl.items() if p["pos"] == "G" and p["team"] == "AAA"][:2]; x = [s._draw(k)[2].sum(0) for k in i]; y = [z._draw(k)[2].sum(0) for k in i]
        self.assertLess(np.corrcoef(*x)[0, 1], np.corrcoef(*y)[0, 1])


if __name__ == "__main__":
    unittest.main()
