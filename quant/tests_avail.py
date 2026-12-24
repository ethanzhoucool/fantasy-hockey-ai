"""python -m unittest quant.tests_avail   (synthetic data only; no files or network)"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from quant import avail, market

DATES = [f"2027-01-{i:02d}" for i in range(2, 32, 2)]


def league(seed=0, seasons=("20232024", "20242025"), nt=4, ng=60, np_=22):
    """Four teams, players who go missing 5% of games and come back 30% of the time."""
    r = np.random.default_rng(seed); G, S = [], []
    for s in seasons:
        out = np.zeros((nt, np_), bool)
        days = pd.date_range(f"{s[:4]}-10-10", periods=ng, freq="2D").strftime("%Y-%m-%d")
        for i, d in enumerate(days):
            for a, b in ((0, 1), (2, 3)):
                gid = int(s[:4]) * 10000 + i * 10 + a
                G.append(dict(gid=gid, season=s, date=d, home=f"T{a}", away=f"T{b}"))
                for t in (a, b):
                    out[t] = np.where(out[t], r.random(np_) > .3, r.random(np_) < .05)
                    for j in np.nonzero(~out[t])[0]:
                        S.append(dict(gid=gid, season=s, date=d, p=8478000 + t * 100 + j, t=f"T{t}", toi=60 * (12 + j % 10), fp=1.0, isD=int(j % 3 == 0)))
    return pd.DataFrame(S), pd.DataFrame(G)


class AvailTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sk, cls.gm = league()
        cls.a = avail.Avail(birth={}).fit(["20232024", "20242025"], cls.sk, cls.gm, every=1)

    def p(self, st, k=0, ret=None, **kw):
        return self.a.p_play(st, k, ret, 27, 0, 17, DATES, **kw)

    def test_recovers_rates(self):
        self.assertAlmostEqual(self.p("ACTIVE")[0], .95, delta=.03)
        self.assertAlmostEqual(self.p("DAY_TO_DAY", 1)[0], .30, delta=.08)

    def test_status_order_and_bounds(self):
        act, dtd, out = self.p("ACTIVE"), self.p("DAY_TO_DAY", 0), self.p("OUT", 1)
        for q in (act, dtd, out):
            self.assertEqual(len(q), len(DATES)); self.assertTrue(((q >= 0) & (q <= 1)).all())
        self.assertTrue(act[0] > dtd[0] > out[0] == 0)

    def test_ir_seven_days_and_return_date(self):
        q = self.p("INJURY_RESERVE", 1, last_played="2026-12-31")
        self.assertTrue((q[:2] == 0).all() and q[3] > 0)           # free from Jan 7: Jan 2, 4, 6 are out
        self.assertEqual(q[2], 0)
        q = self.p("OUT", 3, "2027-01-10")
        self.assertTrue((q[:4] == 0).all() and 0 < q[4] < q[5] < q[6])

    def test_ages(self):
        a = avail.ages([8478000, 8478001], "20252026", {"8478000": "1995-10-01"})
        self.assertAlmostEqual(a[0], 30); self.assertAlmostEqual(a[1], avail.age_from_id(8478001, "20252026"))

    def test_no_leakage(self):
        o = self.gm[self.gm.season == "20242025"].date.sort_values().iloc[60]
        a = self.a.predict(self.sk, self.gm, "20242025", o)
        b = self.a.predict(self.sk[self.sk.date < o], self.gm, "20242025", o)
        pd.testing.assert_frame_equal(a, b)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "a.json"); self.a.save(f)
            np.testing.assert_allclose(avail.Avail.load(f).p_play("OUT", 4, None, 30, 1, 21, DATES), self.a.p_play("OUT", 4, None, 30, 1, 21, DATES))

    def test_long_rest_helps_regulars_only(self):
        p = lambda rest, k=1, toi=17, st="DAY_TO_DAY": self.a.p_play(st, k, None, 27, 0, toi, DATES, rest=rest)
        np.testing.assert_allclose(p(3), p(1)); self.assertTrue((p(6)[:3] > p(2)[:3]).all()); np.testing.assert_allclose(p(6)[3:], p(2)[3:])
        np.testing.assert_allclose(p(9), p(7)); np.testing.assert_allclose(p(6, toi=10), p(2, toi=10)); np.testing.assert_allclose(p(6, st="OUT"), p(2, st="OUT"))

    def test_edges(self):
        self.assertEqual(len(self.a.p_play("OUT", 0, None, 27, 0, 17, [])), 0)
        self.assertEqual(self.a.p_play("OUT", 0, None, None, 0, None, DATES[:1])[0], 0)
        self.assertEqual((avail.return_multiplier(6, 1), avail.return_multiplier(6, 4), avail.return_multiplier(2, 1)), (.93, 1, 1))


class MarketTest(unittest.TestCase):
    def test_match_namesakes_and_nicknames(self):
        P = lambda i, n, slots, team: dict(id=i, name=n, slots=slots, proTeam=team, own=1.0, stats=[])
        L = {"rosters": {"1": [P(1, "Elias Pettersson", [3], 22), P(2, "Elias N. Pettersson", [4], 22), P(3, "Matt Smith", [3], 8)]},
             "available": [P(4, "Mitch Smith", [3], 1), P(5, "Nobody Here", [3], 1)], "sched_sp": {"abbrev": {"22": "VAN", "8": "LA", "1": "BOS"}}}
        sk = pd.DataFrame([(10, "Elias Pettersson", "VAN", "C"), (11, "Elias Pettersson", "VAN", "D"), (12, "Matthew Smith", "LAK", "L"), (13, "Mitchell Smith", "BOS", "R")],
                          columns=["p", "n", "t", "pos"]).assign(date="2026-10-10")
        gk = sk.iloc[:0]
        self.assertEqual(market.match_ids(L, sk, gk), {1: 10, 2: 11, 3: 12, 4: 13})

    def test_blend(self):
        self.assertEqual(market.espn_blend(1.5, float("nan"), 10), 1.5)
        early, late = market.espn_blend(1.5, 2.5, 5), market.espn_blend(1.5, 2.5, 60)
        self.assertTrue(1.5 < late < early < 1.9)


if __name__ == "__main__":
    unittest.main()
