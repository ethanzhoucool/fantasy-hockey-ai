"""Run from the repo root: .venv/bin/python -m unittest quant.tests_goalies   (needs quant/data; about 20 s)"""
import os
import tempfile
import unittest

import numpy as np


from quant.goalies import GoalieModel, Season, season_tables

SEASON, ORIGIN = "20222023", "2023-01-10"


class Goalies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = GoalieModel().fit(["20212022"])
        cls.f = cls.m.predict(SEASON, ORIGIN)

    def test_shape_and_ranges(self):
        f = self.f
        self.assertTrue((f.date >= ORIGIN).all())
        self.assertFalse(f.duplicated(["p", "gid"]).any())
        self.assertFalse(f.isna().any().any())
        self.assertTrue(f.p_start.between(0, 1).all())
        self.assertLessEqual(f.groupby(["gid", "t"]).p_start.sum().max(), 1 + 1e-9)
        self.assertTrue(f.mu_start.between(-3, 7).all() and f.sd_start.between(3, 8).all())

    def test_team_games(self):
        g = self.m.team_games(SEASON, ORIGIN)
        self.assertTrue(np.allclose(g.groupby("gid").p_win.sum(), 1))
        a = g[g.home == 1].set_index("gid").xgf
        b = g[g.home == 0].set_index("gid").xga
        self.assertTrue(np.allclose(a, b.reindex(a.index)))

    def test_no_leakage(self):
        """Wiping out every result on or after the origin changes nothing."""
        def blind(season, xg):
            a, g, k = season_tables(season, xg)
            if season == SEASON:
                a, k = a.copy(), k.copy()
                a.loc[a.date >= ORIGIN, ["goal", "xg", "on"]] = 99.
                late = set(a.gid[a.date >= ORIGIN])
                g = g[~g.gid.isin(late)]
                k = k[k.date < ORIGIN]
            return a, g, k
        m = GoalieModel(**self.m.hp)
        m.__dict__.update({k: v for k, v in self.m.__dict__.items() if k != "_S"})
        m._S = {SEASON: Season(SEASON, m.xg, blind)}
        f = m.predict(SEASON, ORIGIN)
        self.assertTrue(np.allclose(f.p_start, self.f.p_start) and np.allclose(f.mu_start, self.f.mu_start))

    def test_out_moves_starts(self):
        tot = self.f.groupby(["t", "p"]).p_start.sum()
        t, p = tot.idxmax()
        ret = "2023-02-20"
        f = self.m.predict(SEASON, ORIGIN, out={p: ret})
        a, b = self.f[self.f.t == t], f[f.t == t]
        self.assertEqual(b[(b.p == p) & (b.date < ret)].p_start.sum(), 0)
        self.assertGreater(b[(b.p == p) & (b.date >= ret)].p_start.min(), .1)
        mates = lambda x: x[(x.p != p) & (x.date < ret)].p_start.sum()
        self.assertGreater(mates(b), 1.5 * mates(a))
        n = self.m.predict(SEASON, ORIGIN, out={p: None})
        n = n[n.p == p].p_start.to_numpy()
        self.assertLess(n[0], .1)
        self.assertGreater(n[-5:].mean(), n[:5].mean())
        other = f[f.t != t].p_start.to_numpy()
        self.assertTrue(np.allclose(other, self.f[self.f.t != t].p_start))

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.m.save(os.path.join(d, "g.json"))
            f = GoalieModel.load(os.path.join(d, "g.json")).predict(SEASON, ORIGIN)
        self.assertTrue(np.allclose(f.p_start, self.f.p_start) and np.allclose(f.mu_start, self.f.mu_start))


if __name__ == "__main__":
    unittest.main()
