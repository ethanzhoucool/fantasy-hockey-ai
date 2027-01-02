"""The timing rule: let the dropped player play his useful games first, and don't hand him to this week's opponent."""
import types
import unittest

from fhockey import gm

from .helpers import Env


def player(pid, pos="F", team=1, v=2.0, inj="ACTIVE", owned=90, slot=7, status=None, late=False):
    return {"id": pid, "n": f"P{pid}", "pos": pos, "slot": slot, "inj": inj, "pro_team": team, "median": v, "gp": 10,
            "proj": v, "espn": v, "avg": v, "l15": v, "l30": v, "owned": owned, "status": status, "late": late, "locked": False}


class WaitTest(unittest.TestCase):
    """Periods 10-14 (Wed to Sun). days: {team: periods it plays}."""

    def setUp(self):
        self.env = Env()
        self.addCleanup(self.env.close)
        self.g = dict(self.env.cfg["gm"], wait_gain=1.0, opponent_grab_owned=80)

    def why(self, days, drop=None, add=None, rest=(), left=5):
        v = self.env.view()
        v.cur, v.days_left_in_week = 10, lambda: left
        v.proj = types.SimpleNamespace(game=lambda *a: None)
        v.schedule.games = {sp: {t: 1 for t, sps in days.items() if sp in sps} for sp in range(10, 30)}
        v.schedule.opp = {}
        drop = drop or player(1, team=1)
        add = add or player(2, team=2, v=2.1, status="FREEAGENT")
        return gm.wait_fail(v, [drop, *rest], drop, add, self.g)

    def test_the_wednesday_swap_that_started_this(self):
        """The add plays Sat/Sun only and the dropped one Fri/Sat: doing it on Saturday keeps his Friday game."""
        late = player(2, team=2, v=1.8, status="FREEAGENT", late=True)
        why = self.why({1: [12, 13], 2: [13, 14]}, player(1, team=1, v=1.9), late)
        self.assertIn("better on", why)
        self.assertIn("1.9 more points", why)

    def test_fine_when_the_add_has_the_games_now(self):
        self.assertIsNone(self.why({1: [14], 2: [10, 12, 14]}, player(1, owned=10)))

    def test_fine_when_he_has_no_useful_game_left(self):
        self.assertIsNone(self.why({1: [], 2: [13]}))

    def test_a_game_on_a_full_day_is_not_useful(self):
        """Nine better forwards and a utility man play that day, so his game would be on our bench."""
        rest = [player(100 + i, team=3, v=3.0) for i in range(10)]
        self.assertIsNone(self.why({1: [11], 2: [13], 3: [11]}, player(1, owned=10), rest=rest))
        self.assertIsNotNone(self.why({1: [11], 2: [13], 3: [11]}, player(1, owned=10), rest=rest[:9]))

    def test_a_player_who_is_out_gives_no_reason_to_wait(self):
        for inj in ("OUT", "INJURY_RESERVE", "SUSPENSION"):
            self.assertIsNone(self.why({1: [12, 13], 2: [13, 14]}, player(1, inj=inj)))

    def test_opponent_could_use_him(self):
        """His later game is worth nothing to us (full day), but the opponent could play him."""
        rest = [player(100 + i, team=3, v=3.0) for i in range(10)]
        days = {1: [13], 2: [14], 3: [13]}
        self.assertIn("for our opponent", self.why(days, rest=rest))
        self.assertIsNone(self.why(days, player(1, owned=79), rest=rest))  # few would bother
        self.assertIsNone(self.why({1: [11], 2: [14], 3: [11]}, rest=rest))  # still on waivers that day

    def test_opponent_risk_does_not_beat_a_real_cost(self):
        """Waiting would lose the add's game tonight."""
        rest = [player(100 + i, team=3, v=3.0) for i in range(10)]
        self.assertIsNone(self.why({1: [13], 2: [10, 14], 3: [13]}, rest=rest))

    def test_last_day_and_waiver_claims_never_wait(self):
        self.assertIsNone(self.why({1: [10], 2: [11]}, left=1))
        self.assertIsNone(self.why({1: [12], 2: [14]}, add=player(2, team=2, status="WAIVERS")))

    def test_enforced_and_shown_on_the_engine_plan(self):
        v = self.env.view()
        drop, add = player(1), player(2, status="FREEAGENT")
        engine = {"moves_today": [{"drop": "1", "add": "2"}, {"drop": None, "add": "2"}]}
        old, gm.wait_fail = gm.wait_fail, lambda *a: "wait until Sat"
        self.addCleanup(setattr, gm, "wait_fail", old)
        gm.add_timing(v, engine, [drop], [add], self.g)
        self.assertEqual([x.get("refused_today") for x in engine["moves_today"]], ["wait until Sat", None])
        fails = gm.owner_rule_fails({}, v, [drop], drop, add, None, v.cfg, {}, 0)
        self.assertIn("wait until Sat", fails)


class SeasonAverageTest(unittest.TestCase):
    def test_form_does_not_protect_the_worse_season_average(self):
        env = Env()
        self.addCleanup(env.close)
        v, g = env.view(), env.cfg["gm"]
        hot, add = player(1), player(2, status="FREEAGENT")
        hot.update(avg=1.6, l15=2.6, l30=2.5)
        add.update(avg=1.5, l15=1.5, l30=1.5)
        v.days_left_in_week = lambda: 1
        self.assertIn("better form", gm.form_fail(v, [hot], hot, add, g))
        add["avg"] = 1.7
        self.assertIsNone(gm.form_fail(v, [hot], hot, add, g))


if __name__ == "__main__":
    unittest.main()
