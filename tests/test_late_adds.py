"""After the day's first NHL game, an add counts from tomorrow and the dropped player stays through today."""
import unittest

from fhockey import actions, gm

from .helpers import MIN, NOW, Env

FIRST = NOW + 180 * MIN  # the fixture day's first game


class LateAddTest(unittest.TestCase):
    def setUp(self):
        self.env = Env()
        self.addCleanup(self.env.close)

    def look(self, now):
        v = self.env.view(now=now)
        pool = {r["n"]: r for r in gm.candidate_pool(v, v.cfg["gm"])}
        mine = {r["n"]: r for r in gm.my_players(v)}
        return v, pool["Yan Yankee"], mine["Jon Juliet"], list(mine.values())

    def test_cutoff_is_the_first_game(self):
        self.assertFalse(self.env.view(now=FIRST - 1).late())
        self.assertTrue(self.env.view(now=FIRST).late())

    def test_no_games_today_is_never_late(self):
        v = self.env.view(now=FIRST)
        v.schedule.games[v.cur] = {}
        self.assertFalse(v.late())

    def test_only_free_agents_miss_today(self):
        for now, late in ((FIRST - 1, False), (FIRST + MIN, True)):
            _, yan, jon, _ = self.look(now)
            self.assertEqual((yan["late"], yan["locked"], jon["late"]), (late, False, False))

    def test_todays_game_is_not_counted_for_a_late_add(self):
        v, yan, jon, _ = self.look(FIRST - 1)
        g, end = v.cfg["gm"], v.cur + 3
        early = gm.games_left(v, yan, end, g), gm.games_left(v, jon, end, g)
        value = gm.week_value(v, yan, [v.cur], {}, g)
        v, yan, jon, mine = self.look(FIRST + MIN)
        self.assertEqual((gm.games_left(v, yan, end, g), gm.games_left(v, jon, end, g)), (early[0] - 1, early[1]))
        self.assertGreater(value, 0)
        self.assertEqual(gm.week_value(v, yan, [v.cur], {}, g), 0)

    def test_the_dropped_player_keeps_today(self):
        """Same team and same value: a swap costs nothing early or late, because both lose or both keep today's game."""
        for now in (FIRST - 1, FIRST + MIN):
            v, yan, jon, _ = self.look(now)
            jon.update(pro_team=yan["pro_team"], proj=2.0, espn=2.0, avg=2.0)
            yan.update(proj=2.0, espn=2.0, avg=2.0)
            self.assertEqual(set(gm.season_loss(v, jon, yan, v.cur + 3, v.cfg["gm"]).values()), {0.0})

    def test_a_late_add_fills_no_slot_today(self):
        v, yan, jon, mine = self.look(FIRST - 1)
        idle = next(r for r in mine if r["n"] == "Eli Echo")
        v.days_left_in_week = lambda: 1
        self.assertEqual(gm.start_gain(v, mine, idle, yan), 1)
        v, yan, jon, mine = self.look(FIRST + MIN)
        v.days_left_in_week = lambda: 1
        self.assertEqual(gm.start_gain(v, mine, idle, yan), 0)
        self.assertEqual(gm.start_gain(v, mine, jon, yan), 0)

    def test_the_brief_says_so(self):
        for now, word in ((FIRST - 1, "plays"), (FIRST + MIN, "too late: an add counts from tomorrow")):
            v, yan, _, _ = self.look(now)
            this_week, next_week, labels = gm._weeks(v)
            row = gm._player_brief(v, yan, this_week, next_week, labels)
            self.assertEqual(row["today"], word)
            self.assertEqual(any(x.startswith(labels[v.cur]) for x in row["games_this_week"]), word == "plays")

    def test_no_streaming_after_the_first_game(self):
        r = actions.run_stream(self.env.view(now=FIRST + MIN, writes=True), execute=True, state={})
        self.assertFalse(r["executed"])
        self.assertIn("counts from tomorrow", r["line"])
        self.assertEqual(self.env.espn.posts, [])
