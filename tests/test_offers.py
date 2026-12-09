"""The Opus GM and live trade offers: numbers before and after a move, what gets held, and the pricing script itself.
Player names are made up. Model data is built here too, since the real data isn't in the repo."""
import contextlib
import datetime as dt
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fhockey import gm, offers
from fhockey.config import REPO_ROOT
from fhockey.notify import get_logger
from fhockey.state import load_state

from .helpers import NOW, FakeESPN
from .test_gm import JON, KAI, WALT, FakeClaude, GmCase, envelope, move, no_news, nums, plan
from .test_watch import text

LIMITS = {"reg": 5.0, "playoffs": 3.0, "p": 0.08}
SENT = {"mine": True, "accepted": False}
RECEIVED = {"mine": False, "accepted": False}
ACCEPTED = {"mine": False, "accepted": True}


def why(offer, before, after, earlier=None):
    return offers.judge(offer, before, after, earlier, LIMITS)[0]


class BarTest(unittest.TestCase):
    def test_the_bar(self):
        self.assertTrue(offers.clears_bar(nums(reg=15, playoffs=0, p=0.75)))
        self.assertFalse(offers.clears_bar(nums(reg=14.9)))
        self.assertFalse(offers.clears_bar(nums(playoffs=-0.1)))
        self.assertFalse(offers.clears_bar(nums(p=0.74)))
        self.assertFalse(offers.clears_bar(nums(robust=False)))


class JudgeTest(unittest.TestCase):
    def test_a_material_cut_is_held_even_if_the_offer_still_clears_the_bar(self):
        # the numbers from the GM's first live move: it stayed over the bar and still changed the deal
        before, after = nums(reg=26.3, playoffs=8.3, p=0.92), nums(reg=19.4, playoffs=3.2, p=0.82)
        self.assertTrue(offers.clears_bar(after))
        reasons = why(SENT, before, after)
        self.assertEqual(len(reasons), 1)
        self.assertIn("cuts it by 6.9/5.1, P 10 pts", reasons[0])

    def test_a_small_cut_goes_through(self):
        # what a forward-for-forward bench swap did to that same offer
        self.assertEqual(why(SENT, nums(reg=26.3, playoffs=8.3, p=0.92), nums(reg=22.4, playoffs=8.0, p=0.87)), [])

    def test_each_limit_counts_on_its_own(self):
        base = nums(reg=30, playoffs=10, p=0.95)
        self.assertTrue(why(SENT, base, nums(reg=25, playoffs=10, p=0.95)))
        self.assertTrue(why(SENT, base, nums(reg=30, playoffs=7, p=0.95)))
        self.assertTrue(why(SENT, base, nums(reg=30, playoffs=10, p=0.86)))
        self.assertEqual(why(SENT, base, nums(reg=25.1, playoffs=7.1, p=0.88)), [])

    def test_taking_it_under_the_bar_is_held_however_small_the_cut(self):
        for after in (nums(reg=14.9, playoffs=1, p=0.8), nums(reg=15.5, playoffs=-0.1, p=0.8),
                      nums(reg=15.5, playoffs=1, p=0.74), nums(reg=15.5, playoffs=1, p=0.8, robust=False)):
            reasons = why(SENT, nums(reg=15.5, playoffs=1, p=0.8), after)
            self.assertEqual(reasons, ["takes it under the trade bar"], after)

    def test_a_better_offer_is_fine(self):
        self.assertEqual(why(SENT, nums(reg=20), nums(reg=24)), [])

    def test_an_offer_to_me_is_protected_only_if_it_clears_the_bar(self):
        bad = nums(reg=-29.9, playoffs=-16.3, p=0.1, robust=False)
        self.assertEqual(why(RECEIVED, bad, nums(reg=-45, playoffs=-25, p=0.02, robust=False)), [])
        self.assertTrue(why(RECEIVED, nums(reg=26, playoffs=8, p=0.9), nums(reg=19, playoffs=3, p=0.8)))

    def test_what_i_sent_or_accepted_is_protected_even_under_the_bar(self):
        low, lower = nums(reg=8, playoffs=2, p=0.6, robust=False), nums(reg=2, playoffs=1, p=0.5, robust=False)
        self.assertTrue(why(SENT, low, lower))
        self.assertTrue(why(ACCEPTED, low, lower))

    def test_small_cuts_add_up(self):
        before, after = nums(reg=26, playoffs=8, p=0.9), nums(reg=23, playoffs=7, p=0.87)
        reasons, total = offers.judge(SENT, before, after, None, LIMITS)
        self.assertEqual(reasons, [])
        self.assertAlmostEqual(total["reg"], 3)
        reasons, total = offers.judge(SENT, after, nums(reg=20.5, playoffs=6.5, p=0.86), total, LIMITS)
        self.assertIn("cuts it by 5.5/1.5, P 4 pts counting earlier moves", reasons[0])

    def test_a_move_that_helped_earns_back_room(self):
        earlier = {"reg": -4.0, "playoffs": 0.0, "p": 0.0}
        self.assertEqual(why(SENT, nums(reg=26), nums(reg=20), earlier), [])


class SidesTest(unittest.TestCase):
    def test_the_named_drop_is_not_a_traded_player(self):
        t = {"items": [{"type": "TRADE", "playerId": 1, "fromTeamId": 4, "toTeamId": 3},
                       {"type": "TRADE", "playerId": 2, "fromTeamId": 3, "toTeamId": 4},
                       {"type": "TRADE", "playerId": 3, "fromTeamId": 3, "toTeamId": 4},
                       {"type": "DROP", "playerId": 9, "fromTeamId": 4, "toTeamId": 0}]}
        self.assertEqual(offers.sides(t, 4), {"give": [1], "get": [2, 3], "drop": [9], "partner": 3})


class OfferFlowTest(GmCase):
    """What the GM does with those numbers. The fixture has two live offers, one sent and one received."""

    def pricing(self, before=None, after=None):
        """A pricer that gives every offer the same numbers, with a record of what it was asked."""
        self.asked = []

        def pricer(cfg, rows, add, drop, deals):
            self.asked.append({"rows": rows, "add": add, "drop": drop, "deals": deals})
            return {"offers": [{"label": d.split(":")[0], "before": before or nums(), "after": after or nums()} for d in deals]}

        self.pricer = pricer

    def cut(self):
        self.pricing(nums(reg=26.3, playoffs=8.3, p=0.92, without=(0, 0), with_deal=(0, 0)),
                     nums(reg=19.4, playoffs=3.2, p=0.82, without=(1.9, 2.2), with_deal=(-5.1, -2.9)))

    def test_a_move_that_hurts_an_offer_is_held_and_escalated(self):
        self.cut()
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(code, 0)  # holding a move is a normal result
        self.assertEqual(self.adds(), [])
        msg = text(sent, "gm")
        self.assertIn("HELD for Ethan's OK, +Walt Whiskey -Jon Juliet", msg)
        self.assertIn("+26.3/+8.3, P 92%", msg)
        self.assertIn("+19.4/+3.2, P 82%", msg)
        self.assertIn("cuts it by 6.9/5.1, P 10 pts", msg)
        self.assertIn("+4.1 if the deal doesn't happen, -8.0 if it does", msg)
        self.assertIn(json.dumps({"add": WALT[0], "drop": JON[0], "from_sp": 34}) + " to planned_moves", msg)
        self.assertIn("The GM's reason: fills Tuesday", msg)
        self.assertIn("HELD for Ethan's OK", gm.log_path(self.cfg).read_text())  # later runs see it
        st = load_state(self.cfg)
        self.assertTrue(st["gm"]["last"]["ok"])  # it got an answer, so the pregame retry isn't needed
        self.assertEqual(st["gm"].get("moves", []), [])
        self.assertNotIn("offer_cuts", st["gm"])  # nothing happened to the offer

    def test_a_held_move_is_pushed_at_high_priority(self):
        self.cut()
        seen = []

        class Recorder:
            def send(self, kind, message, title="", priority="default"):
                seen.append(priority)

        with contextlib.redirect_stdout(io.StringIO()):
            gm.run(self.cfg, self.env.client(writes=True), Recorder(), get_logger(self.cfg), reason="morning", now=NOW,
                   runner=FakeClaude(envelope(plan([move()]))), opener=no_news, sleep=lambda s: None, pricer=self.pricer)
        self.assertEqual(seen, ["high"])

    def test_the_rest_of_the_plan_still_runs(self):
        answers = iter([(nums(reg=26), nums(reg=19)), (nums(reg=26), nums(reg=25))])
        self.pricing()

        def pricer(cfg, rows, add, drop, deals):
            before, after = next(answers)
            return {"offers": [{"label": d.split(":")[0], "before": before, "after": after} for d in deals]}

        self.pricer = pricer
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move(), move(add=(1406, "Bo Stream"), drop=KAI)]))))
        self.assertEqual(code, 0)
        self.assertEqual(len(self.adds()), 1)
        self.assertIn("HELD for Ethan's OK, +Walt Whiskey", text(sent, "gm"))
        self.assertIn("ADDED +Bo Stream -Kai Kilo", text(sent, "gm"))

    def test_a_harmless_move_goes_through_and_its_cut_is_kept(self):
        self.pricing(nums(reg=26.3, playoffs=8.3, p=0.92), nums(reg=23.3, playoffs=8.3, p=0.9))
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(code, 0)
        self.assertEqual(len(self.adds()), 1)
        self.assertNotIn("HELD", text(sent, "gm"))
        cuts = load_state(self.cfg)["gm"]["offer_cuts"]
        self.assertEqual(set(cuts), {"tx-offer-in", "tx-offer-mine"})
        self.assertAlmostEqual(cuts["tx-offer-mine"]["reg"], 3.0)

    def test_small_moves_across_runs_add_up(self):
        self.pricing(nums(reg=26.3), nums(reg=23.3))
        self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(len(self.adds()), 1)
        self.pricing(nums(reg=23.3), nums(reg=20.3))
        _, sent, _ = self.run_gm(FakeClaude(envelope(plan([move(add=(1406, "Bo Stream"), drop=KAI)]))), now=NOW + 3_600_000)
        self.assertEqual(len(self.adds()), 1)
        self.assertIn("counting earlier moves during this offer", text(sent, "gm"))

    def test_no_live_offer_means_no_pricing(self):
        self.clear_offers()
        self.pricing()
        code, _, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(code, 0)
        self.assertEqual(self.asked, [])
        self.assertEqual(len(self.adds()), 1)

    def test_an_answered_offer_counts_as_gone(self):
        self.espn.tx(34).append({"id": "answer", "type": "TRADE_DECLINE", "status": "DECLINED", "teamId": 2,
                                 "relatedTransactionId": "tx-offer-in"})
        self.pricing()
        self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(len(self.asked[0]["deals"]), 1)
        self.assertTrue(self.asked[0]["deals"][0].startswith("tx-offer-mine:"))

    def test_an_accepted_trade_is_protected_and_named(self):
        self.espn.tx(34).append({"id": "answer", "type": "TRADE_ACCEPT", "status": "PENDING", "teamId": 2,
                                 "relatedTransactionId": "tx-offer-in"})
        self.pricing(nums(reg=8, playoffs=2, p=0.6, robust=False), nums(reg=2, playoffs=1, p=0.5, robust=False))
        _, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(self.adds(), [])
        self.assertIn("accepted trade (give Max Mike", text(sent, "gm"))

    def test_a_received_offer_under_the_bar_does_not_stop_a_move(self):
        def pricer(cfg, rows, add, drop, deals):
            answers = {"tx-offer-in": (nums(reg=-30, playoffs=-16, p=0.1, robust=False), nums(reg=-45, playoffs=-25, p=0.02, robust=False)),
                       "tx-offer-mine": (nums(), nums())}
            return {"offers": [{"label": d.split(":")[0], "before": answers[d.split(":")[0]][0],
                                "after": answers[d.split(":")[0]][1]} for d in deals]}

        self.pricer = pricer
        _, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(len(self.adds()), 1)
        self.assertNotIn("HELD", text(sent, "gm"))

    def test_a_rejected_move_is_not_priced(self):
        self.pricing()
        self.run_gm(FakeClaude(envelope(plan([move(add=(999999, "Nobody"))]))))
        self.assertEqual(self.asked, [])

    def test_what_gets_priced(self):
        self.pricing()
        self.run_gm(FakeClaude(envelope(plan([move()]))))
        (asked,) = self.asked
        self.assertEqual((asked["add"], asked["drop"]), ("Walt Whiskey", "Jon Juliet"))
        self.assertEqual(sorted(asked["deals"]), ["tx-offer-in:Max Mike:Will Wolf:", "tx-offer-mine:Ian India:Zane Bear:"])
        rows = [r.split("|") for r in asked["rows"]]
        self.assertEqual(sum(r[0] == "4" for r in rows), 22)
        self.assertEqual([r[0] for r in rows if r[1] == "Walt Whiskey"], ["FA"])
        self.assertEqual({r[0] for r in rows if r[1] == "Will Wolf"}, {"2"})
        self.assertEqual({r[0] for r in rows if r[1] == "Zane Bear"}, {"5"})
        self.assertEqual(rows[-1][0], "4")  # the sim looks players up by name and the last row wins: my roster must

    def test_a_named_drop_goes_to_the_sim_as_the_drop(self):
        t = next(x for x in self.espn.tx(33) if x.get("id") == "tx-offer-mine")
        t["items"].append({"type": "DROP", "playerId": KAI[0], "fromTeamId": 4, "toTeamId": 0})
        self.pricing()
        self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertIn("tx-offer-mine:Ian India:Zane Bear:Kai Kilo", self.asked[0]["deals"])

    def test_the_second_move_is_priced_on_the_roster_after_the_first(self):
        self.pricing()  # the fake ESPN's roster never changes, which is what a lagging roster looks like
        self.run_gm(FakeClaude(envelope(plan([move(), move(add=(1406, "Bo Stream"), drop=KAI)]))))
        rows = [r.split("|") for r in self.asked[1]["rows"]]
        mine = {r[1] for r in rows if r[0] == "4"}
        self.assertIn("Walt Whiskey", mine)
        self.assertNotIn("Jon Juliet", mine)
        self.assertEqual(sum(r[0] == "4" for r in rows), 22)

    def test_if_the_offer_cannot_be_priced_nothing_happens(self):
        def broken(cfg, rows, add, drop, deals):
            raise offers.OfferCheckError("exit 1: no model data")

        self.pricer = broken
        before = load_state(self.cfg)
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move(), move(add=(1406, "Bo Stream"), drop=KAI)]))))
        self.assertEqual(code, 1)
        self.assertEqual(self.adds(), [])
        self.assertIn("could not price it against the live offers", text(sent, "gm"))
        self.assertIn("no model data", text(sent, "gm"))
        st = load_state(self.cfg)
        self.assertFalse(st["gm"]["last"]["ok"])  # the pregame retry stays open
        self.assertEqual(st["gm"].get("moves", []), before.get("gm", {}).get("moves", []))

    def test_an_offer_missing_from_the_answer_means_no_move(self):
        self.pricer = lambda cfg, rows, add, drop, deals: {"offers": []}
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(code, 1)
        self.assertEqual(self.adds(), [])
        self.assertIn("could not price", text(sent, "gm"))

    def test_an_offer_player_espn_does_not_know_means_no_move(self):
        t = next(x for x in self.espn.tx(33) if x.get("id") == "tx-offer-mine")
        t["items"].append({"type": "TRADE", "playerId": 987654, "fromTeamId": 5, "toTeamId": 4})
        self.pricing()
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(code, 1)
        self.assertEqual(self.adds(), [])
        self.assertIn("987654", text(sent, "gm"))

    def test_a_move_the_sim_cannot_see_is_held(self):
        self.pricer = lambda cfg, rows, add, drop, deals: {
            "no_nhl_data": ["Walt Whiskey"],
            "offers": [{"label": d.split(":")[0], "before": nums(), "after": nums()} for d in deals]}
        _, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(self.adds(), [])
        self.assertIn("no NHL data for Walt Whiskey", text(sent, "gm"))

    def test_a_game_that_starts_during_pricing_still_stops_the_drop(self):
        game = self.env.view().games()[6]  # Jon Juliet's team
        clock = {"now": game - 60_000}
        self.pricing()
        real = self.pricer

        def slow(*a):
            clock["now"] = game + 60_000
            return real(*a)

        self.pricer = slow
        _, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))), now=lambda: clock["now"])
        self.assertEqual(self.adds(), [])
        self.assertIn("his game has started", text(sent, "gm"))

    def test_a_dry_run_prices_and_changes_nothing(self):
        self.cut()
        before = load_state(self.cfg)
        _, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))), dry_run=True)
        self.assertEqual(self.espn.posts, [])
        self.assertEqual(load_state(self.cfg), before)
        self.assertIn("HELD for Ethan's OK", text(sent, "gm"))
        self.assertFalse(gm.log_path(self.cfg).exists())

    def test_the_brief_gives_opus_the_limits(self):
        b, _ = gm.build_brief(self.env.view(), {}, no_news)
        self.assertEqual(b["limits"]["live_offer_cut_limits"], LIMITS)

    def test_the_playbook_explains_the_hold(self):
        playbook = (REPO_ROOT / "docs" / "GM_PLAYBOOK.md").read_text()
        self.assertIn("live_offer_cut_limits", playbook)


# ---------------------------------------------------------------- the pricing script, on made-up model data


SEASONS = ["20212022", "20222023", "20232024", "20242025", "20252026", "20262027"]


def build_model_data(root, skaters, goalies):
    """The files trade_eval.py and bt_model.py read. skaters: {name: (pos, team, pts per game)}. The model is plain: its
    value for a skater is what he scored this season."""
    root = Path(root)
    (root / "sched").mkdir(parents=True)
    dump = lambda name, data: (root / name).write_text(json.dumps(data))
    summary, realtime, toi = [], [], []
    for i, (name, (pos, team, rate)) in enumerate(skaters.items()):
        pid = 100 + i
        summary.append({"playerId": pid, "gamesPlayed": 10, "goals": 0, "assists": round(rate * 10, 3), "shots": 0,
                        "ppPoints": 0, "shPoints": 0, "timeOnIcePerGame": 900, "positionCode": pos,
                        "skaterFullName": name, "teamAbbrevs": team})
        realtime.append({"playerId": pid, "hits": 0, "blockedShots": 0})
        toi.append({"playerId": pid, "ppTimeOnIcePerGame": 0})
    for s in SEASONS:
        for rep, rows in (("summary", summary), ("realtime", realtime), ("timeonice", toi)):
            dump(f"skater_{rep}_{s}_full.json", [])
            dump(f"skater_{rep}_{s}_early.json", rows if s == "20262027" else [])
        dump(f"skater_bios_{s}.json", {"data": []})
    rows = [{"goalieFullName": name, "gamesStarted": 10, "gamesPlayed": 10, "wins": 6, "goalsAgainst": 25, "saves": 250,
             "shutouts": 1, "otLosses": 1, "teamAbbrevs": team} for name, team in goalies.items()]
    dump("goalie_summary_20262027_early.json", rows)
    dump("goalie_summary_20252026_full.json", [])
    dump("model.json", {"sd": 0.25, "beta": [0.0, 1.0], "cols": ["efp"]})
    today = dt.date.today()
    days = [(today + dt.timedelta(days=d)).isoformat() for d in range(0, 200)]
    for team in {t for _, t, _ in skaters.values()} | set(goalies.values()):
        offset = sum(map(ord, team)) % 2  # two groups of teams, so not everyone plays on the same day
        games = [{"gameType": 2, "gameDate": day} for i, day in enumerate(days) if i % 2 == offset]
        dump(f"sched/sched_{team}.json", {"games": games})


def row(team, name, pos, rate, inj=""):
    return f"{team}|{name}|{pos}|{inj}|{rate:.2f}|{rate:.2f}|10|50|2026-11-01|{sum(map(ord, name))}|ONTEAM"


FORWARDS = {f"Forward {c}": 2.2 - i * 0.02 for i, c in enumerate("ABCDEFGHIJ")}
DEFENSEMEN = {f"Defense {c}": 1.7 - i * 0.02 for i, c in enumerate("ABCDE")}
MINE = {**{k: ("C", "AAA", v) for k, v in FORWARDS.items()}, **{k: ("D", "BBB", v) for k, v in DEFENSEMEN.items()},
        "Star Center": ("C", "AAA", 3.0), "Spare One": ("C", "BBB", 1.5), "Spare Two": ("C", "BBB", 1.5),
        "Spare Three": ("C", "AAA", 1.4), "Spare Four": ("C", "AAA", 1.4), "Spare Five": ("C", "AAA", 1.4)}
THEIRS = {"Good Wing": ("L", "AAA", 2.6), "Top Defense": ("D", "BBB", 2.4)}
FREE = {"Free Defense": ("D", "BBB", 1.8), "Free Spare": ("C", "BBB", 1.5), "Free Star": ("C", "BBB", 2.0)}
GOALIES = {"Goalie One": "AAA", "Goalie Two": "BBB"}
POS = lambda p: "D" if p == "D" else "F"
DEAL = "offer-1:Star Center:Good Wing,Top Defense:Spare One"


def league_rows():
    return ([row("FA", n, POS(p), r) for n, (p, _, r) in FREE.items()]
            + [row(3, n, POS(p), r) for n, (p, _, r) in THEIRS.items()]
            + [row(4, n, POS(p), r) for n, (p, _, r) in MINE.items()]
            + [row(4, n, "G", 0) for n in GOALIES])


class PricingScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        build_model_data(cls.root / "data", {**MINE, **THEIRS, **FREE}, GOALIES)
        cls.env = dict(os.environ, FHOCKEY_MODEL_DATA=str(cls.root / "data"), FHOCKEY_TEAM_ID="4")
        cls.league = cls.root / "league.txt"
        cls.league.write_text("\n".join(league_rows()) + "\n")

    def tool(self, script, *args):
        return subprocess.run([sys.executable, "-I", str(REPO_ROOT / script), str(self.league), *args], env=self.env,
                              capture_output=True, text=True, timeout=120)

    def impact(self, add, drop, *deals, extra=()):
        r = self.tool("trades/offer_impact.py", "--json", "--add", add, "--drop", drop, *(deals or [DEAL]), *extra)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_a_move_that_overlaps_the_deal_cuts_its_numbers(self):
        # the deal brings in a defenseman, so adding one first leaves him less room
        o = self.impact("Free Defense", "Spare Two")["offers"][0]
        self.assertLess(o["after"]["reg"], o["before"]["reg"])
        self.assertGreater(sum(o["after"]["without_deal"]), sum(o["before"]["without_deal"]))

    def test_swapping_equal_bench_players_changes_nothing(self):
        o = self.impact("Free Spare", "Spare Two")["offers"][0]
        for key in ("reg", "playoffs", "p"):
            self.assertAlmostEqual(o["before"][key], o["after"][key], places=6)
        self.assertEqual(o["before"]["robust"], o["after"]["robust"])

    def test_the_named_drop_is_forced(self):
        named = self.impact("Free Spare", "Spare Two")["offers"][0]["before"]["reg"]
        other = self.impact("Free Spare", "Spare Two", "x:Star Center:Good Wing,Top Defense:Forward A")["offers"][0]["before"]["reg"]
        self.assertNotAlmostEqual(named, other)

    def test_before_matches_the_owners_tools(self):
        """The numbers the owner sees come from dropcheck.py and trade_eval.py. Before-move numbers must be those."""
        before = self.impact("Free Spare", "Spare Two")["offers"][0]["before"]
        r = self.tool("trades/dropcheck.py", "3:Star Center:Good Wing,Top Defense", "Spare One")
        self.assertEqual(r.returncode, 0, r.stderr)
        m = re.search(r"model +([+-][\d.]+)/ *([+-][\d.]+) +espn +([+-][\d.]+)/ *([+-][\d.]+) +avg +([+-][\d.]+)/ *([+-][\d.]+)"
                      r" +stress +([+-][\d.]+)/ *([+-][\d.]+)", re.sub(r"([+-]) +", r"\1", r.stdout.replace("/ ", "/")))
        self.assertTrue(m, r.stdout)
        got = [before["reg"], before["playoffs"], *before["espn"], *before["avg"], *before["stress"]]
        for mine, theirs in zip(got, map(float, m.groups())):
            self.assertAlmostEqual(mine, theirs, places=1)

        trade = self.root / "trade.txt"
        lines = [f"MINE|{n}|{POS(p)}|" for n, (p, _, _) in MINE.items()] + [f"MINE|{n}|G|" for n in GOALIES]
        lines += [f"THEIRS|{n}|{POS(p)}|" for n, (p, _, _) in THEIRS.items()]
        lines += ["GIVE|Star Center", "GET|Good Wing", "GET|Top Defense", "DROP|Spare One"]
        trade.write_text("\n".join(lines) + "\n")
        r = subprocess.run([sys.executable, "-I", str(REPO_ROOT / "model" / "trade_eval.py"), str(trade)], env=self.env,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        m = re.search(r"me: reg ([+-][\d.]+) \| playoffs ([+-][\d.]+) \| P\(helps\) (\d+)%", r.stdout)
        self.assertTrue(m, r.stdout)
        self.assertAlmostEqual(before["reg"], float(m[1]), places=1)
        self.assertAlmostEqual(before["playoffs"], float(m[2]), places=1)
        self.assertEqual(round(before["p"] * 100), int(m[3]))

    def test_return_dates_change_the_numbers(self):
        hurt = self.root / "hurt.txt"
        hurt.write_text(self.league.read_text().replace("|Star Center|F||", "|Star Center|F|IR|"))
        run = lambda *extra: subprocess.run(
            [sys.executable, "-I", str(REPO_ROOT / "trades" / "offer_impact.py"), str(hurt), "--json", "--add", "Free Spare",
             "--drop", "Spare Two", DEAL, *extra], env=self.env, capture_output=True, text=True, timeout=120)
        a = json.loads(run().stdout)["offers"][0]["before"]["reg"]
        soon = (dt.date.today() + dt.timedelta(days=1)).isoformat()
        b = json.loads(run("--inj", f"Star Center={soon}").stdout)["offers"][0]["before"]["reg"]
        self.assertGreater(a, b)  # trading away a star costs more if the star is back soon

    def test_several_offers_are_each_priced(self):
        a = self.impact("Free Defense", "Spare Two", DEAL, "offer-2:Star Center:Good Wing:")["offers"]
        self.assertEqual([o["label"] for o in a], ["offer-1", "offer-2"])
        self.assertEqual(a[1]["drop"], [])

    def test_a_player_with_no_nhl_data_is_named(self):
        self.league.write_text(self.league.read_text() + row("FA", "Mystery Rookie", "F", 1.5) + "\n")
        self.addCleanup(self.league.write_text, "\n".join(league_rows()) + "\n")
        self.assertIn("Mystery Rookie", self.impact("Mystery Rookie", "Spare Two")["no_nhl_data"])

    def test_bad_input_fails_loudly(self):
        self.assertNotEqual(self.tool("trades/offer_impact.py", "--add", "Free Spare", "--drop", "Nobody", DEAL).returncode, 0)
        self.assertNotEqual(self.tool("trades/offer_impact.py", "--add", "Nobody", "--drop", "Spare Two", DEAL).returncode, 0)
        self.assertNotEqual(self.tool("trades/offer_impact.py", "--add", "Free Spare", "--drop", "Spare Two",
                                      "x:Star Center:Nobody:").returncode, 0)

    def test_the_text_report_reads_right(self):
        r = self.tool("trades/offer_impact.py", "--add", "Free Defense", "--drop", "Spare Two", DEAL)
        self.assertEqual(r.returncode, 0, r.stderr)
        for word in ("move: +Free Defense -Spare Two", "before", "after", "change", "the move by itself"):
            self.assertIn(word, r.stdout)


class PriceTest(GmCase):
    def price(self, runner):
        return offers.price(self.cfg, ["4|A|F||2.00|2.00|10|50|2026-11-01|1|ONTEAM"], "A", "B", ["x:A:B:"], runner=runner)

    def test_a_failure_raises(self):
        done = lambda code, out="", err="": lambda cmd, **kw: subprocess.CompletedProcess(cmd, code, stdout=out, stderr=err)
        with self.assertRaisesRegex(offers.OfferCheckError, "exit 1: boom"):
            self.price(done(1, err="boom"))
        with self.assertRaisesRegex(offers.OfferCheckError, "not JSON"):
            self.price(done(0, out="garbage"))

    def test_a_timeout_raises(self):
        def slow(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw["timeout"])

        with self.assertRaisesRegex(offers.OfferCheckError, "timed out"):
            self.price(slow)

    def test_the_command(self):
        self.cfg.data["gm"]["return_dates"] = {"Hurt Guy": "2026-11-20"}
        self.cfg.data["model_data_dir"] = "/somewhere/data"
        seen = {}

        def runner(cmd, **kw):
            seen.update(cmd=cmd, env=kw["env"], timeout=kw["timeout"], league=Path(cmd[3]).read_text())
            return subprocess.CompletedProcess(cmd, 0, stdout='{"offers": []}', stderr="")

        self.assertEqual(self.price(runner), {"offers": []})
        self.assertEqual(seen["cmd"][1:3], ["-I", str(REPO_ROOT / "trades" / "offer_impact.py")])
        self.assertEqual(seen["cmd"][-2:], ["--inj", "Hurt Guy=2026-11-20"])
        self.assertEqual(seen["env"]["FHOCKEY_TEAM_ID"], "4")
        self.assertEqual(seen["env"]["FHOCKEY_MODEL_DATA"], "/somewhere/data")
        self.assertEqual(seen["timeout"], 120)
        self.assertIn("4|A|F||", seen["league"])
        self.assertEqual(list(self.cfg.state_dir.glob("offer-check-*")), [])  # the temp file is gone


class RealPricerTest(GmCase):
    """The whole path, from the fake ESPN through the real script, with model data built from the fixture's players."""

    def setUp(self):
        super().setUp()
        players = FakeESPN()._all_players()
        skaters, goalies = {}, {}
        for x in players.values():
            p = x["player"]
            if p.get("defaultPositionId") == 5:
                goalies[p["fullName"]] = "AAA"
            else:
                skaters[p["fullName"]] = ("D" if p.get("defaultPositionId") == 4 else "C", "AAA" if x["id"] % 2 else "BBB", 1.8)
        data = self.env.root / "model-data"
        build_model_data(data, skaters, goalies)
        self.cfg.data["model_data_dir"] = str(data)
        self.pricer = offers.price

    def test_the_real_script_prices_the_fixture_offers(self):
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        msg = text(sent, "gm")
        self.assertNotIn("could not price", msg)
        self.assertEqual(code, 0, msg)
        self.assertTrue("ADDED +Walt Whiskey" in msg or "HELD for Ethan's OK, +Walt Whiskey" in msg, msg)

    def test_missing_model_data_means_no_move(self):
        self.cfg.data["model_data_dir"] = str(self.env.root / "nowhere")
        code, sent, _ = self.run_gm(FakeClaude(envelope(plan([move()]))))
        self.assertEqual(code, 1)
        self.assertEqual(self.adds(), [])
        self.assertIn("could not price it against the live offers", text(sent, "gm"))


class SharedNameTest(unittest.TestCase):
    """Two NHL players can share a name (Elias Pettersson, forward and defenseman): each keeps his own value."""

    def test_trade_eval_values_each_by_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skaters = {**{k: ("C", "AAA", v) for k, v in FORWARDS.items()},
                       **{k: ("D", "BBB", v) for k, v in DEFENSEMEN.items()}, "Other Wing": ("L", "AAA", 1.8)}
            build_model_data(root / "data", skaters, GOALIES)
            # a second "Defense A" who is a forward, scoring far more
            f = root / "data" / "skater_summary_20262027_early.json"
            rows = json.loads(f.read_text())
            twin = dict(next(r for r in rows if r["skaterFullName"] == "Defense A"), playerId=999, positionCode="C",
                        assists=25.0, teamAbbrevs="AAA")
            f.write_text(json.dumps(rows + [twin]))
            for rep, extra in (("realtime", {"hits": 0, "blockedShots": 0}), ("timeonice", {"ppTimeOnIcePerGame": 0})):
                g = root / "data" / f"skater_{rep}_20262027_early.json"
                g.write_text(json.dumps(json.loads(g.read_text()) + [dict(playerId=999, **extra)]))
            env = dict(os.environ, FHOCKEY_MODEL_DATA=str(root / "data"))
            values = {}
            for pos in ("D", "F"):
                trade = root / "trade.txt"
                lines = [f"MINE|{n}|F|" for n in FORWARDS] + [f"MINE|{n}|D|" for n in DEFENSEMEN if n != "Defense A"]
                lines += [f"MINE|Defense A|{pos}|", "GIVE|Defense A", "GET|Other Wing"]
                trade.write_text("\n".join(lines) + "\n")
                r = subprocess.run([sys.executable, "-I", str(REPO_ROOT / "model" / "trade_eval.py"), str(trade)],
                                   env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stderr)
                values[pos] = float(re.search(r"GIVE Defense A ([\d.]+)", r.stdout)[1])
            self.assertAlmostEqual(values["D"], DEFENSEMEN["Defense A"], places=2)
            self.assertAlmostEqual(values["F"], 2.5, places=2)
