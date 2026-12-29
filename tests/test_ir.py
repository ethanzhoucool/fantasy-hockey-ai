"""The GM's IR moves: who may go in and come out, what is sent to ESPN, and what happens when a step fails."""
import copy
import unittest

from fhockey import gm
from fhockey.espn import EspnError
from fhockey.state import load_state

from .helpers import MIN
from .test_gm import JON, KAI, WALT, XAVI, FakeClaude, GmCase, envelope, plan
from .test_watch import text

VIC = (1301, "Vic Victor")
ARI = (1001, "Ari Alpha")
RAY = (1106, "Ray Romeo")


def mv(add=None, drop=None, to_ir=None, from_ir=None, why="because"):
    out = {"why": why}
    for part, who in (("add", add), ("drop", drop), ("to_ir", to_ir), ("from_ir", from_ir)):
        out[f"{part}_id"], out[f"{part}_name"] = who or (None, None)
    return out


class IrCase(GmCase):
    def setUp(self):
        super().setUp()
        self.clear_offers()
        self.entries = self.espn.team4["roster"]["entries"]

    def fill_up(self):
        """The fixture has 21 active players: a 22nd leaves no open spot."""
        e = copy.deepcopy(self.espn.roster_player(JON[0]))
        e["playerId"] = e["playerPoolEntry"]["player"]["id"] = 1099
        e["playerPoolEntry"]["player"]["fullName"] = "Zed Zulu"
        self.entries.append(e)

    def status(self, who, inj, slot=None):
        e = self.espn.roster_player(who[0])
        e["playerPoolEntry"]["player"]["injuryStatus"] = inj
        if slot is not None:
            e["lineupSlotId"] = slot

    def empty_ir(self):
        self.entries[:] = [e for e in self.entries if e["playerId"] != VIC[0]]

    def go(self, *moves, **kw):
        return self.run_gm(FakeClaude(envelope(plan(moves))), **kw)

    def sent(self):
        """The writes except the lineup re-run that follows them."""
        out = [p["body"] for p in self.espn.posts]
        return [(b["type"], [(i["type"], i["playerId"], i.get("toLineupSlotId")) for i in b["items"]]) for b in out]

    def refused(self, m, why, **kw):
        before = len(self.espn.posts)
        _, sent, _ = self.go(m, **kw)
        self.assertEqual(len(self.espn.posts), before, "nothing may be written")
        self.assertIn("rejected", text(sent, "gm"))
        self.assertIn(why, text(sent, "gm"))


class StashTest(IrCase):
    def setUp(self):
        super().setUp()
        self.empty_ir()
        self.fill_up()

    def test_hurt_player_goes_in_and_the_add_needs_no_drop(self):
        self.status(ARI, "OUT")  # a star over the core floor: he can't be dropped, but he can be stashed
        code, sent, _ = self.go(mv(add=WALT, to_ir=ARI))
        self.assertEqual(code, 0)
        self.assertEqual(self.sent()[:2], [("ROSTER", [("LINEUP", ARI[0], 8)]), ("FREEAGENT", [("ADD", WALT[0], None)])])
        self.assertIn("ADDED +Walt Whiskey, Ari Alpha to IR", text(sent, "gm"))

    def test_only_a_player_who_is_out_goes_in(self):
        for inj in ("ACTIVE", "DAY_TO_DAY", "SUSPENSION"):
            self.status(ARI, inj)
            self.refused(mv(add=WALT, to_ir=ARI), "only a player who is out can go to the IR slot")

    def test_not_once_his_game_has_started(self):
        self.status(ARI, "OUT")
        game = self.env.view().games()[self.espn.roster_player(ARI[0])["playerPoolEntry"]["player"]["proTeamId"]]
        self.refused(mv(add=WALT, to_ir=ARI), "his game has started", now=game + MIN)

    def test_a_failed_ir_move_stops_the_add(self):
        self.status(ARI, "OUT")
        self.espn.post_status, self.espn.post_body = 409, {"messages": ["no"]}
        code, sent, _ = self.go(mv(add=WALT, to_ir=ARI))
        self.assertEqual(code, 1)
        self.assertEqual(self.adds(), [])
        self.assertIn("FAILED", text(sent, "gm"))

    def test_a_failed_add_says_the_ir_move_went_through(self):
        self.status(ARI, "OUT")
        real = gm.writes

        def second_fails(*a):
            (ir, add) = real(*a)

            def boom():
                raise EspnError("gone")
            return [ir, ("add", boom)]
        gm.writes = second_fails
        self.addCleanup(setattr, gm, "writes", real)
        code, sent, _ = self.go(mv(add=WALT, to_ir=ARI))
        self.assertEqual(code, 1)
        self.assertIn("Ari Alpha is in the IR slot, but the add failed", text(sent, "gm"))
        self.assertTrue(load_state(self.cfg)["lineup_dirty"])

    def test_a_dry_run_writes_nothing(self):
        self.status(ARI, "OUT")
        _, sent, _ = self.go(mv(add=WALT, to_ir=ARI), dry_run=True)
        self.assertEqual(self.espn.posts, [])

    def test_no_waiver_claim_without_a_drop(self):
        self.status(ARI, "OUT")
        self.refused(mv(add=XAVI, to_ir=ARI), "a waiver claim needs a drop")

    def test_an_add_alone_needs_an_open_spot(self):
        self.refused(mv(add=WALT), "no open roster spot")
        self.entries[:] = [e for e in self.entries if e["playerId"] != 1099]
        self.go(mv(add=WALT))
        self.assertEqual([[i["type"] for i in b["items"]] for b in self.adds()], [["ADD"]])

    def test_the_weekly_limit_still_holds(self):
        self.status(ARI, "OUT")
        self.cfg["rules"]["weekly_add_limit"] = 2  # the fixture has used 2
        self.refused(mv(add=WALT, to_ir=ARI), "weekly limit: 2/2")


class ReturnTest(IrCase):
    def test_taken_slot_and_still_hurt(self):
        self.status(ARI, "OUT")
        self.refused(mv(add=WALT, to_ir=ARI), "the IR slot is taken")
        self.refused(mv(from_ir=VIC), "is still INJURY_RESERVE")
        self.refused(mv(from_ir=ARI), "is not in the IR slot")

    def test_back_into_an_open_spot(self):
        self.status(VIC, "ACTIVE")
        _, sent, _ = self.go(mv(from_ir=VIC))
        self.assertEqual(self.sent()[0], ("ROSTER", [("LINEUP", VIC[0], 7)]))
        self.assertIn("IR MOVE Vic Victor back from IR", text(sent, "gm"))

    def test_an_open_spot_means_nobody_is_dropped(self):
        self.status(VIC, "ACTIVE")
        self.refused(mv(from_ir=VIC, drop=JON), "nobody has to be dropped")

    def test_full_roster_drops_someone_in_the_same_request(self):
        self.fill_up()
        self.status(VIC, "ACTIVE")
        self.refused(mv(from_ir=VIC), "no open roster spot")
        _, sent, _ = self.go(mv(from_ir=VIC, drop=JON))
        self.assertEqual(self.sent()[0], ("ROSTER", [("LINEUP", VIC[0], 7), ("DROP", JON[0], None)]))
        self.assertIn("Vic Victor back from IR, -Jon Juliet", text(sent, "gm"))
        self.assertEqual(self.adds(), [], "it costs no add")

    def test_the_drop_follows_the_usual_rules(self):
        self.fill_up()
        self.status(VIC, "ACTIVE")
        self.refused(mv(from_ir=VIC, drop=ARI), "core floor")
        self.cfg["gm"]["max_season_loss"] = -10000
        self.refused(mv(from_ir=VIC, drop=JON), "pts over the")

    def test_it_works_with_no_adds_left(self):
        self.cfg["rules"]["weekly_add_limit"] = 2
        self.status(VIC, "ACTIVE")
        self.go(mv(from_ir=VIC))
        self.assertEqual(self.sent()[0][0], "ROSTER")

    def test_two_players_trade_places(self):
        self.fill_up()
        self.status(VIC, "DAY_TO_DAY")
        self.status(ARI, "OUT")
        self.go(mv(from_ir=VIC, to_ir=ARI))
        kind, items = self.sent()[0]
        self.assertEqual(items[0], ("LINEUP", ARI[0], 8))
        self.assertEqual(items[-1][:2], ("LINEUP", VIC[0]))

    def test_come_back_then_add_in_one_run(self):
        self.status(VIC, "ACTIVE")
        _, sent, _ = self.go(mv(from_ir=VIC), mv(add=WALT))  # Vic takes the only open spot
        self.assertEqual(self.adds(), [])
        self.assertIn("no open roster spot", text(sent, "gm"))

    def test_odd_combinations_are_refused(self):
        for m in (mv(), mv(drop=JON), mv(add=WALT, drop=JON, to_ir=ARI), mv(add=WALT, from_ir=VIC)):
            self.refused(m, "not a kind of move")


class ItemsTest(unittest.TestCase):
    """Where a player coming back sits. ESPN refuses a sixth bench player."""

    def row(self, i, pos, slot, locked=False):
        return {"id": i, "pos": pos, "slot": slot, "locked": locked}

    def full(self, less, bench_pos="F"):
        rows = [self.row(100 * s + k, {3: "F", 4: "D", 5: "G", 6: "F"}[s], s) for s, n in gm.CAP.items() for k in range(n - (s == less))]
        return rows + [self.row(700 + k, bench_pos, 7) for k in range(5)]

    def to(self, items):
        return [(i["playerId"], i["fromLineupSlotId"], i["toLineupSlotId"]) for i in items or []]

    def test_places(self):
        self.assertEqual(self.to(gm.return_items(self.full(3)[:-1], "F", 1)), [(1, 8, 7)])
        self.assertEqual(self.to(gm.return_items(self.full(3), "F", 1)), [(1, 8, 3)])
        self.assertEqual(self.to(gm.return_items(self.full(6), "D", 1)), [(1, 8, 6)])
        self.assertEqual(self.to(gm.return_items(self.full(4, "D"), "F", 1)), [(700, 7, 4), (1, 8, 7)])
        self.assertIsNone(gm.return_items(self.full(4, "F"), "G", 1))


class WatchAndBriefTest(IrCase):
    def test_a_used_up_week_does_not_keep_him_waiting(self):
        self.cfg["rules"]["weekly_add_limit"] = 2
        go = lambda: gm.watch_step(self.cfg, {}, self.env.view(), {}, gm.now_ms(), True, False, spawn=lambda *a, **k: None)
        self.assertEqual(go(), "no adds left this week")
        self.status(VIC, "ACTIVE")
        self.assertNotEqual(go(), "no adds left this week")

    def test_brief(self):
        b = gm.ir_brief(gm.my_players(self.env.view()))
        self.assertEqual((b["slot_free"], b["open_roster_spots"], b["ready_to_come_back"]), (False, 1, []))
        self.assertEqual([r["name"] for r in b["in_ir"]], ["Vic Victor"])


if __name__ == "__main__":
    unittest.main()
