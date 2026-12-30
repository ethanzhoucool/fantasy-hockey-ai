import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fhockey import quant_link

PLAYER = {"id": 7, "fullName": "Test Skater", "eligibleSlots": [3], "proTeamId": 1, "injuryStatus": "ACTIVE",
          "ownership": {"percentOwned": 50.0}, "stats": [{"seasonId": 2027, "appliedTotal": 9.0, "secret": 1}]}



class Cfg(dict):
    quant_python = Path("python")


def view(teams=2, free=150):
    client = SimpleNamespace(
        all_rosters=lambda: {"teams": [{"id": t, "owners": ["{MEMBER-ID}"], "name": "Manager Name", "roster": {"entries": [
            {"lineupSlotId": 3, "playerPoolEntry": {"player": dict(PLAYER, id=t)}}]}} for t in range(1, teams + 1)]},
        free_agents=lambda sp, limit, statuses, slot_ids=None: {"players": [
            {"status": "WAIVERS", "waiverProcessDate": 5, "player": dict(PLAYER, id=100 + i)} for i in range(free)]},
        settings=lambda: {"settings": {"scheduleSettings": {"matchupPeriodCount": 23}}},
        matchup=lambda: {"schedule": [{"matchupPeriodId": 1, "home": {"teamId": 1, "totalPoints": 3.5}}]})
    return SimpleNamespace(
        client=client, late=lambda: True, now=1, cur=10, mp=2, team_id=1, cfg=Cfg(rules={"weekly_add_limit": 7}, gm={"return_dates": {"Hurt Guy": "2026-12-31"}}),
        settings={"matchupPeriods": {"1": [1]}}, schedule=SimpleNamespace(games={}, opp={}, abbrev={}, day=lambda sp: {1: 1, 2: 99}),
        budget=lambda: SimpleNamespace(committed=3), pending_trade_ids=lambda: {9})


class SnapshotTest(unittest.TestCase):
    def test_keeps_what_the_engine_needs_and_nothing_about_managers(self):
        s = quant_link.snapshot(view(), blocked={8, 7})
        self.assertEqual((s["blocked"], s["schedSettings"]), ([7, 8], {"matchupPeriodCount": 23}))
        self.assertEqual((s["sp"], s["adds_used"], s["add_limit"], s["in_trades"]), (10, 3, 7, [9]))
        self.assertEqual(s["return_dates"], {"Hurt Guy": "2026-12-31"})
        self.assertEqual(s["locked"], [1])  # team 1's game has started, team 2's hasn't
        self.assertTrue(s["late"])
        self.assertEqual(s["rosters"][1][0]["slot"], 3)
        self.assertEqual(len(s["available"]), 150)  # the goalie list repeats them: counted once
        self.assertEqual((s["available"][0]["status"], s["available"][0]["waiver_date"]), ("WAIVERS", 5))
        self.assertEqual(s["schedule"][0]["home"]["pts"], 3.5)
        text = json.dumps(s)
        for private in ("MEMBER-ID", "Manager Name", "secret"):
            self.assertNotIn(private, text)

    def test_refuses_to_overwrite_with_a_broken_read(self):
        with self.assertRaises(ValueError):
            quant_link.write_snapshot(view(free=3), "/nonexistent/league.json")


class PlanTest(unittest.TestCase):
    MOVE = {"add": "5", "add_n": "New Guy", "drop": "6", "drop_n": "Old Guy", "points_week": 1.23456, "points_season": 9.0,
            "d_win_week": 0.0, "d_title_if_held": 0.01, "gain_shrunk": 0.9, "sd": 0.8, "clears": True, "why": "better", "gain": 1}

    def plan(self, ts=1, code=0, missing=0):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "out").mkdir()

            def runner(cmd, **kw):
                (data / "out" / "decision.json").write_text(json.dumps({
                    "ts": ts, "games_missing": missing, "threshold": 0.5, "moves": [self.MOVE], "alternatives": [self.MOVE] * 9,
                    "week_plan": [{"date": "2026-12-26", "add_n": "New Guy", "drop_n": "Old Guy"}]}))
                return subprocess.CompletedProcess(cmd, code, stderr="Traceback\nValueError: broken\n")
            with mock.patch.multiple(quant_link, DATA=data, SNAPSHOT=data / "league.json", ready=lambda c: True):
                return quant_link.plan(view(), runner=runner)

    def test_plan_is_slim_with_real_ids(self):
        p = self.plan()
        self.assertEqual((p["moves_today"][0]["add"], p["moves_today"][0]["points_week"]), (5, 1.235))
        self.assertNotIn("gain", p["moves_today"][0])
        self.assertEqual((len(p["alternatives"]), p["week_plan"]), (6, ["2026-12-26: New Guy for Old Guy"]))

    def test_no_plan_from_a_failed_run_or_an_old_answer(self):
        with self.assertRaisesRegex(quant_link.EngineError, "ValueError: broken"):
            self.plan(code=1)
        with self.assertRaisesRegex(quant_link.EngineError, "no answer for this roster"):
            self.plan(ts=0)

    def test_no_plan_from_old_game_data(self):
        with self.assertRaisesRegex(quant_link.EngineError, "40 finished games are missing"):
            self.plan(missing=40)

    def test_not_ready_without_the_simulator_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            for f in ("models/skaters.json", "models/goalies.json", "models/avail.json", "out/sim_params.json"):
                with mock.patch.object(quant_link, "DATA", data):
                    self.assertFalse(quant_link.ready(SimpleNamespace(quant_python=Path(__file__))))
                (data / f).parent.mkdir(exist_ok=True)
                (data / f).write_text("{}")
            with mock.patch.object(quant_link, "DATA", data):
                self.assertTrue(quant_link.ready(SimpleNamespace(quant_python=Path(__file__))))
