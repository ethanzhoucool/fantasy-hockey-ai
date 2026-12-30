"""Hands the league's current state to the quant engine (quant/), which has no ESPN access of its own.

The snapshot is private (rosters, scores) and lands in quant/data/, which git ignores. No cookies, member ids, names of
managers or messages are written."""
import os
import subprocess

from .config import REPO_ROOT
from .state import read_json, write_json

DATA = REPO_ROOT / "quant" / "data"
SNAPSHOT = DATA / "league_live.json"  # league.json is the research copy, with the season's transactions
STAT_KEYS = ("seasonId", "scoringPeriodId", "statSourceId", "statSplitTypeId", "appliedTotal", "appliedAverage")
OPEN = ("FREEAGENT", "WAIVERS")


def _player(p, **more):
    own = p.get("ownership") or {}
    return {**more, "id": p["id"], "name": p.get("fullName"), "slots": p.get("eligibleSlots"), "proTeam": p.get("proTeamId"),
            "inj": p.get("injuryStatus"), "own": own.get("percentOwned"), "chg": own.get("percentChange"),
            "started": own.get("percentStarted"),
            "stats": [{k: s.get(k) for k in STAT_KEYS} for s in p.get("stats") or []]}


def snapshot(view, pool=700, goalies=80, forbid=None, **limits):
    """Everything quant/ needs to know about the league right now, read through the view's client.
    limits: id lists the plan must respect: protected (can't be dropped), fresh (added, not played for us yet),
    blocked (can't be added). forbid: ESPN free-agent entries -> {drop id: [add ids]} the owner's rules refuse."""
    c = view.client
    rosters = {t["id"]: [_player(e["playerPoolEntry"]["player"], slot=e.get("lineupSlotId"))
                         for e in (t.get("roster") or {}).get("entries") or []] for t in c.all_rosters().get("teams") or []}
    free, entries = {}, {}
    for limit, slots in ((pool, None), (goalies, [5])):  # goalies again on their own: few make the first list
        for x in c.free_agents(view.cur, limit=limit, statuses=OPEN, slot_ids=slots).get("players") or []:
            if x.get("player") and x["player"]["id"] not in entries:
                entries[x["player"]["id"]] = x
                free[x["player"]["id"]] = _player(x["player"], status=x.get("status"), waiver_date=x.get("waiverProcessDate"))
    side = lambda s: {"team": s.get("teamId"), "pts": s.get("totalPoints"), "bySp": s.get("pointsByScoringPeriod")}
    schedule = [{"mp": s.get("matchupPeriodId"), "winner": s.get("winner"), "tier": s.get("playoffTierType"),
                 **{k: side(s[k]) for k in ("home", "away") if s.get(k)}} for s in c.matchup().get("schedule") or []]
    budget = view.budget()
    periods = ((c.settings().get("settings") or {}).get("scheduleSettings") or {}).get("matchupPeriodCount")
    today = view.schedule.day(view.cur)
    return {"late": view.late(), "locked": sorted(t for t, ms in today.items() if ms and ms <= view.now), **{k: sorted(v) for k, v in limits.items()},
            "forbidden": forbid(list(entries.values())) if forbid else {}, "schedSettings": {"matchupPeriodCount": periods}, "ts": view.now, "sp": view.cur, "mp": view.mp, "teamId": view.team_id, "adds_used": budget.committed,
            "add_limit": view.cfg["rules"]["weekly_add_limit"], "in_trades": sorted(view.pending_trade_ids()),
            "return_dates": (view.cfg.get("gm") or {}).get("return_dates") or {}, "matchupPeriods": view.settings.get("matchupPeriods"), "rosters": rosters, "available": list(free.values()),
            "schedule": schedule, "tx": [],
            "sched_sp": {"games": view.schedule.games, "opp": view.schedule.opp, "abbrev": view.schedule.abbrev}}


def write_snapshot(view, path=None, **limits):
    snap = snapshot(view, **limits)
    if len(snap["rosters"]) < 2 or len(snap["available"]) < 100:
        raise ValueError(f"league snapshot looks wrong: {len(snap['rosters'])} teams, {len(snap['available'])} free agents")
    write_json(path or SNAPSHOT, snap)
    return snap


def ready(cfg):
    """Its Python, the three fitted models and the simulator's parameters are all there."""
    return cfg.quant_python.exists() and all((DATA / f).exists() for f in (
        "models/skaters.json", "models/goalies.json", "models/avail.json", "out/sim_params.json"))


STALE_GAMES = 20  # about two busy nights: the daily refresh has failed more than once

MOVE_KEYS = ("add", "add_n", "drop", "drop_n", "points_week", "points_season", "d_win_week", "d_title_as_planned", "d_title_if_held", "gain_shrunk", "sd",
             "clears", "why")


class EngineError(Exception):
    """The engine gave no usable answer."""


def plan(view, runner=subprocess.run, timeout=600, **limits):
    """The engine's answer for today: {"moves_today", "week_plan", "alternatives", ...}, or EngineError with the reason.
    It never acts: the GM weighs it against the news, and check_move still has the last word."""
    out = DATA / "out" / "decision.json"
    snap = write_snapshot(view, **limits)
    r = runner([str(view.cfg.quant_python), "-W", "ignore", "-m", "quant.decide"], cwd=str(REPO_ROOT), capture_output=True,
               text=True, timeout=timeout, env=dict(os.environ))
    if r.returncode:
        raise EngineError(((r.stderr or "").strip().splitlines() or [f"exit {r.returncode}"])[-1])
    d = read_json(out)
    if not d or d.get("ts") != snap["ts"]:  # an old answer is about an old roster
        raise EngineError("no answer for this roster")
    if d.get("games_missing", 0) > STALE_GAMES:
        raise EngineError(f"game data ends {d.get('through')}, {d['games_missing']} finished games are missing")

    def row(x):
        y = {k: round(x[k], 3) if isinstance(x[k], float) else x[k] for k in MOVE_KEYS if k in x}
        if not x.get("drop"):
            y["drop_n"] = "an open spot"
        return dict(y, add=int(x["add"]), drop=int(x["drop"]) if x.get("drop") else None)
    return {"moves_today": [row(x) for x in d["moves"]], "bar": d["threshold"],
            "week_plan": [f"{x['date']}: {x['add_n']} for {'an open spot' if x.get('drop', 0) is None else x['drop_n']}" for x in d["week_plan"]],
            "open_spots": d.get("open_spots", 0), "game_data_through": d.get("through"),
            "ir_stash": [x.get("why") or x.get("player_n") for x in d.get("ir") or []],
            "alternatives": [row(x) for x in d["alternatives"][:6]]}
