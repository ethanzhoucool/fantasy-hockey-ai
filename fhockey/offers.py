"""Live trade offers and the Opus GM: price each offer with and without a move, and hold a move that hurts one.

An offer can be accepted at any moment, and its numbers were checked against the roster at the time. A move made while
it is live changes the deal the owner approved, without asking. So before a move (gm.apply_plan):

  1. Build a small league file from fresh ESPN reads, with this run's earlier moves already made.
  2. trades/offer_impact.py prices every live offer on that roster and with this move made.
  3. judge() compares the two. A move that hurts an offer is held: it isn't made, and it goes to the owner.

If an offer can't be priced, the move isn't made. Which offers count: anything the owner sent or already accepted, since
it can still happen whatever we think of it now, and any received offer that clears the bar. A received offer under the
bar isn't going to be taken, so there is nothing to protect.
"""
import json
import os
import subprocess
import sys
import tempfile

from . import tools
from .config import REPO_ROOT
from .league import trade_outcomes, trade_status

SCRIPT = REPO_ROOT / "trades" / "offer_impact.py"
FA_ROWS = 60  # the sim only looks at free agents to fill a roster a deal leaves short


class OfferCheckError(Exception):
    pass


def clears_bar(n):
    """The trade bar in AGENTS.md: regular season >= +15, playoffs >= 0, P(helps) >= 0.75, and robust."""
    return n["reg"] >= 15 and n["playoffs"] >= 0 and n["p"] >= 0.75 and n["robust"]


def sides(t, me):
    """Who goes where in a proposal, as player ids. The named drop is its own item and isn't a traded player."""
    items = t.get("items") or []
    return {
        "give": [i["playerId"] for i in items if i.get("fromTeamId") == me and i.get("type") != "DROP"],
        "get": [i["playerId"] for i in items if i.get("toTeamId") == me],
        "drop": [i["playerId"] for i in items if i.get("fromTeamId") == me and i.get("type") == "DROP"],
        "partner": next((x for i in items if i.get("type") != "DROP"
                         for x in (i.get("fromTeamId"), i.get("toTeamId")) if x and x != me), None),
    }


def live(view, back):
    trades = view.pending_trades(back)
    outcomes = trade_outcomes(view.tx_range(back))
    return [dict(sides(t, view.team_id), id=t.get("id"), mine=t.get("teamId") == view.team_id,
                 accepted=trade_status(t, outcomes) == "ACCEPTED") for t in trades]


def league_rows(view, x, done, offers):
    """(rows in `snapshot` format, {player id: name}). Free agents come first because the sim looks players up by name
    and the last row wins, so a free agent who shares a name can't replace someone on a roster."""
    client, cur, season = view.client, view.cur, view.cfg.season
    row = lambda team, p, status="ONTEAM": tools.snapshot_row(team, p, status, season)
    mine = {e["playerPoolEntry"]["player"]["id"]: e["playerPoolEntry"]["player"] for e in view.roster_entries}
    # ESPN's roster can lag, so this run's moves count as done. A claim isn't done until it wins in waiver order.
    for d in done:
        if d["kind"] != "WAIVER":
            mine.pop(d["drop_id"], None)
    made = [d for d in done if d["kind"] == "FREEAGENT"]
    in_offers = {pid for o in offers for pid in o["give"] + o["get"] + o["drop"]}
    need = sorted((in_offers | {d["add_id"] for d in made}) - set(mine))
    found = {y["id"]: y["player"] for y in client.players_by_id(need, cur).get("players") or [] if y.get("player")}
    for d in made:
        mine.setdefault(d["add_id"], found.get(d["add_id"]))
    missing = [pid for pid in need if pid not in found]
    if missing:
        raise OfferCheckError(f"ESPN doesn't know player(s) {missing}")
    gets = {pid: o["partner"] for o in offers for pid in o["get"]}
    taken = set(mine) | set(gets) | {x["id"]}
    rows = [row("FA", y["player"], y.get("status")) for y in client.free_agents(cur, limit=FA_ROWS).get("players") or []
            if y.get("player") and y.get("id") not in taken]
    rows.append(row("FA", x["player"], x.get("status")))
    rows += [row(team if team is not None else "?", found[pid]) for pid, team in gets.items()]
    rows += [row(view.team_id, p) for p in mine.values()]
    names = {pid: p.get("fullName") for pid, p in {**found, **mine, x["id"]: x["player"]}.items()}
    return rows, names


def price(cfg, rows, add, drop, deals, runner=subprocess.run):
    """offer_impact.py's answer for the league file `rows`. Anything short of a clean answer raises."""
    g = cfg["gm"]
    cfg.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    dates = [f"{name}={day}" for name, day in (g["return_dates"] or {}).items()]
    env = dict(os.environ, FHOCKEY_TEAM_ID=str(cfg.team_id), FHOCKEY_MODEL_DATA=str(cfg.model_data_dir))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", prefix="offer-check-", dir=cfg.state_dir) as f:
        f.write("# " + tools.SNAPSHOT_COLUMNS + "\n" + "\n".join(rows) + "\n")
        f.flush()
        cmd = [sys.executable, "-I", str(SCRIPT), f.name, "--json", "--add", add, "--drop", drop, *deals]
        try:
            r = runner(cmd + (["--inj", *dates] if dates else []), capture_output=True, text=True, env=env,
                       timeout=g["offer_check_timeout_seconds"])
        except subprocess.TimeoutExpired:
            raise OfferCheckError(f"timed out after {g['offer_check_timeout_seconds']} s") from None
    if r.returncode:
        raise OfferCheckError(f"exit {r.returncode}: {(r.stderr or '').strip()[-200:]}")
    try:
        return json.loads(r.stdout)
    except (TypeError, ValueError):
        raise OfferCheckError("output was not JSON") from None


def judge(offer, before, after, earlier, limits):
    """(why the move must wait, this offer's total cut so far with this move in it). The cut adds up across moves and
    runs, so several small moves can't wear a deal down one at a time."""
    earlier = earlier or {}
    total = {"reg": earlier.get("reg", 0) + before["reg"] - after["reg"],
             "playoffs": earlier.get("playoffs", 0) + before["playoffs"] - after["playoffs"],
             "p": earlier.get("p", 0) + before["p"] - after["p"]}
    cleared = clears_bar(before)
    if not (offer["mine"] or offer["accepted"] or cleared):
        return [], total
    why = []
    if cleared and not clears_bar(after):
        why.append("takes it under the trade bar")
    if any(total[k] >= limits[k] for k in limits):
        why.append(f"cuts it by {total['reg']:.1f}/{total['playoffs']:.1f}, P {100 * total['p']:.0f} pts"
                   + (" counting earlier moves during this offer" if earlier else ""))
    return why, total


def _numbers(n):
    pair = lambda x: f"{x[0]:+.1f}/{x[1]:+.1f}"
    return (f"{n['reg']:+.1f}/{n['playoffs']:+.1f}, P {100 * n['p']:.0f}%, ESPN {pair(n['espn'])}, avg {pair(n['avg'])}, "
            f"stress {pair(n['stress'])}{'' if n['robust'] else ', FRAGILE'}")


def describe(offer, names, before, after, why):
    """One line for the owner: the deal, its numbers before and after, and what the move does in each world."""
    who = lambda ids: " + ".join(str(names[i]) for i in ids) or "nobody"
    deal = f"give {who(offer['give'])}, get {who(offer['get'])}" + (f", drop {who(offer['drop'])}" if offer["drop"] else "")
    kind = "accepted trade" if offer["accepted"] else "my live offer" if offer["mine"] else "offer to me"
    change = lambda k: sum(after[k]) - sum(before[k])
    return (f"{kind} ({deal}) goes from {_numbers(before)} to {_numbers(after)}: {'; '.join(why)}. The move by itself is "
            f"{change('without_deal'):+.1f} if the deal doesn't happen, {change('with_deal'):+.1f} if it does")


def check(view, m, x, done, cuts, back, pricer=price):
    """{"hold": lines for the owner (empty = go ahead), "cuts": each live offer's total cut if the move is made}."""
    offers = live(view, back)
    if not offers:
        return {"hold": [], "cuts": {}}
    rows, names = league_rows(view, x, done, offers)
    add, drop = names[m["add_id"]], names[m["drop_id"]]
    label = lambda ids: ",".join(names[i] for i in ids)
    deals = [f"{o['id']}:{label(o['give'])}:{label(o['get'])}:{label(o['drop'])}" for o in offers]
    answer = pricer(view.cfg, rows, add, drop, deals)
    priced = {o["label"]: o for o in answer["offers"]}
    limits = view.cfg["gm"]["offer_cut_limits"]
    hold, totals = [], {}
    blind = sorted({add, drop} & set(answer.get("no_nhl_data") or []))
    if blind:
        hold.append(f"no NHL data for {', '.join(blind)}, so the sim can't price this move against the live offers")
    for o in offers:
        before, after = priced[o["id"]]["before"], priced[o["id"]]["after"]
        why, totals[o["id"]] = judge(o, before, after, cuts.get(o["id"]), limits)
        if why:
            hold.append(describe(o, names, before, after, why))
    return {"hold": hold, "cuts": totals}
