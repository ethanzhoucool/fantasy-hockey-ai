"""Every NHL regular-season game since 2021-22, parsed to compact rows, from the NHL's public api-web feed.

Standard library + curl only, because the service refreshes with it daily. One JSON file per game in
<data>/raw/<season>/<gameId>.json: {"g": game, "s": [skater rows], "k": [goalie rows], "x": [shot attempts]}.
Resumable: a finished game already on disk is skipped. Requests are paced, and the run stops on repeated errors.
Usage: python3 -I quant/fetch_games.py [season ...]        (default: the current season only)"""
import concurrent.futures as cf
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("FHOCKEY_QUANT_DATA") or f"{HERE}/data"
API = "https://api-web.nhle.com/v1"
CURRENT = "20262027"
TEAMS_NOW = ("ANA BOS BUF CAR CBJ CGY CHI COL DAL DET EDM FLA LAK MIN MTL NJD NSH NYI NYR OTT PHI PIT SEA SJS STL TBL "
             "TOR UTA VAN VGK WPG WSH").split()
WORKERS = 5
MIN_GAP = 0.14  # seconds between request starts, over all workers

_lock, _next, _errors = threading.Lock(), [0.0], [0]


def get(path):
    for attempt in range(4):
        with _lock:
            wait = _next[0] - time.time()
            _next[0] = max(time.time(), _next[0]) + MIN_GAP
        if wait > 0:
            time.sleep(wait)
        r = subprocess.run(["curl", "-s", "--compressed", "--max-time", "40", "-w", "\n%{http_code}", f"{API}/{path}"],
                           capture_output=True)
        body, _, code = r.stdout.rpartition(b"\n")
        if code == b"200":
            return json.loads(body)
        if code == b"404":
            return None
        with _lock:
            _errors[0] += 1
            if _errors[0] > 200:
                raise SystemExit("too many errors from the NHL API; stopping")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{path}: HTTP {code!r}")


def secs(t):
    m, s = (t or "0:0").split(":")
    return int(m) * 60 + int(s)


def strength(code, home):
    """situationCode "1551" = away goalie, away skaters, home skaters, home goalie -> (own skaters, other skaters,
    other goalie in net) from the event owner's side."""
    if not code or len(code) != 4:
        return 5, 5, 1
    ag, a, h, hg = map(int, code)
    return (h, a, ag) if home else (a, h, hg)


def parse(box, pbp):
    hid, aid = box["homeTeam"]["id"], box["awayTeam"]["id"]
    ab = {hid: box["homeTeam"]["abbrev"], aid: box["awayTeam"]["abbrev"]}
    last = (box.get("gameOutcome") or {}).get("lastPeriodType") or (box.get("periodDescriptor") or {}).get("periodType")
    game = {"id": box["id"], "season": str(box["season"]), "date": box["gameDate"], "start": box.get("startTimeUTC"),
            "home": ab[hid], "away": ab[aid], "hs": box["homeTeam"].get("score"), "as": box["awayTeam"].get("score"),
            "hsog": box["homeTeam"].get("sog"), "asog": box["awayTeam"].get("sog"), "last": last}
    names = {p["playerId"]: f"{p['firstName']['default']} {p['lastName']['default']}" for p in pbp.get("rosterSpots") or []}
    ppp, shp, ppg, ppsa, xs = {}, {}, {}, {}, []
    for e in pbp.get("plays") or []:
        k, d = e.get("typeDescKey"), e.get("details") or {}
        if k not in ("goal", "shot-on-goal", "missed-shot", "blocked-shot"):
            continue
        if (e.get("periodDescriptor") or {}).get("periodType") == "SO":
            continue
        own = d.get("eventOwnerTeamId")
        me, them, net = strength(e.get("situationCode"), own == hid)
        shooter = d.get("scoringPlayerId") or d.get("shootingPlayerId")
        # skaters on the ice, not counting an extra attacker for a pulled goalie, decide the strength
        code = e.get("situationCode") or "1551"
        my_net = int(code[3] if own == hid else code[0]) if len(code) == 4 else 1
        adv = (me - (0 if my_net else 1)) - (them - (0 if net else 1))
        if adv > 0:
            ppsa[shooter] = ppsa.get(shooter, 0) + 1
        if k == "goal":
            for who in (d.get("scoringPlayerId"), d.get("assist1PlayerId"), d.get("assist2PlayerId")):
                if who:
                    box_ = ppp if adv > 0 else shp if adv < 0 else None
                    if box_ is not None:
                        box_[who] = box_.get(who, 0) + 1
        per = (e.get("periodDescriptor") or {}).get("number") or 0
        xs.append([shooter, d.get("goalieInNetId"), ab.get(own), {"goal": "G", "shot-on-goal": "S", "missed-shot": "M",
                   "blocked-shot": "B"}[k], d.get("xCoord"), d.get("yCoord"), d.get("shotType"), adv, net,
                   per, secs(e.get("timeInPeriod")), d.get("blockingPlayerId")])
    skaters, goalies = [], []
    for side, tid, other in (("homeTeam", hid, aid), ("awayTeam", aid, hid)):
        t = (box.get("playerByGameStats") or {}).get(side) or {}
        for p in (t.get("forwards") or []) + (t.get("defense") or []):
            i = p["playerId"]
            skaters.append({"p": i, "n": names.get(i) or p["name"]["default"], "t": ab[tid], "o": ab[other],
                            "h": int(tid == hid), "pos": p.get("position"), "g": p.get("goals") or 0,
                            "a": p.get("assists") or 0, "ppp": ppp.get(i, 0), "shp": shp.get(i, 0),
                            "ppg": p.get("powerPlayGoals") or 0, "sog": p.get("sog") or 0, "hit": p.get("hits") or 0,
                            "blk": p.get("blockedShots") or 0, "toi": secs(p.get("toi")), "sh": p.get("shifts") or 0,
                            "pim": p.get("pim") or 0, "ppsa": ppsa.get(i, 0)})
        for p in t.get("goalies") or []:
            i, toi = p["playerId"], secs(p.get("toi"))
            goalies.append({"p": i, "n": names.get(i) or p["name"]["default"], "t": ab[tid], "o": ab[other],
                            "h": int(tid == hid), "st": int(bool(p.get("starter"))), "toi": toi,
                            "ga": p.get("goalsAgainst") or 0, "sv": p.get("saves") or 0,
                            "sa": p.get("shotsAgainst") or 0, "dec": p.get("decision")})
        ran = [k for k in goalies if k["t"] == ab[tid] and k["toi"] > 0]
        # a shutout belongs to a goalie who played the whole game alone (shootout goals don't count against him)
        for k in ran:
            k["so"] = int(len(ran) == 1 and k["ga"] == 0)
    return {"g": game, "s": skaters, "k": goalies, "x": xs}


def current_ids(season):
    """Finished regular-season games so far, plus the full schedule written to <data>/schedule_<season>.json."""
    sched = {}
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for d in ex.map(lambda t: get(f"club-schedule-season/{t}/{season}"), TEAMS_NOW):
            for g in (d or {}).get("games") or []:
                if g.get("gameType") == 2:
                    sched[g["id"]] = {"id": g["id"], "date": g["gameDate"], "start": g.get("startTimeUTC"),
                                      "home": g["homeTeam"]["abbrev"], "away": g["awayTeam"]["abbrev"],
                                      "state": g.get("gameState")}
    if len(sched) < 1000:
        raise SystemExit(f"only {len(sched)} games in the schedule; keeping what we have")
    out = sorted(sched.values(), key=lambda g: (g["date"], g["id"]))
    tmp = f"{DATA}/schedule_{season}.json.tmp"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, f"{DATA}/schedule_{season}.json")
    return [g["id"] for g in out if g["state"] in ("OFF", "FINAL")]


def one(season, gid):
    f = f"{DATA}/raw/{season}/{gid}.json"
    if os.path.exists(f):
        return 0
    box = get(f"gamecenter/{gid}/boxscore")
    if not box or box.get("gameState") not in ("OFF", "FINAL"):
        return 0
    pbp = get(f"gamecenter/{gid}/play-by-play")
    if not pbp:
        return 0
    row = parse(box, pbp)
    if len(row["s"]) < 30:
        raise RuntimeError(f"{gid}: only {len(row['s'])} skaters")
    json.dump(row, open(f + ".tmp", "w"), separators=(",", ":"))
    os.replace(f + ".tmp", f)
    return 1


def main():
    for season in sys.argv[1:] or [CURRENT]:
        os.makedirs(f"{DATA}/raw/{season}", exist_ok=True)
        ids = current_ids(season) if season == CURRENT else [int(season[:4]) * 1000000 + 20000 + i for i in range(1, 1313)]
        new = bad = 0
        with cf.ThreadPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(one, season, i): i for i in ids}
            for f in cf.as_completed(futs):
                try:
                    new += f.result()
                except Exception as e:
                    bad += 1
                    print(f"  {futs[f]}: {e}", flush=True)
        have = len([x for x in os.listdir(f"{DATA}/raw/{season}") if x.endswith(".json")])
        print(f"{dt.datetime.now():%H:%M:%S} {season}: {new} new, {bad} failed, {have}/{len(ids)} on disk", flush=True)


if __name__ == "__main__":
    main()
