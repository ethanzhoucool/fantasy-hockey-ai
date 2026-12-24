"""Shared data layer: every module reads games through here so fantasy points and "as of" cuts mean one thing.

  sk, gk, gm, sh = load()      # skater-games, goalie-games, games, shot attempts (pandas)
Dates are game dates (strings "YYYY-MM-DD"). "As of D" means games with date < D: a forecast made on the morning of D."""
import datetime as dt
import functools
import glob
import json
import os
import unicodedata

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("FHOCKEY_QUANT_DATA") or f"{HERE}/data"
SEASONS = ["20212022", "20222023", "20232024", "20242025", "20252026", "20262027"]
CURRENT = SEASONS[-1]


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return s.lower().replace(".", "").replace("-", " ").strip()


def skater_fp(d):
    return 2 * d.g + d.a + .5 * d.ppp + .5 * d.shp + .1 * d.sog + .1 * d.hit + .5 * d.blk


def goalie_fp(d):
    return 4 * (d.dec == "W") - 2 * d.ga + .2 * d.sv + 3 * d.so + 1 * (d.dec == "O")


def _raw(season):
    for f in sorted(glob.glob(f"{DATA}/raw/{season}/*.json")):
        yield json.load(open(f))


def _build(season):
    S, K, G, X = [], [], [], []
    for r in _raw(season):
        g = r["g"]
        key = {"gid": g["id"], "season": season, "date": g["date"]}
        G.append({**g, "gid": g["id"], "season": season})
        S += [{**key, **x} for x in r["s"]]
        K += [{**key, **x} for x in r["k"]]
        X += [(g["id"], season, g["date"], *x) for x in r["x"]]
    sk, gk, gm = pd.DataFrame(S), pd.DataFrame(K), pd.DataFrame(G)
    sh = pd.DataFrame(X, columns="gid season date shooter goalie team res x y type adv net per sec blocker".split())
    sk = sk[sk.toi > 0].copy()
    sk["fp"], sk["isD"] = skater_fp(sk), (sk.pos == "D").astype(int)
    gk = gk.copy()
    gk["fp"] = np.where(gk.toi > 0, goalie_fp(gk), 0.0)
    return sk, gk, gm, sh


@functools.lru_cache(maxsize=2)
def load(seasons=None):
    """Cached per season as parquet; rebuilt when the number of raw games changes."""
    out = [[], [], [], []]
    for s in seasons or SEASONS:
        n = len(glob.glob(f"{DATA}/raw/{s}/*.json"))
        if not n:
            continue
        base = f"{DATA}/panel/{s}_{n}"
        if not os.path.exists(f"{base}_sh.parquet"):
            os.makedirs(f"{DATA}/panel", exist_ok=True)
            for f in glob.glob(f"{DATA}/panel/{s}_*"):
                if not f.startswith(base + "_") and not f.endswith(".tmp"):
                    os.path.exists(f) and os.remove(f)
            for df, k in zip(_build(s), ("sk", "gk", "gm", "sh")):
                tmp = f"{base}_{k}.{os.getpid()}.tmp"  # per process: two may build at once
                df.to_parquet(tmp)
                os.replace(tmp, f"{base}_{k}.parquet")
        for box, k in zip(out, ("sk", "gk", "gm", "sh")):
            box.append(pd.read_parquet(f"{base}_{k}.parquet"))
    return tuple(pd.concat(b, ignore_index=True).sort_values(["date", "gid"], kind="stable").reset_index(drop=True) for b in out)


def schedule(season=CURRENT):
    """Every regular-season game with date/home/away, played or not. Only for facts known in advance."""
    f = f"{DATA}/schedule_{season}.json"
    if os.path.exists(f):
        return pd.DataFrame(json.load(open(f))).rename(columns={"id": "gid"})
    gm = load()[2]
    return gm[gm.season == season][["gid", "date", "start", "home", "away"]].reset_index(drop=True)


def freshness(asof):
    """{"through": date of the last game we have, "due": date of the last finished one, "games_missing": games before asof we lack}.
    A past game the NHL doesn't call finished counts as missing for 5 days; after that it was postponed."""
    gm, sched = load((CURRENT,))[2], schedule()
    past = sched[sched.date < asof]
    done = past.state.isin(["OFF", "FINAL"])
    recent = past.date >= (dt.date.fromisoformat(asof) - dt.timedelta(days=5)).isoformat()
    return {"through": str(gm.date.max()), "due": str(past.date[done].max()),
            "games_missing": int(((done | recent) & ~past.gid.isin(set(gm.gid))).sum())}
