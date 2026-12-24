"""One backtest protocol for every forecaster, so numbers can be compared.

Origins: every 14 days from Nov 1 to Mar 1. A forecaster sees only games before the origin. Targets, per player who
played at least 1 of his team's last 10 games:
  week  mean fantasy points per game over the next 7 days (>= 1 game)
  ros   mean fantasy points per game from the origin to season end (>= 10 games)
TUNE on DEV seasons with walk-forward training (fit only on earlier seasons). TEST (2025-26) and LIVE (2026-27 to date)
are reported once, at the end, and never used to pick anything."""
import numpy as np
import pandas as pd

from quant import panel

DEV, TEST, LIVE = ["20222023", "20232024", "20242025"], "20252026", "20262027"


def origins(season, last=None):
    y = int(season[:4])
    d = [x.strftime("%Y-%m-%d") for x in pd.date_range(f"{y}-11-01", f"{y+1}-03-01", freq="14D")]
    return [x for x in d if last is None or x <= last]


def targets(games, season, origin, min_ros=10):
    """games: skater-game (or goalie-start) rows with p, t, date, fp, season. Index = player id."""
    s = games[games.season == season]
    past, fut = s[s.date < origin], s[s.date >= origin]
    team_dates = {t: sorted(d.unique())[-10:] for t, d in past.groupby("t").date}
    lastrow = past.groupby("p").tail(1).set_index("p")
    act = [p for p, t, d in zip(lastrow.index, lastrow.t, lastrow.date) if d >= team_dates[t][0]]
    wk = fut[fut.date < (pd.Timestamp(origin) + pd.Timedelta(days=7)).strftime("%Y-%m-%d")].groupby("p").fp
    ro = fut.groupby("p").fp
    out = pd.DataFrame({"week": wk.mean(), "week_n": wk.size(), "ros": ro.mean(), "ros_n": ro.size()}).reindex(act)
    out[["week_n", "ros_n"]] = out[["week_n", "ros_n"]].fillna(0)
    out.loc[out.ros_n < min_ros, "ros"] = np.nan
    out.insert(0, "origin", origin); out.insert(0, "season", season)
    return out.rename_axis("p").reset_index()


def score(pred, y, w):
    """Games-weighted MAE, RMSE, bias, weighted correlation."""
    ok = np.isfinite(pred) & np.isfinite(y) & (w > 0)
    p, y, w = np.asarray(pred)[ok], np.asarray(y)[ok], np.asarray(w, float)[ok]
    W = w.sum(); e = p - y
    mp, my = (w*p).sum()/W, (w*y).sum()/W
    cov = (w*(p-mp)*(y-my)).sum()/W
    return {"n": int(len(p)), "mae": float((w*abs(e)).sum()/W), "rmse": float(((w*e*e).sum()/W)**.5),
            "bias": float((w*e).sum()/W), "corr": float(cov/(((w*(p-mp)**2).sum()/W)*((w*(y-my)**2).sum()/W))**.5)}


def pair_acc(pred, y, w, rel=1.3, gap=.15, min_w=20):
    """Share of fantasy-relevant pairs ordered correctly when the forecasts differ by at least `gap`."""
    pred, y, w = map(np.asarray, (pred, y, w))
    ok = np.isfinite(pred) & np.isfinite(y) & (w >= min_w) & (pred >= rel)
    p, y = pred[ok], y[ok]
    dp, dy = p[:, None]-p[None], y[:, None]-y[None]
    m = np.triu(np.ones_like(dp, bool), 1) & (abs(dp) >= gap)
    return float((np.sign(dp[m]) == np.sign(dy[m])).mean()) if m.any() else float("nan")


def paired_gain(e_new, e_old, group, B=2000, seed=0):
    """Mean reduction in absolute error with a 95% interval, resampling whole players (their origins aren't independent)."""
    d = pd.DataFrame({"d": np.asarray(e_old)-np.asarray(e_new), "g": np.asarray(group)}).dropna().groupby("g").d.agg(["sum", "size"])
    rng = np.random.default_rng(seed); S, N = d["sum"].values, d["size"].values
    i = rng.integers(0, len(S), (B, len(S)))
    b = S[i].sum(1)/N[i].sum(1)
    return float(S.sum()/N.sum()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def blend_baseline(games, season, origin, k=25):
    """The GM's simple blend: w*season average + (1-w)*last season (>=20 GP) or 1.3, w = gp/(gp+k)."""
    i = panel.SEASONS.index(season)
    cur = games[(games.season == season) & (games.date < origin)].groupby("p").fp.agg(["mean", "size"])
    last = games[games.season == panel.SEASONS[i-1]].groupby("p").fp.agg(["mean", "size"]) if i else cur.iloc[:0]
    prior = last["mean"].where(last["size"] >= 20).reindex(cur.index).fillna(1.3)
    w = cur["size"]/(cur["size"]+k)
    return w*cur["mean"] + (1-w)*prior
