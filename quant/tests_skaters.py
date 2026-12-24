"""Run: .venv/bin/python -m quant.tests_skaters   (needs the game files on disk; about half a minute)"""
import os
import tempfile
import time

import numpy as np

from quant import evaluate, panel
from quant.skaters import COMP, W, SkaterModel


def main():
    S = panel.SEASONS
    data = panel.load(tuple(S[:4]))
    m = SkaterModel().fit(S[:3], data)
    season, origin = S[3], "2025-01-05"
    a = m.predict(season, origin, data)

    # no leakage: deleting or corrupting everything from the origin on changes nothing
    cut = tuple(d[d.date < origin] for d in data)
    b = m.predict(season, origin, cut)
    assert a.equals(b), "the forecast depends on games on or after the origin"

    # fit ignores seasons it wasn't given
    m2 = SkaterModel().fit(S[:3], panel.load(tuple(S[:3])))
    assert np.allclose(m2.predict(season, origin, data).mu_ros, a.mu_ros)

    # shape and sanity
    want = ["n", "t", "isD", "gp", "mu_ros", "mu_week", "tau", "sigma"]
    assert list(a.columns[:8]) == want and set(COMP) <= set(a.columns) and a.index.is_unique
    assert np.isfinite(a[want[2:] + COMP].values.astype(float)).all()
    ok = (a[COMP] > 0).all(axis=1) & (a.mu_ros > .1)
    assert np.allclose(sum(W[c] * a[c] for c in COMP)[ok], a.mu_ros[ok]), "components don't add up to mu"

    # save / load
    f = os.path.join(tempfile.mkdtemp(), "m.json")
    m.save(f)
    assert np.allclose(SkaterModel.load(f).predict(season, origin, data).mu_ros, a.mu_ros)

    # game multiplier: average spot is 1, a soft opponent at home beats a hard one away
    assert abs(m.game_multiplier(0., .5, 0, m.b2b_rate, m.b2b_rate) - 1) < 1e-9
    assert m.game_multiplier(.1, 1) > 1 > m.game_multiplier(-.1, 0, b2b=1)

    # beats the simple blend on rows from a season it never saw
    t = evaluate.targets(data[0], season, origin)
    y, w = t.ros, t.ros_n
    new = evaluate.score(a.mu_ros.reindex(t.p).values, y, w)["rmse"]
    old = evaluate.score(evaluate.blend_baseline(data[0], season, origin).reindex(t.p).values, y, w)["rmse"]
    assert new < old, (new, old)

    # live speed
    t0 = time.time()
    m.predict(panel.CURRENT, "2099-01-01")
    assert time.time() - t0 < 60
    print(f"ok: rmse {new:.3f} vs blend {old:.3f}; live predict {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
