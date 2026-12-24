"""Daily lineup rule: 9 F, 5 D, 1 UTIL (any skater), 2 G, picked by expected points BEFORE the games are played.

Exact, not a heuristic. Skater slots form a transversal matroid, so taking players in order of value and keeping
each one that still fits maximises total value; with these slots that reduces to: the 9 best F, the 5 best D, then
the best skater left over. Goalies are a separate top-2. tests_sim.py checks it against brute force.

`starters` does this for thousands of simulated days at once. Each draw differs only in who is available, so players
are sorted by value once and a running count per position decides who starts."""
import numpy as np

SLOTS = {"F": 9, "D": 5, "U": 1, "G": 2}


def starters(pos, value, plays, bench_negative=True, slots=SLOTS):
    """pos: k position letters; value: k pregame expected fp; plays: bool (k, n), who dresses in each draw.
    Returns bool (k, n): who is in the lineup. With bench_negative nobody with a negative expected score starts
    (in practice only goalies); without it a goalie always starts if there is a slot."""
    pos, value, plays = np.asarray(pos), np.asarray(value, float), np.asarray(plays, bool)
    out = np.zeros_like(plays)
    ok = value >= 0 if bench_negative else np.ones(len(value), bool)
    order = np.argsort(-value, kind="stable")

    def take(rows, avail, cap):
        """First `cap` available rows in every draw."""
        return avail if len(rows) <= cap else avail & (np.cumsum(avail, 0, dtype=np.int16) <= cap)

    rest = []
    for q in "FD":
        r = order[(pos[order] == q) & ok[order]]
        a = plays[r]
        s = take(r, a, slots[q])
        out[r] = s
        if len(r) > slots[q]:                       # only then can someone be left over for UTIL
            rest.append((r, a & ~s))
    if rest and slots["U"]:
        r = np.concatenate([x[0] for x in rest]); a = np.concatenate([x[1] for x in rest])
        o = np.argsort(-value[r], kind="stable")
        out[r[o]] |= take(r, a[o], slots["U"])
    r = order[(pos[order] == "G") & ok[order]]
    out[r] = take(r, plays[r], slots["G"])
    return out


def optimal(players, bench_negative=True):
    """One day. players: [(id, pos, value)] of those with a game -> (ids started, total value)."""
    if not players:
        return [], 0.0
    ids, pos, v = zip(*players)
    s = starters(pos, v, np.ones((len(ids), 1), bool), bench_negative)[:, 0]
    return [i for i, x in zip(ids, s) if x], float(np.asarray(v, float)[s].sum())
