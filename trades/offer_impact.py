"""What one add and drop does to live trade offers: each offer's numbers on today's roster and with the move made.

  python3 -I offer_impact.py league.txt --add "Add Name" --drop "Drop Name" "label:Give A,Give B:Get A,Get B[:Named Drop]" ...
      [--json] [--inj Name=YYYY-MM-DD ...]

Same sim, valuations and stress as robust.py and dropcheck.py, with the offer's named drop forced, plus P(helps) from
trade_eval.py. `label` is only echoed back. The Opus GM (fhockey/offers.py) runs this before a move while an offer is
live and decides from the --json output; this script only prices."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
league_file = args.pop(0)
inj = []
if "--inj" in args:
    i = args.index("--inj"); inj = args[i + 1:]; args = args[:i]
as_json = "--json" in args
if as_json: args.remove("--json")

def take(flag):
    i = args.index(flag); args.pop(i)
    return args.pop(i)

add, drop = take("--add"), take("--drop")
sys.argv = ["robust.py", league_file] + (["--inj"] + inj if inj else [])
src = open(os.path.join(HERE, "robust.py")).read().split("for partner, give, get in deals:")[0]
g = {"__file__": os.path.join(HERE, "robust.py"), "__name__": "r"}; exec(compile(src, "robust.py", "exec"), g)
make, season, fit, rows, shift, info, MY_TEAM = (g[k] for k in ("make", "season", "fit", "rows", "shift", "info", "MY_TEAM"))
p_helps, UNKNOWN = g["g"]["p_helps"], g["g"]["UNKNOWN"]  # robust.py keeps trade_eval.py's own namespace in its `g`

before_names = [r[1] for r in rows if r[0] == MY_TEAM]
if drop not in before_names: sys.exit(f"{drop} is not on team {MY_TEAM} in {league_file}")
if add not in info: sys.exit(f"{add} is not in {league_file}")
after_names = [n for n in before_names if n != drop] + [add]

def sim(names, give, get, named, view, stress=False):
    """(season without the deal, season with it), each (regular season, playoffs)."""
    mine = [make(n, view) for n in names]
    gets = [make(n, view) for n in get]
    fa = [make(r[1], view) for r in rows if r[0] == "FA" and r[2] != "G" and not r[3] and r[1] not in names]
    if stress:
        gets = [dict(p, v=p["v"] - 0.15 if p["pos"] != "G" else p["v"], back=shift(p["back"], 14)) for p in gets]
        mine = [dict(p, back=shift(p["back"], -7)) if p["n"] in give and p["back"] else p for p in mine]
    return season(fit(mine, fa)), season(fit([p for p in mine if p["n"] not in give | named] + gets, fa))

def price(names, give, get, named):
    base, new, views = None, None, {}
    for view in ("model", "espn", "avg"):
        b, n = sim(names, give, get, named, view)
        views[view] = (n[0] - b[0], n[1] - b[1])
        if view == "model": base, new = b, n
    b, n = sim(names, give, get, named, "model", stress=True)
    stress = (n[0] - b[0], n[1] - b[1])
    mine, gets = [make(x, "model") for x in names], [make(x, "model") for x in get]
    fa = [make(r[1], "model") for r in rows if r[0] == "FA" and r[2] != "G" and not r[3] and r[1] not in names]
    after_deal = fit([p for p in mine if p["n"] not in give | named] + gets, fa)
    wins = sum(a + c > 0 for a, c in views.values())
    return {"reg": views["model"][0], "playoffs": views["model"][1],
            "p": p_helps(fit(mine, fa), [p for p in mine if p["n"] in give] + gets, after_deal),
            "espn": views["espn"], "avg": views["avg"], "stress": stress, "robust": wins >= 2 and sum(stress) > 0,
            "without_deal": base, "with_deal": new}

out = []
for deal in args:
    label, give, get, *named = deal.split(":")
    give, get, named = set(give.split(",")), get.split(","), set(n for n in named if n)
    out.append({"label": label, "give": sorted(give), "get": get, "drop": sorted(named),
                "before": price(before_names, give, get, named), "after": price(after_names, give, get, named)})
result = {"add": add, "drop": drop, "offers": out, "no_nhl_data": sorted(set(UNKNOWN))}

if as_json:
    print(json.dumps(result))
else:
    pair = lambda x: f"{x[0]:+5.1f}/{x[1]:+5.1f}"
    row = lambda x: (f"model {x['reg']:+5.1f}/{x['playoffs']:+5.1f}  P {x['p']:4.0%}  espn {pair(x['espn'])}  avg {pair(x['avg'])}"
                     f"  stress {pair(x['stress'])}  {'ROBUST' if x['robust'] else 'FRAGILE'}")
    print(f"move: +{add} -{drop}")
    for o in out:
        a, b = o["before"], o["after"]
        print(f"offer {o['label']}: give {' + '.join(o['give'])} | get {' + '.join(o['get'])}"
              + (f" | drop {' + '.join(o['drop'])}" if o["drop"] else ""))
        print(f"  before  {row(a)}")
        print(f"  after   {row(b)}")
        print(f"  change  {b['reg'] - a['reg']:+5.1f}/{b['playoffs'] - a['playoffs']:+5.1f}  P {100 * (b['p'] - a['p']):+.0f} pts")
        alone = [(b[k][0] - a[k][0], b[k][1] - a[k][1]) for k in ("without_deal", "with_deal")]
        print(f"  the move by itself: {pair(alone[0])} if the deal doesn't happen, {pair(alone[1])} if it does")
    if UNKNOWN: print("WARNING no NHL data for: " + ", ".join(sorted(set(UNKNOWN))))
