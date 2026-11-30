"""E: issue 247 — the R7 / R9 measures that pass only because the difference is within the variation width: the values."""
import gzip, json
exec(open(__file__.replace("width.py", "r789.py")).read().split('for f in ("r0"')[0])
for f in ("r0", "r0min", "cb", "bas"):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); rows = d["rows"]; me = d["config"]["name"]
    for row in ("R7", "R9"):
        for k, m in rows[row]["measures"].items():
            w, sp = m.get("worst"), m.get("spread") or {}
            if m["status"] != "PASS" or not isinstance(w, dict): continue
            for o, v in w.items():
                if o == me or w[me] <= v: continue
                width = max(x for x in (sp.get(o), sp.get("_mine")) if x is not None)
                R = d["runs"]; N = int(k.split("|N")[1])
                vals = {nm: [x for x in [None] if x] for nm in ()}
                print("%-6s %s %-18s mine %.5g > %-15s %.5g by %.2g (%.2g%% of the value) | width %.3g (mine %.3g, theirs %.3g)" % (f, row, k, w[me], o, v, w[me] - v, 100 * (w[me] - v) / v, width, sp.get("_mine") or float("nan"), sp.get(o) or float("nan")))
