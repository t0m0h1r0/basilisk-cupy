"""#633 の記録を、E の線（#482 7687969699・7688071090）から自前で読み直す（読みの段のコードは使わない）。引数：記録の置き場。"""
import json, sys, math
import numpy as np
D = sys.argv[1]
rec = json.load(open(D + "/g2_cost.json")); S = json.load(open(D + "/g2_cost_states.json"))["states"]
rd = json.load(open(D + "/g2_cost_read.json"))
rows = {(r["form"], r["cell"], r["C"]): r for r in rec["rows"]}
Cs = [0.25, 0.125, 0.0625, 0.03125]
cells = sorted({r["cell"] for r in rec["rows"]})
def st(f, c, C):
    for k in ("%s|%s|%g" % (f, c, C),):
        if k in S: return np.array(S[k], dtype=float)
    raise KeyError((f, c, C))
def rich(a, b): return b + (b - a) / 3.0
out = {}
for c in cells:
    lim = {}
    for f in ("A1", "Q8", "P"):
        x = {C: st(f, c, C) for C in Cs}
        xh = rich(x[0.0625], x[0.03125]); u = np.linalg.norm(xh - rich(x[0.125], x[0.0625]))
        e = {C: np.linalg.norm(x[C] - xh) for C in Cs}
        lim[f] = (xh, u, e, {C: u <= 0.1 * e[C] for C in Cs})
    umin = min([lim[f][2][C] for f in lim for C in Cs if lim[f][3][C]] or [math.inf])
    ra = max(np.linalg.norm(lim[f][0] - lim[g][0]) for f in lim for g in lim if f < g)
    for Cs_ in (0.125, 0.0625, 0.03125):
        key = (c, Cs_)
        if ra > 0.1 * umin: out[key] = ("共通の極限が無い", ra, 0.1 * umin); continue
        if not lim["P"][3][Cs_]: out[key] = ("参照", ra, 0.1 * umin); continue
        es = lim["P"][2][Cs_]
        br = {}
        for f in lim:
            br[f] = None
            for i, C in enumerate(Cs):
                if lim[f][3][C] and lim[f][2][C] <= es:
                    if i == 0: br[f] = ("out", None, rows[(f, c, C)]["lu_unknowns"], C)
                    else:
                        Cp = Cs[i - 1]
                        if not lim[f][3][Cp]: br[f] = ("ref", None, rows[(f, c, C)]["lu_unknowns"], C)
                        else:
                            o = math.log(lim[f][2][Cp] / lim[f][2][C]) / math.log(Cp / C)
                            br[f] = ("ord" if o < 1.5 else "ok", rows[(f, c, Cp)]["lu_unknowns"], rows[(f, c, C)]["lu_unknowns"], C)
                    break
        words = {}
        for opp in ("Q8", "P"):
            a, b = br["A1"], br[opp]
            if a is None or b is None: words[opp] = "届かない"; continue
            if a[0] not in ("ok", "out") or b[0] not in ("ok", "out"): words[opp] = "読めない"; continue
            lo = (a[1] or 0.0) / b[2]; hi = a[2] / b[1] if b[1] else math.inf
            words[opp] = "優位" if hi < 1 else ("劣位" if lo > 1 else "決まらない")
        out[key] = (words, [br[f][3] if br[f] else None for f in ("A1", "Q8", "P")])
mine = {k: v for k, v in out.items()}
theirs = {(r["cell"], r["estar_C"]): r for r in rd["table"]}
bad = 0
for k, v in mine.items():
    t = theirs[k]["word"]
    if isinstance(v[0], str):
        ok = all(t[o].startswith("読めない") and (v[0] in t[o]) for o in ("Q8", "P"))
    else:
        ok = all((v[0][o] == t[o]) or (v[0][o] == "読めない" and t[o].startswith("読めない")) for o in ("Q8", "P"))
    if not ok: bad += 1; print("相違", k, v[0], t)
print("行", len(mine), "相違", bad)
from collections import Counter
print(Counter((v[0] if isinstance(v[0], str) else tuple(sorted(v[0].items()))) for v in mine.values()))
print("--- pair differences vs R-a line")
for c in cells:
    lim = {}
    for f in ("A1", "Q8", "P"):
        x = {C: st(f, c, C) for C in Cs}; lim[f] = (rich(x[0.0625], x[0.03125]), {C: np.linalg.norm(x[C] - rich(x[0.0625], x[0.03125])) for C in Cs}, np.linalg.norm(rich(x[0.0625], x[0.03125]) - rich(x[0.125], x[0.0625])))
    umin = min([lim[f][1][C] for f in lim for C in Cs if lim[f][2] <= 0.1 * lim[f][1][C]] or [math.inf])
    pr = {p: np.linalg.norm(lim[p[0]][0] - lim[p[1]][0]) for p in (("A1", "Q8"), ("A1", "P"), ("Q8", "P"))}
    print(c, "線 %.2e" % (0.1 * umin), " ".join("%s-%s %.2e%s" % (p[0], p[1], v, "*" if v > 0.1 * umin else "") for p, v in pr.items()))
print("--- reached C of 8 readable")
for k, v in mine.items():
    if not isinstance(v[0], str) and any(w in ("優位", "劣位", "決まらない") for w in v[0].values()): print(k, v[1], v[0])
