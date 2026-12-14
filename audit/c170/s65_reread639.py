"""#639（R1 の記録）を、E の R1 の線（#482 7687969699 (1)・#636 の読み）から自前で読み直す。読みの段のコードは使わない。引数：記録の置き場（g2_r1_ref.json・g2_cost.json・g2_cost_states.json）。"""
import json, sys, math
import numpy as np
D = sys.argv[1]
ref = json.load(open(D + "/g2_r1_ref.json")); rec = json.load(open(D + "/g2_cost.json")); S = json.load(open(D + "/g2_cost_states.json"))["states"]
rows = {(r["form"], r["cell"], r["C"]): r for r in rec["rows"]}
Cs = [0.25, 0.125, 0.0625, 0.03125]; cells = sorted(ref["refs"])
def st(f, c, C): return np.array(S["%s|%s|%g" % (f, c, C)], float)
out = {}; bad = 0
for c in cells:
    xs = np.array(ref["refs"][c]["x"], float); dref = ref["refs"][c]["d_ref"]
    e = {f: {C: np.linalg.norm(st(f, c, C) - xs) for C in Cs} for f in ("A1", "Q8", "P")}
    used = {f: {C: (dref <= 0.1 * e[f][C] and e[f][C] >= 3 * dref) for C in Cs} for f in e}
    for Cstar in (0.125, 0.0625, 0.03125):
        if not used["P"][Cstar]: out[(c, Cstar)] = ("参照", None); continue
        es = e["P"][Cstar]; br = {}
        for f in e:
            br[f] = None
            for i, C in enumerate(Cs):
                if used[f][C] and e[f][C] <= es:
                    cost = lambda CC: rows[(f, c, CC)]["lu_unknowns"]
                    if i == 0: br[f] = ("out", 0.0, cost(C), C)
                    else:
                        Cp = Cs[i - 1]
                        if not used[f][Cp]: br[f] = ("ref", None, cost(C), C)
                        else:
                            o = math.log(e[f][Cp] / e[f][C]) / math.log(Cp / C)
                            br[f] = ("ord" if o < 1.5 else "ok", cost(Cp), cost(C), C)
                    break
        w = {}
        for opp in ("Q8", "P"):
            a, b = br["A1"], br[opp]
            if a is None or b is None: w[opp] = "届かない"; continue
            if a[0] not in ("ok", "out") or b[0] not in ("ok", "out"): w[opp] = "読めない"; continue
            lo = a[1] / b[2]; hi = a[2] / b[1] if b[1] else math.inf
            w[opp] = "優位" if hi < 1 else ("劣位" if lo > 1 else "決まらない")
        out[(c, Cstar)] = (w, br)
theirs = {(r["cell"], r["estar_C"]): r["word"] for r in ref["table"]}
for k, v in out.items():
    t = theirs[k]
    if isinstance(v[0], str):
        ok = all(t[o].startswith("読めない") for o in ("Q8", "P"))
    else:
        ok = all(v[0][o] == t[o] or (v[0][o] == "読めない" and t[o].startswith("読めない")) for o in ("Q8", "P"))
    if not ok: bad += 1; print("相違", k, v[0], t)
from collections import Counter
print("行", len(out), "相違", bad)
print("Q8:", Counter(v[0]["Q8"] if not isinstance(v[0], str) else "x" for v in out.values()), "P:", Counter(v[0]["P"] if not isinstance(v[0], str) else "x" for v in out.values()))
# A1 の比
rs = []
for c in cells:
    xs = np.array(ref["refs"][c]["x"], float); e = [np.linalg.norm(st("A1", c, C) - xs) for C in Cs]
    rs += [e[i] / e[i + 1] for i in range(3)]
print("A1 の隣り合う刻みの比：最小 %.2f 最大 %.2f（36 個）、d_ref 最大 %.2e" % (min(rs), max(rs), max(ref["refs"][c]["d_ref"] for c in cells)))
# 参照の自己の極限との比べ：A1 の Richardson 極限と x* の差
for c in cells:
    xs = np.array(ref["refs"][c]["x"], float); x = {C: st("A1", c, C) for C in Cs}
    xh = x[0.03125] + (x[0.03125] - x[0.0625]) / 3
    print(c, "‖x*−A1 の自己の極限‖ = %.2e （d_ref %.1e）" % (np.linalg.norm(xs - xh), ref["refs"][c]["d_ref"]))
