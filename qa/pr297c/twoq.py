"""E: two quantities (R6): do rules L / G change a FAIL of the placement? random compound records judged through the
real seeded_state, with and without the procedure label (the same n0)."""
import math, random, sys; sys.path.insert(0, ".")
from collections import Counter
from cases import r0_eval_seeded as S
rng = random.Random(2); Q = ["parasitic", "drift"]; tab = Counter()
SOL = {k: {"solves": 1, "unconverged": 0, "nonfinite": 0} for k in ("viscous", "pressure")}
def run(iv, eps, e1):
    w = {q: max(v) for q, v in iv.items()}
    return {"completion": {"reached": True, "nan": False}, "monitor": {}, "solves": SOL,
            "probe": {"eps": eps, "eps1": e1, "intervals": iv, "window_max": w, "run_max": w}}
for i in range(60000):
    m1, m2, m0, n0 = {}, {}, {}, {}
    for q in Q:
        n = 1e-12; n0[q] = n
        base = 1e-9
        kind = rng.choice(["flat", "grow", "bump"])
        v = [base * (1 if kind == "flat" else 1.2 ** k if kind == "grow" else (5 if k == 4 else 1)) for k in range(8)]
        m1[q] = v; m2[q] = [10 * x for x in v]
        m0[q] = [n] * 8
        r = rng.random()
        if r < 0.15: m0[q] = [n] * 5 + [30 * n] + [n] * 2                 # rule G would fire
        elif r < 0.30: m2[q] = [10 * v[0]] + [n] * 7                       # S2 collapsed: rule L
    U = run({q: [n0[q]] * 8 for q in Q}, 0.0, None)
    att = {"eps": 1e-10, "S1": run(m1, 1e-10, 1e-10), "S2": run(m2, 1e-9, 1e-9), "checks_S1": {"ok": True, "eps1": 1e-10}, "checks_S2": {"ok": True}}
    rec = {"seeded": True, "quantities": Q, "abs_quantities": Q, "U": U, "S0": run(m0, 1e-12, 1e-12), "n0": n0, "attempts": [att]}
    new = S.seeded_state(dict(rec, procedure=S.PROCEDURE_S0))["status"]
    old = S.seeded_state(dict(rec, S0=None))["status"]
    tab[(old, new)] += 1
print("(without the rules, with them) -> count:", dict(sorted(tab.items())))
