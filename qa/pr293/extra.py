"""E: boundaries of PR 288 at e630c62 — linearity beyond interval 1, broken compound records in R4.
usage: PYTHONPATH=<repo>:<repo>/tests python extra.py"""
import copy
import test_r0_eval_seeded as T
from cases import r0_eval as E, r0_eval_seeded as S

# 1) a break of the linearity at interval 5 that does not move g: every m_k of both runs is large, so only the ratio sees it
rec = T.fake_seeded(m1=[1e-11] * 8)
att = rec["attempts"][-1]
iv1, iv2 = (att[s]["probe"]["intervals"]["speed"] for s in ("S1", "S2"))
iv1[:] = [1e-11, 1e-11, 1e-11, 1e-11, 1e-11, 1e-11, 1e-11, 1e-11]
iv2[:] = [4e-11] * 8                       # ratio 4, inside [3, 30]
print("base                          ", S.reading(rec, "speed")[0])
for k in range(1, 8):          # scale one interval of S2 by 0.7: ratio 2.86(outside the range), g of S2 stays <= 1.5
    r = copy.deepcopy(rec)
    r["attempts"][-1]["S1"]["probe"]["intervals"]["speed"][k] = 1.4e-11   # ratio 2.86, g of S1 1.4
    st, d = S.reading(r, "speed")
    print("interval %d: ratio 2.86         " % (k + 1), st, "g", round(d["g_S1"], 3), round(d["g_S2"], 3), "lin", d["linearity_ok"])

# the existing test's input, with the linearity condition removed from view: g already makes it INVALID
r = T.fake_seeded(m1=[1e-12] * 8)
r["attempts"][-1]["S2"]["probe"]["intervals"]["speed"][4] = 5e-11
_, d = S.reading(r, "speed")
print("existing test's input: g_S1", d["g_S1"], "g_S2", d["g_S2"], "(INVALID by g disagreement alone)")

# 2) R4 on broken compound records
def r4(records):
    out = E.j_r4({}, records, False, list(records))
    return out["status"]

import test_r0_eval_judge as J
mon = dict(J.MON, divergence_max=1e-12)
run = {"completion": {"reached": True, "nan": False, "t": 1.0, "t_target": 1.0, "steps": 1, "steps_target": None}, "monitor": mon, "solves": {k: dict(J.SOLVES) for k in ("viscous", "pressure")}}
good = {"seeded": True, "U": run, "attempts": [{"S1": run, "S2": run}]}
def alter(f):
    r = copy.deepcopy(good); f(r); return {"R5z|x": r}
cases = {
    "complete record": alter(lambda r: None),
    "S2 absent": alter(lambda r: r["attempts"][0].pop("S2")),
    "S2 is None": alter(lambda r: r["attempts"][0].__setitem__("S2", None)),
    "attempts empty (as NOT RUN)": alter(lambda r: r.__setitem__("attempts", [])),
    "S1 has an error only": alter(lambda r: r["attempts"][0].__setitem__("S1", {"error": "boom"})),
    "top-level error only": {"R5z|x": {"error": "boom"}},
    "record absent": {"R5z|x": None},
}
for n, c in cases.items():
    print("%-30s %s" % (n, r4(c)))
