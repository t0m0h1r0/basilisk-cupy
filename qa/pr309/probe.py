"""E: PR 309 — the readings on records where the tolerance does not act, and with absent fields. usage: cwd = PR tree."""
import copy, sys
sys.path.insert(0, ".")
from cases import r0_264_verify as V
from tests.test_r0_264_verify import _rec, _run, _v

def h(rec, m, cycles=10):                      # version h's S0 / U with the solvers' iterations
    rec["S0"]["probe"]["intervals"]["speed"] = list(m)
    for r in ("S0", "U"):
        for k in ("pressure", "viscous"):
            rec[r].setdefault("solves", {}).setdefault(k, {"solves": 1, "unconverged": 0, "nonfinite": 0})["cycles_total"] = cycles
    return rec
def stage(m, cycles):
    v = _v([(0.1, m)])
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            v["T"][0][r]["solves"][k]["cycles_total"] = cycles
    return v
prop = lambda rec: [{"seed": 3e-9, "S": _run([x / 10 for x in rec["attempts"][-1]["S1"]["probe"]["intervals"]["speed"]], 3e-9, ref="U@1", tol=1e-10)}]
print("== 1. the 1/10 stage is bit-identical to version h's S0, same iterations (the tolerance did not act at all)")
for label, m in (("S0 not raised (1.4e-12, within the entry level)", [1.4e-12] * 8), ("S0 raised (3e-10)", [3e-10] * 8)):
    rec = h(_rec(), m); v = stage(m, 10); v["A"] = prop(rec)
    print("  %-50s T %-8s -> placement record: %s" % (label, V.read_T(v, rec, "speed")["result"], V.read_placement(v, rec)["record"]))
print("== 2. the 1/10 pair from rule E has no cycles_total (a version h run made before this PR) and 1/100 is identical to it")
rec = _rec(); v = _v([(0.1, [3e-11] * 8), (0.01, [3e-11] * 8)])
for r in ("U", "S0"):
    for k in ("pressure", "viscous"):
        v["T"][0][r]["solves"][k].pop("cycles_total")
t = V.read_T(v, rec, "speed"); print("  T %s (stopped: %s)" % (t["result"], t.get("stopped", "-")))
print("== 3. cycles_total absent in two successive stages with identical intervals but a real change in iterations unknown")
v = _v([(0.1, [3e-11] * 8), (0.01, [3e-11] * 8)])
for st in v["T"]:
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            st[r]["solves"][k].pop("cycles_total")
t = V.read_T(v, rec, "speed"); print("  T %s (stopped: %s)" % (t["result"], t.get("stopped", "-")))
print("== 4. other broken inputs")
rec = _rec()
for label, f in (("A seed not in (eps1 = 0)", lambda v: v["A"][0]["S"]["probe"].__setitem__("eps1", 0.0)),
                 ("A run NaN interval", lambda v: v["A"][0]["S"]["probe"]["intervals"].__setitem__("speed", [float("nan")] * 8)),
                 ("A run unconverged", lambda v: v["A"][0]["S"].__setitem__("solves", {"pressure": {"solves": 1, "unconverged": 1}})),
                 ("T stage list empty", lambda v: v.__setitem__("T", []))):
    v = _v([(0.1, [1.4e-12] * 8)], prop(rec)); f(v)
    print("  %-28s -> %s" % (label, V.read_placement(v, rec)["record"]))
