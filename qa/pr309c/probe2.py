"""E: PR 309 dd05d83 — a 1/10 stage identical to stage 0 (iterations and field), and partial identity."""
import copy, sys
sys.path.insert(0, ".")
from cases import r0_264_verify as V
from tests.test_r0_264_verify import _rec, _run, _v
rec = _rec(); s1 = rec["attempts"][-1]["S1"]["probe"]["intervals"]["speed"]
prop = [{"seed": 3e-9, "S": _run([x / 10 for x in s1], 3e-9, ref="U@1", tol=1e-10)}]
def case(label, m, same_iter, same_field, drop_counts=False):
    v = _v([(0.1, m)], copy.deepcopy(prop))
    if same_iter:
        for r in ("U", "S0"):
            for k in ("pressure", "viscous"):
                v["T"][0][r]["solves"][k]["cycles_total"] = v["T0"][r]["solves"][k]["cycles_total"]
    if same_field:
        v["T"][0]["S0"]["probe"]["field_sha256"] = v["T0"]["S0"]["probe"]["field_sha256"]
    if drop_counts:
        for st in [v["T0"]] + v["T"]:
            for r in ("U", "S0"):
                for k in ("pressure", "viscous"):
                    st[r]["solves"][k].pop("cycles_total", None)
    print("  %-58s T %-16s -> %s" % (label, V.read_T(v, rec, "speed")["result"], V.read_placement(v, rec)["record"]))
for lab, m in (("not raised", [1.4e-12] * 8), ("raised", [3e-10] * 8)):
    case("%s, iterations and field identical" % lab, m, True, True)
    case("%s, only iterations identical" % lab, m, True, False)
    case("%s, only the field identical" % lab, m, False, True)
    case("%s, iteration counts absent everywhere" % lab, m, False, False, True)
print("== a 1/100 stage identical to the 1/10 stage (not to the baseline)")
for lab, m in (("S0 raised", [3e-10] * 8), ("falls 3x at 1/10", [3e-11] * 8)):
    v = _v([(0.1, m), (0.01, m)], copy.deepcopy(prop))
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            v["T"][1][r]["solves"][k]["cycles_total"] = v["T"][0][r]["solves"][k]["cycles_total"]
    v["T"][1]["S0"]["probe"]["field_sha256"] = v["T"][0]["S0"]["probe"]["field_sha256"]
    t = V.read_T(v, rec, "speed"); print("  %-18s T %-8s -> %s" % (lab, t["result"], V.read_placement(v, rec)["record"]))
