"""E: 10.13 (2) - "the reading without the added floors" (4c) must use the main runs' own tolerance floor only.
Synthetic D (box) fields: second order everywhere, except one setting (nu = 0.05, N = 128) with a first-order (dt)
error, i.e. "stop" rows; in that setting only, the K1a 1e-13 rerun differs by a large amount (a large K1a floor)."""
import sys, os, tempfile
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K, v1

def run(k1a_tol_offset):
    K.FIELDS = tempfile.mkdtemp(); K.RUNS.clear()
    cf = K.CONF["D"]
    rows = []
    for nu in (0.05, 0.18):
        for control in ("V1", "V1t13", "V1_r1", "V1_r2", "K1a", "K5a", "K1a_r1", "K1a_r2"):
            for n in cf["grids"]:
                for dt in cf["dts"]:
                    k = K.key(control, "D", nu, n, dt)
                    bad = nu == 0.05 and n == 128
                    e = 5e-5 * dt if (bad and control.startswith("V1")) else dt ** 2
                    if bad and control == "K5a":
                        e = dt ** 2 + k1a_tol_offset
                    f = {}
                    for t in cf["times"]:
                        f["u_t%g" % t] = np.full((n + 1, n), e); f["v_t%g" % t] = np.full((n, n + 1), e)
                    np.savez(K._path(k), key=np.array(k), **f); K.RUNS[k] = {"steps": 1}
        rows += K.verdicts("V1", "D", nu, v1.FLOOR_V1, K._reading_module())
    for r in rows:
        r["row"] = {"interior": "D1", "band": "D2"}[r["region"]]
    bad = [r for r in rows if r["nu"] == 0.05 and r["n"] == 128]
    c = v1.conclusion(rows, K.RUNS)
    print("K1a tolerance-floor offset %-6g: rows of the first-order setting: %s / reading without the added floors: %s"
          % (k1a_tol_offset, sorted({r["verdict"] for r in bad}), sorted({r["verdict_tolerance_floor"] for r in bad})))
    print("      D1: %s   D2: %s" % (c["D1"]["reading"], c["D2"]["reading"]))

run(0.0)
run(1e-4)
print("-- expected by 10.13 (2): with the added floors the stop rows turn unreadable, but (4c) keeps them -> not confirmed")
orig = K.verdicts
def own_tol(*a):
    rows = orig(*a)
    own = orig(a[0], a[1], a[2], {"tol": [("V1", "V1t13")], "round": []}, a[4])
    for r, o in zip(rows, own):
        r["verdict_tolerance_floor"] = o["verdict"]
    return rows
K.verdicts = own_tol
run(1e-4)
