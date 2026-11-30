"""E: N = 64 re-run (the run code of the record's commit) vs. the record; d, floor, phi3 by E's own code."""
import json, sys, numpy as np
S = sys.argv[1]
rec = json.load(open("docs/figures/mac_v1_controls.json"))["runs"]
new = json.load(open(S + "/rerun.json"))
o = json.load(open("docs/figures/mac_v1_controls_read.json"))
bad = [k for k, r in new.items() if bool(r.get("error")) != bool(rec[k].get("error")) or (r.get("error") and r["error"] != rec[k]["error"])]
print("re-run", len(new), "errors", sum(1 for r in new.values() if r.get("error")), "status/message mismatch", len(bad))
def fld(ctl, c, nu, dt, t):
    z = np.load("%s/fields/%s_%s_nu=%g_n=64_dt=1-%d.npz" % (S, ctl.replace("|", "_"), c, nu, dt))
    return z["u_t%g" % t], z["v_t%g" % t]
def mask(region):
    n, h = 64, 1 / 64
    out = []
    for xs, ys, wallaxis in ((np.arange(n + 1) * h, (np.arange(n) + .5) * h, 0), ((np.arange(n) + .5) * h, np.arange(n + 1) * h, 1)):
        if region == "all":
            out.append(np.ones((n, n), bool)); continue
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        dist = np.minimum.reduce([X, 1 - X, Y, 1 - Y])
        wall = np.zeros_like(dist, bool)
        if wallaxis == 0: wall[[0, -1], :] = True
        else: wall[:, [0, -1]] = True
        out.append(((dist <= 2 * h + 1e-12) if region == "band" else (dist >= .125 - 1e-12)) & ~wall)
    return out
vec = lambda f, m: np.concatenate([f[0][m[0]], f[1][m[1]]])
def phi(d3, dt3):
    A = np.array([[(k * dt3) / 2, .75 * (k * dt3) ** 2, .875 * (k * dt3) ** 3] for k in (4, 2, 1)])
    A_s = A / np.abs(A).max(axis=0)
    c = np.linalg.solve(A_s, np.stack(d3)) / np.abs(A).max(axis=0)[:, None]
    return np.abs(c[0]).max() * dt3 / 2 / (np.abs(c[1]).max() * .75 * dt3 ** 2)
worst = {"d": 0.0, "floor": 0.0, "phi": 0.0}; cnt = 0
for r in o["rows"]:
    if r.get("status") == "missing" or r["n"] != 64: continue
    c, nu, t, ctl = r["conf"], r["nu"], r["t"], r["control"]
    dts = [2 ** k for k in (range(9, 14) if c == "C" else range(10, 15))]
    m = mask(r["region"]); q = r["norm"]
    nm = (lambda x: np.abs(x).max()) if q == "max" else (lambda x: np.sqrt(np.mean(x ** 2)))
    fs = [vec(fld(ctl, c, nu, dt, t), m) for dt in dts]
    d = [fs[i] - fs[i + 1] for i in range(4)]
    a, b = ("K1a", "K5a") if ctl[:3] in ("K1a", "K2a", "K3a") or ctl == "K4" else ("K1b", "K5b")
    fl = max(nm(vec(fld(a, c, nu, dt, t), m) - vec(fld(b, c, nu, dt, t), m)) for dt in dts)
    worst["d"] = max(worst["d"], max(abs(nm(x) - y) / y for x, y in zip(d, r["d"])))
    worst["floor"] = max(worst["floor"], abs(fl - r["floor"]) / (r["floor"] or 1))
    for val, i in ((r["phi3_coarse"], 0), (r["phi3_fine"], 1)):
        p = phi(d[i:i + 3], 1.0 / dts[i + 2])
        worst["phi"] = max(worst["phi"], abs(p - val) / val)
    cnt += 1
print("rows compared", cnt, "worst relative difference", worst)
