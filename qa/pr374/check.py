"""E: T1 bands -- the prototype side recomputed from E's own re-run fields (argv[1]) with E's own distance / band code;
the current side checked against the published reading (F's current interior max)."""
import sys, json, os, collections
import numpy as np
sys.path.insert(0, os.getcwd())
from prototypes.mac_v1 import v1
T = json.load(open("docs/figures/mac_v1_t1_bands.json"))["rows"]
R = json.load(open("docs/figures/mac_v1_main_read.json"))
worst_p = worst_c = 0.0; bad = []
for row in T:
    nu, n, dt, t = row["nu"], row["n"], row["dt"], row["t"]
    k = "V1|D|nu=%g|n=%d|dt=1/%d" % (nu, n, round(1 / dt))
    z = np.load(os.path.join(sys.argv[1], k.replace("|", "_").replace("/", "-") + ".npz"))
    eu, ev = v1._exact("box", n, nu, t)
    vals, dist = [], []
    for field, ex, ox, oy in ((z["u_t%g" % t], eu, 0.0, 0.5), (z["v_t%g" % t], ev, 0.5, 0.0)):
        i, j = np.indices(field.shape)
        x, y = (i + ox) / n, (j + oy) / n
        dist.append(np.min([x, 1 - x, y, 1 - y], axis=0).ravel()); vals.append(np.abs(field - ex).ravel())
    e, d = np.concatenate(vals), np.concatenate(dist)
    for b, (a, c) in enumerate(zip(np.arange(8) / 16, np.arange(1, 9) / 16)):
        m = (d >= a - 1e-12) & ((d < c - 1e-12) if b < 7 else (d <= c + 1e-12))
        worst_p = max(worst_p, abs(e[m].max() / row["bands"][b]["prototype"] - 1))
    it = e[d >= 0.125 - 1e-12].max()
    worst_p = max(worst_p, abs(it / row["interior_max"]["prototype"] - 1))
    key = "box|nu=%g|n=%d|dt=1/%d|t=%g" % (nu, n, round(1 / dt), t)
    f = R["F"][key]
    worst_c = max(worst_c, abs(row["interior_max"]["current"] / f["current"]["max"] - 1))
    if row["current_file"] != f["current"]["file"]: bad.append(key)
print("rows", len(T), "| prototype bands / interior max vs E's fields: worst rel", "%.1e" % worst_p, "| current interior max vs published F: worst rel %.1e" % worst_c, "| file mismatch", bad)
ratio0 = [r["bands"][0]["ratio"] for r in T]; print("wall band ratio %.2f..%.2f, prototype smaller in all: %s" % (min(ratio0), max(ratio0), all(x < 1 for x in ratio0)))
print("interior max distance: prototype %.3f..%.3f" % (min(r["interior_max"]["prototype_at_distance"] for r in T), max(r["interior_max"]["prototype_at_distance"] for r in T)))
cur = [r["interior_max"]["current_at_distance"] for r in T]; print("  current:", dict(collections.Counter(round(x, 3) for x in cur)))
G = {(r["nu"], r["n"], r["dt"], r["t"]): r for r in T}
pr, cc = [], []
for (nu, n, dt, t), r in G.items():
    if n == 64:
        s = G[(nu, 128, dt, t)]
        pr += [r["bands"][b]["prototype"] / s["bands"][b]["prototype"] for b in range(8)]
        cc.append(r["bands"][7]["current"] / s["bands"][7]["current"])
print("band grid ratios: prototype %.2f..%.2f (n=%d) | current central band %.2f..%.2f (%d)" % (min(pr), max(pr), len(pr), min(cc), max(cc), len(cc)))
dtv = max(abs(G[(nu, n, 1 / 1024, t)]["bands"][b]["prototype"] / G[(nu, n, 1 / 4096, t)]["bands"][b]["prototype"] - 1) for nu in (0.05, 0.18) for n in (64, 128) for t in (0.5, 1.0) for b in range(8))
print("prototype bands 1/1024 vs 1/4096: worst %.3f%%" % (100 * dtv))
print("current central ratio nu .05 N128 t .5:", [round(G[(0.05, 128, d, 0.5)]["bands"][7]["ratio"], 2) for d in (1 / 1024, 1 / 2048, 1 / 4096)])
