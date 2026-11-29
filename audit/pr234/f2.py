import json, sys, numpy as np, mpmath as mp
sys.path.insert(0, "/tmp/claude-0/-root-work/8131e96b-c015-5461-a643-714e3aea5f48/scratchpad")
import depthref as D
mp.mp.dps = 50
S = "/tmp/claude-0/-root-work/8131e96b-c015-5461-a643-714e3aea5f48/scratchpad/"
R = json.load(open(S + "depths.json"))
def read(t, a):
    t, a = np.array(t), np.array(a); m = t <= 1.2 + 1e-9; t, a = t[m], a[m]
    ext = [k for k in range(1, len(a) - 1) if abs(a[k]) >= abs(a[k - 1]) and abs(a[k]) >= abs(a[k + 1])]
    zc = [t[k] - a[k] * (t[k + 1] - t[k]) / (a[k + 1] - a[k]) for k in range(len(a) - 1) if a[k] * a[k + 1] < 0]
    return float(2 * np.mean(np.diff(zc))), float(-np.polyfit(t[ext], np.log(np.abs(a[ext])), 1)[0])
ref = {}
for c in R["cases"]:
    per, dmp = read(R["t"], c["a"])
    h = mp.mpf("0.5") + mp.mpf(c["y0"]); l = 1 - h
    s = mp.findroot(lambda s: 1 / D.eta_hat(s, h, l), mp.mpf(-0.7) + 1j * mp.mpf(15.6))
    ref[(c["n"], c["dy_cells"])] = (per, dmp)
    print("ref n=%d dy=%.1f: table period %.6f damping %.6f | dominant pole period %.6f damping %.6f" % (c["n"], c["dy_cells"], per, dmp, 2 * np.pi / abs(float(s.imag)), -float(s.real)))
W = json.load(open(sys.argv[1]))
ref0 = (0.4025716727004185, 0.7146625675736967)
for n in (32, 64):
    for mod in ("base", "a"):
        e = []
        for r in W:
            if r["row"] == "wave" and r["mod"] == mod and r["args"]["n"] == n:
                dy = r["args"]["dy"]
                p, d = ref0 if dy == 0 else ref[(n, dy)]
                e.append((r["args"]["dx"], dy, r["period"] / p - 1, r["damping"] / d - 1))
        print("N=%d %-4s worst period %.3f%%  worst damping %.3f%% | per position (dx,dy: period%%, damping%%): %s" % (
            n, mod, 100 * max(abs(x[2]) for x in e), 100 * max(abs(x[3]) for x in e),
            "  ".join("(%g,%g: %+.2f %+.2f)" % (x[0], x[1], 100 * x[2], 100 * x[3]) for x in e)))
