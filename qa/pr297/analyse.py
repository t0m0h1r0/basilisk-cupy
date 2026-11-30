import pickle, sys, glob, math
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import model as M
H = [x for f in glob.glob(sys.argv[1] + "/hidden*.pkl") for x in pickle.load(open(f, "rb")) if x[0]]
print("unstable cases PASS in h, not PASS in g: %d of %d trials" % (len(H), 8 * 750))
print("  by family:", dict(Counter(x[2]["fam"] for x in H)), "| g status:", dict(Counter(x[1] for x in H)))
big = [x for x in H if x[2]["As"] >= 1e-8]
print("  saturation As >= 1e-8 (the absolute level): %d | As < 1e-8: %d" % (len(big), len(H) - len(big)))
print("  As / n0 quantiles:", ["%.2g" % q for q in __import__("numpy").quantile([x[2]["As"] / x[5]["speed"] for x in H], [0, .5, .9, 1])])
for x in sorted(big, key=lambda x: -x[2]["sigma"])[:10]:
    _, gs, p, nu, ns, n0, e0 = x
    st, rec = M.judge(p, nu, ns, 0, True)
    q = st.get("quantities", {}).get("speed", {})
    a0 = M.amplitude(p, 1e-12)
    print("   g=%-7s fam=%-8s sigma=%.2f As=%.1e tau=%.1f fast=%.2g two=%g n0=%.1e eps=%.0e | h=%s S0 amplitude at t=2.5 %.1e, t=20 %.1e | g_S1 %.2f" % (
        gs, p["fam"], p["sigma"], p["As"], p["tau"], p["fast"], p["two"], n0["speed"], e0, st["status"], a0[500], a0[-1], q.get("g_S1", float("nan"))))
