# C: search for guard-PASS cases of the visible instability with finer / random parameters (D's own rule code)
import sys, numpy as np
sys.path.insert(0, "design/checks")
import importlib
M = importlib.import_module("264_probe_guard")
rng = np.random.default_rng(1)
for window, smin, smax, lab in (((0.0, 20.0), 0.03, 12.0, "R5"),):
    t = M.grid(window)
    found, n = [], 0
    while n < 150000:
        sg = 10 ** rng.uniform(np.log10(smin), np.log10(smax)); beta = 10 ** rng.uniform(-2, 0); c = 10 ** rng.uniform(-1, 0)
        A = 10 ** rng.uniform(-7.5, -1); nu = 10 ** rng.uniform(-15, -8.5); gamma = float(rng.choice((0.0, 0.5, 1.0)))
        zu = bool(rng.integers(2)); mu = 10 ** rng.uniform(np.log10(8 / 20), np.log10(800 / 20))
        if M.g_index((c + beta * np.exp(np.minimum(sg * t, 600.0))).max(axis=1), 0.0) <= 1.5:
            continue
        n += 1
        st, fired, info = M.f2_state("new", "burst", t, sg, beta, c, A, nu, gamma, zu, mu)
        if st == "PASS" and not fired:
            found.append((sg, beta, c, A, nu, gamma, zu, mu, info))
    print(lab, "burst: visible instabilities", n, "-> PASS with the rule:", len(found))
    if found:
        big = [f for f in found if f[4] >= 1e-10]
        print("  of which noise >= 1e-10:", len(big), "/ sigma range %.2f .. %.2f" % (min(f[0] for f in found), max(f[0] for f in found)))
        for sg, beta, c, A, nu, gamma, zu, mu, info in sorted(found, key=lambda f: f[0])[:: max(1, len(found) // 3)][:3]:
            print("  sigma %.3g beta %.3g c %.3g A %.2g noise %.2g gamma %g U0 %s mu %.3g eps %.1e n0 %.1e" % (sg, beta, c, A, nu, gamma, zu, mu, info["eps"], info["n0"]))
            for nm, k in (("S0", "m0"), ("S1", "m1"), ("S2", "m2")):
                print("     %s/n0:" % nm, " ".join("%.2g" % (v / info["n0"]) for v in info[k]))
