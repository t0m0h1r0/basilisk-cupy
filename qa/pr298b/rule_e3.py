"""E: design/264 9.8 rule E, third version (2ee7a0c), as E's own post-filter on version h's PASS (the real seeded_loop /
seeded_state of PR #297's code). The tolerance probe S0t: the same dynamics with the solver noise 10 times smaller (the
response unchanged), as D asked. usage: cwd = a PR #297 tree; argv: dir with model.py, minimal.py, hidden*.pkl."""
import glob, math, pickle, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import model as M, minimal as N

def rule_e3(m0, mu, eps1, mt):
    eh = min(eps1, 10 * 1e-12)
    r = [max(eh, u) for u in mu]
    up = [k for k in range(8) if m0[k] > 1.5 * r[k]]
    return all(mt[k] <= max(m0[k] / 3, 1.5 * r[k]) for k in up)

def y_run(A, sigma, c, eps, T):
    x = eps * np.exp(np.minimum(sigma * T, 300.0)); return eps * c + x / np.sqrt(1 + (x / A) ** 2)

print("== 1. the minimal counterexample and the one-step forms (no solver noise: S0t = S0)")
bad = []
for A in (1e-11, 1e-10, 1e-9, 1e-8, 2e-8, 3e-8):
    for sigma in (3.0, 8.0, 20.0, 100.0, 300.0, 600.0, 1000.0, 5000.0):
        st, rec = N.run(True, A=A, sigma=sigma, c=1.0)
        if st["status"] != "PASS":
            continue
        m0 = rec["S0"]["probe"]["intervals"]["speed"]; mu = rec["U"]["probe"]["intervals"]["speed"]
        e1 = float(y_run(A, sigma, 1.0, 1e-12, np.array([0.016]))[0])
        if rule_e3(m0, mu, e1, m0):
            bad.append((A, sigma))
print("   still PASS (A, sigma):", bad)

def parts(p, ns, dt):
    a = M.amplitude(p, p["c"] * 1e-12)
    i = max(1, int(round(dt / (M.T[1] - M.T[0]))))
    d = p["two"] * 1e-12 * math.exp(-M.T[i] / p["tau2"]) if p["two"] else 0.0
    return math.sqrt(math.sqrt(a[i] ** 2 + d ** 2) ** 2 + ns ** 2)

print("== 2. the 149 unstable cases (g not PASS, h PASS) and the 67 left by the second version")
H = [x for f in glob.glob(sys.argv[1] + "/hidden*.pkl") for x in pickle.load(open(f, "rb")) if x[0]]
left, left2 = [], []
for _, gs, p, nu, ns, n0, e0 in H:
    st, rec = M.judge(p, nu, ns, 0, True)
    if st["status"] != "PASS":
        continue
    _, rect = M.judge(p, nu, ns / 10, 0, True)
    m0 = rec["S0"]["probe"]["intervals"]["speed"]; mu = rec["U"]["probe"]["intervals"]["speed"]; mt = rect["S0"]["probe"]["intervals"]["speed"]
    e1 = parts(p, ns, 0.016)
    if rule_e3(m0, mu, e1, mt):
        left.append((p, nu, ns, m0, mu, e1, mt))
    if m0[0] <= 10 * max(e1, mu[0]):
        left2.append(1)
print("   second version: %d | third version: %d still PASS" % (len(left2), len(left)))
r = [max(x[3]) / max(min(x[5], 1e-11), max(x[4])) for x in left]
print("   of them: saturation As >= 1e-8: %d | max probe / (1.5 base) ratio %.3g | probe above 1.5 base somewhere (passed by the tolerance probe): %d" % (
    sum(x[0]["As"] >= 1e-8 for x in left), max(r) / 1.5 if r else 0,
    sum(any(x[3][k] > 1.5 * max(min(x[5], 1e-11), x[4][k]) for k in range(8)) for x in left)))
quiet = [x for x in left if x[2] < 1e-13]
print("   with solver noise below 1e-13: %d | the unstable response in the probe (its max) / noise, noisy ones: median %.3g" % (
    len(quiet), np.median([M.amplitude(x[0], x[0]["c"] * 1e-12).max() / x[2] for x in left if x[2] >= 1e-13] or [0])))
print("   unstable part visible in the probe above 1/3 of the probe's max: %d" % sum(
    M.amplitude(x[0], x[0]["c"] * 1e-12).max() > max(x[3]) / 3 for x in left))

print("== 3. each of the remaining, by which of the design's three limits it falls in")
cats = Counter(); odd = []
for p, nu, ns, m0, mu, e1, mt in left:
    base = [max(min(e1, 1e-11), u) for u in mu]
    resp = M.amplitude(p, p["c"] * 1e-12)                   # the unstable part in the probe (without noise)
    rising = [k for k in range(8) if m0[k] > 1.5 * base[k]]
    ru = [float(resp[(M.T > 2.5 * k + 1e-12) & (M.T <= 2.5 * (k + 1) + 1e-12)].max()) for k in range(8)]
    S1 = M.amplitude(p, p["c"] * 1e-6)
    if rising and all(ru[k] <= m0[k] / 3 for k in rising):
        c = "2 (rise is noise; instability below 1/3 of it)"
    elif max(ru) <= 1.5 * max(base):
        c = "3 / 1 (unstable part not above 1.5 base in the probe)"
    elif not rising:
        c = "1 (within 1.5 base)"
    else:
        c = "other"; odd.append((p, ns, m0, base, ru, mt))
    cats[c] += 1
for k, v in sorted(cats.items()):
    print("  ", v, k)
for p, ns, m0, base, ru, mt in odd[:4]:
    print("   other: fam=%s sigma=%.3g As=%.2g noise=%.1g m0=%s base=%.2g unstable-in-probe max %.2g mt=%s" % (p["fam"], p["sigma"], p["As"], ns, " ".join("%.1g" % v for v in m0), max(base), max(ru), " ".join("%.1g" % v for v in mt)))
