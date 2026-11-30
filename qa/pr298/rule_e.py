"""E: design/264 9.8 rule E applied to E's models of PR #297. Version h is the real seeded_loop / seeded_state of the
PR #297 code; rule E is E's own post-filter on PASS: m_1(S0) <= 10 max(eps1_0, m_1(U)), eps1_0 = |S0 - U| after the
first step (per quantity). usage: cwd = a PR #297 tree; argv: dir with model.py, hidden*.pkl."""
import glob, math, pickle, sys
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import model as M, minimal as N                   # minimal.py runs its own table on import: silenced below
from cases import r0_eval_seeded as S

def rule_e(st, rec, eps1):
    if st["status"] != "PASS":
        return st["status"]
    m1_0 = rec["S0"]["probe"]["intervals"]["speed"][0]
    m1_u = rec["U"]["probe"]["intervals"]["speed"][0]
    return "PASS" if m1_0 <= 10 * max(eps1, m1_u) else "INVALID"

def y_first(A, sigma, c, tau, eps, dt):
    x = eps * math.exp(min(sigma * dt, 300.0))
    return eps * c * (math.exp(-dt / tau) if tau else 1.0) + x / math.sqrt(1 + (x / A) ** 2)

print("== 1. the minimal counterexample (constant non-growing part) with rule E, first step dt = 0.016 (N = 32: 0.5/n)")
for dt in (0.016,):
    for A in (1e-10, 1e-9, 1e-8, 2e-8, 3e-8):
        row = []
        for sigma in (3.0, 8.0, 20.0, 100.0, 300.0, 600.0, 1000.0):
            st, rec = N.run(True, A=A, sigma=sigma, c=1.0)
            row.append("%d:%s" % (sigma, rule_e(st, rec, y_first(A, sigma, 1.0, None, 1e-12, dt))[:4]))
        print("   A=%.0e  sigma->after rule E: %s" % (A, " ".join(row)))
print("== 2. the same with the growth completing within the first step (a seed-independent level reached at step 1)")
for A in (1e-9, 1e-8, 2e-8):
    st, rec = N.run(True, A=A, sigma=5000.0, c=1.0)
    e1 = y_first(A, 5000.0, 1.0, None, 1e-12, dt)
    print("   A=%.0e: eps1 = %.2g, m1(S0) = %.2g -> h %s, with rule E %s" % (A, e1, rec["S0"]["probe"]["intervals"]["speed"][0], st["status"], rule_e(st, rec, e1)))

print("== 3. the 149 unstable cases of E's random search (version g not PASS, version h PASS), rule E added")
H = [x for f in glob.glob(sys.argv[1] + "/hidden*.pkl") for x in pickle.load(open(f, "rb")) if x[0]]
from collections import Counter
def first_s0(p, noise_s, dt):
    a = M.amplitude(p, p["c"] * 1e-12)
    i = max(1, int(round(dt / (M.T[1] - M.T[0]))))
    nz = noise_s
    v = math.sqrt(a[i] ** 2 + (p["two"] * 1e-12 * math.exp(-M.T[i] / p["tau2"])) ** 2 if p["two"] else a[i] ** 2)
    return math.sqrt(v ** 2 + nz ** 2)
for dt in (0.005, 0.016, 0.05):
    left = []
    for _, gs, p, nu, ns, n0, e0 in H:
        # the same run index is not stored: rebuild with the same dynamics (noise jitter has its own fixed seed)
        for seed in (0,):
            st, rec = M.judge(p, nu, ns, seed, True)
        e1 = first_s0(p, ns, dt)
        v = rule_e(st, rec, e1)
        if v == "PASS":
            left.append((p, nu, ns, rec, e1))
    print("   first step %.3f: still PASS %d of %d" % (dt, len(left), len(H)))
    if dt == 0.016:
        big = [x for x in left if x[0]["As"] >= 1e-8]
        print("      of them saturation >= 1e-8: %d" % len(big))
        r = [x[3]["S0"]["probe"]["intervals"]["speed"][0] / max(x[4], 1e-300) for x in left]
        print("      m1(S0)/eps1 of the remaining: max %.3g | noise-dominated entry (eps1 > 3 x seed): %d | U exactly zero: %d" % (
            max(r) if r else 0, sum(x[4] > 3e-12 for x in left), sum(x[1] == 0 for x in left)))
        print("      of the remaining, growth completed within the first step (eps1 >= 0.3 m1(S0) and m1(S0) > 100 x seed): %d" % (
            sum(x[4] >= 0.3 * x[3]["S0"]["probe"]["intervals"]["speed"][0] and x[3]["S0"]["probe"]["intervals"]["speed"][0] > 1e-10 for x in left)))

print("== 4. the remaining at dt = 0.016, by noise, and the design's guarantee (probe <= 100 max(eps1, m1U))")
left = []
for _, gs, p, nu, ns, n0, e0 in H:
    st, rec = M.judge(p, nu, ns, 0, True)
    e1 = first_s0(p, ns, 0.016)
    if rule_e(st, rec, e1) == "PASS":
        left.append((p, nu, ns, rec, e1))
quiet = [x for x in left if x[2] < 1e-13]
worst = max(max(x[3]["S0"]["probe"]["intervals"]["speed"]) / max(x[4], x[3]["U"]["probe"]["intervals"]["speed"][0]) for x in left)
print("   remaining %d; with solver noise below 1e-13: %d (their eps1 / 1e-12 seed: max %.3g); max probe / entry over the window: %.3g" % (
    len(left), len(quiet), max([x[4] / 1e-12 for x in quiet], default=0), worst))
for x in quiet[:5]:
    p = x[0]
    print("     quiet: fam=%s sigma=%.3g As=%.2g two=%g c=%.2g eps1=%.2g m1(S0)=%.2g" % (p["fam"], p["sigma"], p["As"], p["two"], p["c"], x[4], x[3]["S0"]["probe"]["intervals"]["speed"][0]))
