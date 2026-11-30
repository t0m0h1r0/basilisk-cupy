"""E: PR 297 — a minimal analytic counterexample fed through the REAL seeded_loop / seeded_state (no solver).
One unstable mode that saturates at a level A independent of the seed (the design's own "sat" shape), ADDED to the
non-growing part of the perturbation's response (c x seed: constant like the inviscid vortical part, or decaying like
damped waves). U is exactly zero. Each run of seed s:  y(t) = s c d(t) + x / sqrt(1 + (x / A)^2),  x = s beta exp(sigma t).
usage: cwd = the PR tree."""
import math, sys
import numpy as np
from cases import r0_eval_seeded as S

T = np.linspace(0.0, 20.0, 8001)
SOL = {k: {"solves": 1, "unconverged": 0, "nonfinite": 0} for k in ("viscous", "pressure")}

def one_of(A, sigma, c, beta=1.0, tau=None):
    def one(eps, ref):
        if eps == 0:
            y = np.zeros_like(T)
        else:
            x = eps * beta * np.exp(np.minimum(sigma * T, 300.0))
            y = eps * c * (np.exp(-T / tau) if tau else 1.0) + x / np.sqrt(1.0 + (x / A) ** 2)
        iv = [float(y[(T > 2.5 * k + 1e-12) & (T <= 2.5 * (k + 1) + 1e-12)].max()) for k in range(8)]
        w = {"speed": max(iv), "component": max(iv)}
        return ({"completion": {"reached": True, "nan": False, "t": 20.0, "t_target": 20.0}, "monitor": {}, "solves": SOL,
                 "probe": {"eps": eps, "eps1": None if eps == 0 else eps * c, "window_max": w, "run_max": w,
                           "intervals": {"speed": iv, "component": iv}}}, np.zeros(1))
    return one

def run(s0, **p):
    rec = {"seeded": True, "row": "R5", "quantities": ["speed"], "abs_quantities": ["component"], "attempts": []}
    S.seeded_loop(rec, one_of(**p), ["speed"], ["component"], 0.0, probe_s0=s0)
    return S.seeded_state(rec), rec

print("== 1. one case in full: A = 2e-8 (above the absolute level 1e-8), sigma = 8, constant non-growing part c = 1")
for s0, name in ((False, "version g (no probe)"), (True, "version h (probe, rules G and L)")):
    st, rec = run(s0, A=2e-8, sigma=8.0, c=1.0)
    a = rec["attempts"][-1]
    print("  %-34s %s | n0 %.2g eps %.1g" % (name, st["status"], rec["n0"]["speed"], a["eps"]))
    for nm, r in [("S0", rec.get("S0")), ("S1", a.get("S1")), ("S2", a.get("S2"))]:
        if r:
            print("      %s seed %.0e: m_k = %s" % (nm, r["probe"]["eps"], " ".join("%.2g" % v for v in r["probe"]["intervals"]["speed"])))
    if s0:
        print("      the probe grew %.2g times above its seed; S0_over_n0 %s; rule L intervals %s" % (
            rec["S0"]["probe"]["intervals"]["speed"][0] / 1e-12, max(st["quantities"]["speed"]["S0_over_n0"][1:]),
            st["quantities"]["speed"]["rule_L_intervals"]))
print("== 2. the region: level A and growth rate sigma (c = 1; the non-growing part constant, then decaying with tau = 3)")
for tau in (None, 3.0):
    print("  tau =", tau)
    for A in (1e-11, 1e-10, 1e-9, 5e-9, 1e-8, 2e-8, 3e-8, 5e-8, 1e-7):
        row = []
        for sigma in (3.0, 5.0, 8.0, 12.0, 20.0):
            g, h = run(False, A=A, sigma=sigma, c=1.0, tau=tau)[0], run(True, A=A, sigma=sigma, c=1.0, tau=tau)[0]
            row.append("%s>%s" % (g["status"][:4], h["status"][:4]))
        print("    A=%.0e  sigma 3/5/8/12/20 (g>h): %s" % (A, "  ".join(row)))
