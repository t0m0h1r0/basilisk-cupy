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

