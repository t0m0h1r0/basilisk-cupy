"""E: PR 297 — an independent synthetic model of the seeded procedure (not design/checks/264_probe_guard.py): amplitude
dynamics integrated in time, fed through the REAL cases.r0_eval_seeded.seeded_loop / seeded_state, version g
(probe_s0=False) and h (probe_s0=True) on the same dynamics. usage: cwd = the PR tree; argv: window, number, seed."""
import math, sys, copy
import numpy as np
from cases import r0_eval_seeded as S

T = np.linspace(0.0, 20.0, 4001)          # R5's window [0, 20]
Q, AQ = ["speed"], ["component"]
SOL = {k: {"solves": 1, "unconverged": 0, "nonfinite": 0} for k in ("viscous", "pressure")}

def amplitude(p, a0):
    """The response of one run started at amplitude a0 (a0 = 0: stays exactly 0)."""
    t, dt = T, T[1] - T[0]
    if a0 <= 0:
        return np.zeros_like(t)
    fam, s, As = p["fam"], p["sigma"], p["As"]
    A = np.empty_like(t); x = math.log(a0)
    for i, ti in enumerate(t):
        A[i] = math.exp(x)
        r = (math.exp(x) / As) ** p["q"] if x < math.log(As) + 5 else math.exp(5 * p["q"])
        if fam == "logistic":
            f = s * (1 - r)
        elif fam == "delayed":
            f = s * (1 - r) if ti >= p["tau"] else -p["g"]
        elif fam == "subcritical":                       # decays below ac, grows above it
            f = -p["g"] + (s + p["g"]) * min((math.exp(x) / p["ac"]) ** 2, 1.0) - s * r
        else:                                            # "bumps": growth in an early stretch, then slow growth
            f = (p["fast"] if ti < p["tau"] else s) * (1 - r)
        x = max(min(x + dt * f, math.log(As) + 1.0), -80.0)
    if fam == "twomode":
        pass
    return A

def make_one(p, noise_u, noise_s, rng_seed):
    def one(eps, ref):
        rng = np.random.default_rng(rng_seed + int(abs(math.log10(eps)) * 1000) if eps > 0 else rng_seed)
        if eps == 0:
            y = amplitude(p, noise_u)                    # U: exactly 0, or a round-off seed that sees the instability
        else:
            a = amplitude(p, p["c"] * eps)
            if p["two"]:                                 # a second, decaying part of the perturbation
                a = np.sqrt(a ** 2 + (p["two"] * eps * np.exp(-T / p["tau2"])) ** 2)
            nz = noise_s * (1 + p["jit"] * rng.random(T.size))
            y = np.sqrt(a ** 2 + nz ** 2)
        iv = [float(y[(T > 2.5 * k + 1e-12) & (T <= 2.5 * (k + 1) + 1e-12)].max()) for k in range(8)]
        comp = [v / p["comp"] for v in iv]
        run = {"completion": {"reached": True, "nan": False, "t": 20.0, "t_target": 20.0}, "monitor": {}, "solves": SOL,
               "probe": {"eps": eps, "eps1": None if eps == 0 else p["c"] * eps,
                         "intervals": {"speed": iv, "component": comp},
                         "window_max": {"speed": max(iv), "component": max(comp)},
                         "run_max": {"speed": max(iv), "component": max(comp)}}}
        return run, np.zeros(1)
    return one

def judge(p, noise_u, noise_s, seed, s0):
    rec = {"seeded": True, "row": "R5", "quantities": Q, "abs_quantities": AQ, "attempts": []}
    S.seeded_loop(rec, make_one(p, noise_u, noise_s, seed), Q, AQ, 0.0, probe_s0=s0)
    return S.seeded_state(rec), rec

def draw(rng):
    fam = rng.choice(["logistic", "delayed", "subcritical", "bumps"])
    lg = lambda a, b: float(10 ** rng.uniform(a, b))
    p = dict(fam=fam, sigma=lg(-1.3, 0.9), As=lg(-12.5, -2), q=int(rng.choice([1, 2, 4])), c=float(rng.uniform(0.2, 1.0)),
             tau=float(rng.uniform(0.2, 18)), g=lg(-3, 0.5), ac=lg(-12, -7), fast=lg(-0.5, 1.3),
             two=float(rng.choice([0, 0, 1.0, 10.0])), tau2=float(rng.uniform(0.1, 8)), jit=float(rng.choice([0, 0.3, 2.0])),
             comp=float(rng.uniform(1.0, 1.41)))
    noise_u = 0.0 if rng.random() < 0.5 else lg(-17, -12)
    noise_s = 0.0 if rng.random() < 0.3 else lg(-16, -10.5)
    return p, noise_u, noise_s

def unstable(p):
    """Ground truth used by E: linear growth of at least 0.2 per time unit above the design's stated visibility, in a
    stretch of at least a quarter of the window, with room to grow from the smallest seed."""
    room = p["As"] >= 30 * 1e-12
    if p["fam"] == "subcritical":
        return False                                     # counted separately (amplitude dependent)
    if p["fam"] == "delayed":
        return room and p["sigma"] >= 0.2 and p["tau"] <= 15
    return room and p["sigma"] >= 0.2

if __name__ == "__main__":
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    rng = np.random.default_rng(seed)
    from collections import Counter
    tab, hidden, fail_changed, n_unst = Counter(), [], [], 0
    for i in range(n):
        p, nu, ns = draw(rng)
        (g, rg), (h, rh) = judge(p, nu, ns, i, False), judge(p, nu, ns, i, True)
        u = unstable(p)
        n_unst += u
        tab[(u, g["status"], h["status"])] += 1
        if h["status"] == "PASS" and g["status"] != "PASS":
            hidden.append((u, g["status"], p, nu, ns, rh.get("n0"), rh.get("eps0")))
    print("cases %d, unstable by E's truth %d" % (n, n_unst))
    print("(unstable, version g, version h) -> count")
    for k, v in sorted(tab.items(), key=str):
        print("  ", k, v)
    print("not PASS in g but PASS in h: %d (of which unstable %d)" % (len(hidden), sum(x[0] for x in hidden)))
    for u in [x for x in hidden if x[0]][:8]:
        _, gs, p, nu, ns, n0, e0 = u
        print("   g=%s fam=%s sigma=%.3g As=%.2g tau=%.2g fast=%.2g two=%g noise_u=%.1g noise_s=%.1g n0=%.2g eps=%.1g" % (
            gs, p["fam"], p["sigma"], p["As"], p["tau"], p["fast"], p["two"], nu, ns, n0["speed"], e0))
    import pickle
    pickle.dump(hidden, open(sys.argv[3], "wb"))
