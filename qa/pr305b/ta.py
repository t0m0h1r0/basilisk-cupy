"""E: design/264 9.9.2 second edition (98a60b9): per-interval "stays", two-sided rho; an ineffective stage is not read applied as written to E's synthetic dynamics (qa/pr297 model.py). The records come
from the real seeded_loop of PR #297 (c09a672, rule E). T series: solver noise x 10^-j for S0 and U; A series: seeds
eps/10, eps/100 ... with seed >= 10 n0 and >= eps0. usage: cwd = the PR #297 tree; argv: dir with the model files."""
import glob, math, pickle, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import model as M
from rule_e3_parts import parts
from cases import r0_eval_seeded as S
E0 = 1e-12

def record(p, nu, ns, seed=0):
    def one(eps, ref, tol_scale=1.0):
        run, first = M.make_one(p, nu, ns * tol_scale, seed)(eps, ref)
        run["tolerance"] = 1e-10 * tol_scale
        run["probe"]["seed"] = S.SEED if eps > 0 else None
        if eps > 0:
            run["probe"]["eps1_q"] = {"speed": parts(p, ns * tol_scale, 0.016)}
        return run, first
    rec = {"seeded": True, "row": "R5", "quantities": M.Q, "abs_quantities": M.AQ, "attempts": []}
    S.seeded_loop(rec, one, M.Q, M.AQ, 0.0, probe_s0=True, rule_e=True)
    return rec

def iv(run):
    return run["probe"]["intervals"]["speed"]

def T_series(p, nu, ns, rec, seed=0):
    last, L = iv(rec["S0"]), max(iv(rec["S0"]))
    for j in (1, 2, 3):
        one = M.make_one(p, nu, ns * 10.0 ** -j, seed)
        m, mu = iv(one(E0, None)[0]), iv(one(0.0, None)[0])
        if m == last:                      # an ineffective stage (bit identical): stop, read up to the last one
            return ("T-midway(no effective stage)" if j == 1 else "T-midway"), L
        eh = min(parts(p, ns * 10.0 ** -j, 0.016), 10 * E0)
        high = [a > 1.5 * max(eh, u) for a, u in zip(m, mu)]
        if not any(high):
            return "T-back", None
        if any(h and a > b / 3 for h, a, b in zip(high, m, last)):
            return "T-stays", max(m)
        last, L = m, max(m)
    return "T-midway", L

def A_series(p, nu, ns, rec, seed=0):
    att = rec["attempts"][-1]; eps = att["eps"]; n0 = rec["n0"]["speed"]; s1 = iv(att["S1"]); m0 = iv(rec["S0"])
    seeds = [eps / 10 ** k for k in range(1, 9) if eps / 10 ** k >= max(10 * n0, E0) * (1 - 1e-9)]
    if not seeds:
        return "A-none"
    for ea in seeds:
        m = iv(M.make_one(p, nu, ns, seed)(ea, None)[0])
        if any(abs(m[k] - s1[k] * ea / eps) > 3 * m0[k] for k in range(8)):
            return "A-off"
    return "A-prop"

def verdict(t, a):
    if t == "T-stays" or a == "A-off": return "suspect"
    if a == "A-none": return "not verified"
    return "not found" if t == "T-back" else "not found (bounded)"

def target(rec):
    return rec["S0"]["probe"]["intervals"]["speed"][0] > rec["U"]["probe"]["intervals"]["speed"][0]

if __name__ == "__main__":
    H = [x for f in sorted(glob.glob(sys.argv[1] + "/hidden*.pkl")) for x in pickle.load(open(f, "rb")) if x[0]]
    tab, left = Counter(), []
    n_pass = 0
    for _, gs, p, nu, ns, n0, e0 in H:
        rec = record(p, nu, ns)
        if S.seeded_state(rec)["status"] != "PASS":
            continue
        n_pass += 1
        t, a = T_series(p, nu, ns, rec)[0], A_series(p, nu, ns, rec)
        tab[(target(rec), t, a, verdict(t, a))] += 1
        if verdict(t, a) != "suspect":
            left.append((p, nu, ns, rec, t, a))
    print("== 1. unstable forms that are PASS in h with rule E: %d; (target by 9.9.1, T, A, verdict) -> count" % n_pass)
    for k, v in sorted(tab.items(), key=str):
        print("  ", k, v)
    for p, nu, ns, rec, t, a in left[:12]:
        att = rec["attempts"][-1]; eps = att["eps"]
        print("   not suspect: %-11s As %.1e eps %.0e n0 %.1e | unstable part max in S1 %.1e / S1 max %.1e | %s %s" % (
            p["fam"], p["As"], eps, rec["n0"]["speed"], M.amplitude(p, p["c"] * eps).max(), max(iv(att["S1"])), t, a))
    rng = np.random.default_rng(11); tab = Counter(); i = n = 0
    while n < 600 and i < 6000:
        i += 1
        p, nu, ns = M.draw(rng)
        if M.unstable(p) or p["fam"] == "subcritical" or p["sigma"] >= 0.2:
            continue
        p = dict(p, fam="logistic", sigma=0.0)                       # no growth at all
        rec = record(p, nu, ns, i)
        if S.seeded_state(rec)["status"] != "PASS" or not target(rec):
            continue
        n += 1
        t, a = T_series(p, nu, ns, rec, i)[0], A_series(p, nu, ns, rec, i)
        tab[(t, a, verdict(t, a))] += 1
    print("== 2. stable (no growth) target PASS placements: %d" % n)
    for k, v in sorted(tab.items(), key=str):
        print("  ", k, v)
