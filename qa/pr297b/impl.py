"""E: PR 297 c09a672 — E's synthetic dynamics (qa/pr297 model.py) through the REAL implementation of rule E and
limit (3): seeded_loop(rule_e=True) and placement(). The tolerance probe: solver noise x tol_scale, response unchanged.
usage: cwd = the PR tree; argv: dir with model.py, minimal.py, hidden*.pkl (version g not PASS, version h PASS)."""
import copy, glob, pickle, sys
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, sys.argv[1])
import model as M
from rule_e3_parts import parts
from cases import r0_eval_seeded as S

def judge(p, nu, ns, seed=0):
    def one(eps, ref, tol_scale=1.0):
        run, first = M.make_one(p, nu, ns * tol_scale, seed)(eps, ref)
        if eps > 0:
            run["probe"]["eps1_q"] = {"speed": parts(p, ns * tol_scale, 0.016)}
        return run, first
    rec = {"seeded": True, "row": "R5", "quantities": M.Q, "abs_quantities": M.AQ, "attempts": []}
    S.seeded_loop(rec, one, M.Q, M.AQ, 0.0, probe_s0=True, rule_e=True)
    return rec

H = [x for f in sorted(glob.glob(sys.argv[1] + "/hidden*.pkl")) for x in pickle.load(open(f, "rb")) if x[0]]
tab, why = Counter(), Counter()
example = None
for _, gs, p, nu, ns, n0, e0 in H:
    rec = judge(p, nu, ns)
    m = S.placement(rec, "PASS")
    tab[("U exactly 0" if nu == 0 else "U round-off, not 0", m["status"])] += 1
    if m["status"] == "PASS" and example is None:
        example = (p, nu, ns, rec, m)
print("%d unstable forms (g not PASS, h without rule E PASS), through the implementation:" % len(H))
for k, v in sorted(tab.items()):
    print("  ", k, v)
if example:
    p, nu, ns, rec, m = example
    U = rec["U"]["probe"]["intervals"]["speed"]
    print("one counted as an ordinary PASS: fam", p["fam"], "As %.2g noise_u %.1g noise_s %.1g" % (p["As"], nu, ns), "| U max %.2g" % max(U),
          "| limit3_quantities", m["limit3_quantities"])

if example:
    print("== record manipulations on a placement stopped by rule E")
    for _, gs, p, nu, ns, n0, e0 in H:
        rec = judge(p, nu, ns)
        st = S.seeded_state(rec)
        if any(v.get("rule") == "E" for v in st.get("quantities", {}).values()):
            break
    def show(label, f):
        r = copy.deepcopy(rec); f(r); s = S.seeded_state(r)
        print("   %-48s %s %s" % (label, s["status"], (s.get("why") or "")[:60]))
    show("as recorded", lambda r: None)
    show("S0t absent", lambda r: r.pop("S0t", None))
    show("eps1_q absent in S0", lambda r: r["S0"]["probe"].pop("eps1_q", None))
    show("S0t unconverged", lambda r: r["S0t"].__setitem__("solves", {"pressure": {"solves": 1, "unconverged": 1}}))
    show("S0t diverged", lambda r: r["S0t"].__setitem__("diverged", [{"reason": "x"}]))
    show("S0t intervals absent", lambda r: r["S0t"]["probe"].pop("intervals"))
    show("S0t perturbation not entered (eps1 = 0)", lambda r: r["S0t"]["probe"].__setitem__("eps1", 0.0))
    def flat(r):
        r["S0t"]["probe"].update(eps=0.0, eps1=1e-11, intervals={q: [0.0] * 8 for q in r["quantities"]})
    show("S0t is an unperturbed run (eps 0, eps1 1e-11)", flat)
    show("rec['rule_E'] key and S0t absent", lambda r: (r.pop("rule_E"), r.pop("S0t", None)))
print("== the ordinary PASS ones: which limit, and does U show the movement")
import math, numpy as np
for _, gs, p, nu, ns, n0, e0 in H:
    rec = judge(p, nu, ns); m = S.placement(rec, "PASS")
    if m["status"] != "PASS":
        continue
    m0 = rec["S0"]["probe"]["intervals"]["speed"]; mu = rec["U"]["probe"]["intervals"]["speed"]
    eh = min(parts(p, ns, 0.016), 1e-11); base = [max(eh, u) for u in mu]
    resp = M.amplitude(p, p["c"] * 1e-12)
    S1u = M.amplitude(p, p["c"] * rec["attempts"][-1]["eps"])
    print("   %-11s As %.1e eps %.0e | probe above 1.5 base: %-5s | unstable part in probe / base %.2g | S1's unstable part max %.1e | U max %.1e" % (
        p["fam"], p["As"], rec["attempts"][-1]["eps"], any(m0[k] > 1.5 * base[k] for k in range(8)), resp.max() / max(base), S1u.max(), max(mu)))
