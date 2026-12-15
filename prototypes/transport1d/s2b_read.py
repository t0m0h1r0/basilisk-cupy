"""#640 stage 2b: a summary of the run records (docs/figures/s2b_*.json; NOT CCD: the C0 piecewise quadratic Galerkin
COMPARISON model). Per record: the grids, seconds, steps, the time gate; per time and norm the errors, the slopes of the
successive pairs and E's reading tool (spatial_order.read_from_es: the word from (o1, o2), o2 = the LAST pair); the
invariant drifts; per N the switch summary (projection) and the crossing summary.
Usage: python -m prototypes.transport1d.s2b_read [record directory] (default docs/figures)"""
import json, sys, glob, os, math
import numpy as np
from prototypes.g3_reading import spatial_order as so
D = sys.argv[1] if len(sys.argv) > 1 else "docs/figures"
def word(ns, es, gates):
    w = so.read_from_es(ns, es, time_ok=gates)
    return w[0], w[3]   # (word, why, o1, o2, es): o2 = the LAST pair
def sl(es): return " ".join("%.2f" % math.log2(es[i]/es[i+1]) for i in range(len(es)-1))
for f in sorted(glob.glob(D + "/s2b_*.json")):
    pass
    R = json.load(open(f)); runs = R["runs"]
    print("##", os.path.basename(f), R["model"], R["job"], R["dtype"], "sha", {k: v[:8] for k, v in R["files_sha256"].items()}, R.get("delta_relation"))
    ns = [r["N"] for r in runs]
    gates = [r["time_alignment"] for r in runs]
    print("  N", ns, "seconds", ["%.0f" % r["seconds"] for r in runs], "steps", [r["stats"]["steps"] for r in runs], "gate", gates)
    nt = len(runs[0]["measure"])
    for i in range(nt):
        t = runs[0]["measure"][i]["t"]
        for q in ("Linf", "L2loc"):
            for reg in ("all", "near_M2", "far"):
                try: es = [r["measure"][i]["norms"][reg][q] for r in runs]
                except KeyError: continue
                w, o2 = word(ns, es, gates)
                print("  t=%.4f %-5s %-7s %s | slopes %s | o2 %s %s" % (t, q, reg, " ".join("%.3e" % e for e in es), sl(es), "-" if o2 is None else "%.2f" % o2, w))
        print("  t=%.4f drifts mass %s mom %s energy %s" % (t, ["%.1e" % r["measure"][i]["d_mass"] for r in runs], ["%.1e" % r["measure"][i]["d_momentum"] for r in runs], ["%.1e" % r["measure"][i]["d_energy"] for r in runs]))
    for r in runs:
        x = r.get("extra") or {}; c = r.get("cross") or {}
        if x.get("switches"):
            print("  N=%d sw %d on %d max|dP_rel| %.1e max dE_rel %.1e push/h3 %.2f resid %.1e | cross n %s mom_jump %.1e fn_jump %.1e" % (r["N"], x["switches"], x["switch_on"], x["dP_rel_abs_max"], x["dE_rel_max"], x["push_over_h3_max"], x["constraint_resid_max"], c.get("n"), c.get("mom_jump_max", 0), c.get("fn_jump_max", 0)))
        elif c:
            print("  N=%d cross n %s mom_jump %.1e fn_jump %.1e" % (r["N"], c.get("n"), c.get("mom_jump_max", 0), c.get("fn_jump_max", 0)))
