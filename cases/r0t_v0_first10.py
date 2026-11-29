"""#240 V0-1, stopped after the first 10 steps at N = 32 (the failure condition met): docs/figures/r0t_v0_1_first10.json."""
import json, sys
from multiprocessing import get_context
from cases.r0t_v0 import cavity
def job(a):
    m, nu = a
    return cavity(m, nu, 32, T=10 * 0.5 / 32)
if __name__ == "__main__":
    J = [(m, nu) for m in ("plain", "anderson2", "anderson5") for nu in (4.0, 0.1)]
    with get_context("spawn").Pool(6) as p: R = p.map(job, J)
    for r in R: r.pop("u", None)
    json.dump(R, open("docs/figures/r0t_v0_1_first10.json", "w"), default=float)
    for r in R: print(r["mode"], r["nu"], "kappa %.0f" % r["kappa"], r["iterations_first10"], "notconv", r["not_converged_steps"], "rate %s" % r["rate_median"], round(r["seconds"]))
