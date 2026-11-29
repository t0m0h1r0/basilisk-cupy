"""#240 V0-1 again at the specified time step (audit of PR #257, C's finding 1): the library's ``timestep`` damps the
increase of dt after the start (dt = 0.05 h -> 0.28 h in the first 10 steps, so kappa = 5.8 -> 36 for nu = 4 and
0.15 -> 0.91 for nu = 0.1, not the 64 / 1.6 of the table). Here the smoothing is switched off as in the audit's
audit/v0/full_dt.py (``clock.previous`` = 1e30), so every step has dt = 0.5 h (kappa = 64 / 1.6), N = 32, 10 steps;
the rest is cases.r0t_v0.cavity. The predictions of design/240 V0-1 are read against these steps.

    python -m cases.r0t_v0_fulldt        # docs/figures/r0t_v0_1_fulldt.json
"""
import json
import warnings
from multiprocessing import get_context

import numpy as np


def job(a):
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    import basilisk_cupy.time.basilisk_centered as bc
    import basilisk_cupy.time.stepping as st
    from cases.r0t_v0 import cavity

    orig = st.timestep

    def timestep(uf, dtmax, cfl, clock):
        clock.previous = 1e30                    # no smoothing of the increases
        return orig(uf, dtmax, cfl, clock)

    st.timestep = bc.timestep = timestep
    m, nu = a
    r = cavity(m, nu, 32, T=10 * 0.5 / 32)
    r.pop("u", None)
    t = np.array([x["t"] for x in r["per_step"]])
    dt = np.diff(np.r_[0.0, t])
    r["dt_over_h"] = (dt * 32).tolist()
    r["kappa_steps"] = (nu * dt * 32 ** 2).tolist()
    return r


if __name__ == "__main__":
    J = [(m, nu) for m in ("plain", "anderson2", "anderson5") for nu in (4.0, 0.1)]
    with get_context("spawn").Pool(6) as p:
        R = p.map(job, J)
    json.dump(R, open("docs/figures/r0t_v0_1_fulldt.json", "w"), default=float)
    for r in R:
        print(r["mode"], r["nu"], "kappa %.3g-%.3g" % (min(r["kappa_steps"]), max(r["kappa_steps"])),
              [x["iterations"] for x in r["per_step"]], "notconv", r["not_converged_steps"],
              "rate %s" % r["rate_median"], round(r["seconds"]))
