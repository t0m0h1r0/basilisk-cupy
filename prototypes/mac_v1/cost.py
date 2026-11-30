"""#319 V-1 (design/319 10.5, the cost record): the time of one step of the current discretisation + S1
(cases.r0t_v1_b.run) and of the prototype, on the same machine, the same grid and dt, one thread, run one after the
other (not in parallel). Recorded with the raw times and the machine load (a record, not a method comparison: the
prototype solves its separable elliptic problems directly).

    python -m prototypes.mac_v1.cost          # docs/figures/mac_v1_cost.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import platform
import time

import numpy as np

from prototypes.mac_v1 import controls as K

CASES = (("mix", 0.05, 64, 1 / 512, 1 / 16), ("mix", 0.05, 128, 1 / 512, 1 / 16),
         ("box", 0.05, 64, 1 / 1024, 1 / 32), ("box", 0.05, 128, 1 / 1024, 1 / 32))


def measure():
    import warnings

    warnings.filterwarnings("ignore")
    from cases import r0t_v1_b as B
    from prototypes.mac_v1.flows import Flow
    from prototypes.mac_v1.mac import Grid, Integrator

    rows = []
    for flow, nu, n, dt, te in CASES:
        cfl = dt * (4 if flow == "box" else 2) * n
        load0 = os.getloadavg()[0]
        t0 = time.time()
        r = B.run(flow, nu, n, cfl, (te,))
        cur_s, cur_steps = time.time() - t0, r["errors"][-1]["steps"]
        g = Grid(n, flow == "mix")
        fl = Flow(flow, g, nu)
        I = Integrator(g, nu, fl.force, tol=1e-12 * fl.speed_ref())
        u, v = fl.velocity(0.0)
        steps = int(round(te / dt))
        t0 = time.time()
        for s in range(steps):
            u, v = I.step(u, v, s * dt, dt)
        pro_s = time.time() - t0
        rows.append({"flow": flow, "nu": nu, "n": n, "dt": dt, "t_end": te, "current_seconds": cur_s,
                     "current_steps": cur_steps, "current_s_per_step": cur_s / cur_steps, "prototype_seconds": pro_s,
                     "prototype_steps": steps, "prototype_s_per_step": pro_s / steps,
                     "ratio": (pro_s / steps) / (cur_s / cur_steps), "load_avg_1min_at_start": load0})
    return {"meta": dict(K._meta(), machine=platform.machine(), note="one thread, sequential; the current run includes "
                         "its start (S1.start) in the time"), "rows": rows}


if __name__ == "__main__":
    out = measure()
    path = str(K.ROOT / "docs" / "figures" / "mac_v1_cost.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for r in out["rows"]:
        print(r["flow"], r["n"], "current %.4f s/step" % r["current_s_per_step"], "prototype %.4f s/step" %
              r["prototype_s_per_step"], "ratio %.3f" % r["ratio"], "load %.1f" % r["load_avg_1min_at_start"])
