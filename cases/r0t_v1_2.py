"""#240 V1-2 (design/240 section 4 and 15.6; predictions fixed there): the stiffness. The periodic manufactured flow
"mix" (boost (1, 0.37)), N = 128, CFL 0.5 and 0.25, nu chosen for kappa = nu dt / h^2 ~ 0.6, 2, 6, 20, 60, 135 at
CFL 0.5 (dt ~ CFL h / max|u|; the actual kappa of the last step is recorded); S1 (cases.r0t_v1_1.run) and the current
scheme (backward Euler: cases.r0p1_unsteady_viscous.run, conserving, level n, no source, ghost_fix False: R1's set-up).
Plus S1 at kappa ~ 20 with a 1e-10 random perturbation of the initial velocity (the envelope recorded: no growth).
Prediction: no divergence; at every kappa S1's error <= backward Euler's. The order is not predicted; recorded:
the error ratio when dt is halved, per kappa.

    python -m cases.r0t_v1_2        # docs/figures/r0t_v1_2.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import os

import numpy as np

KAPPAS = (0.6, 2.0, 6.0, 20.0, 60.0, 135.0)
N = 128


def nu_of(kappa, n=N, cfl=0.5, umax=1.9):
    return kappa * umax / (cfl * n)          # kappa = nu dt / h^2 with dt = cfl h / umax


def _job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    kind, kappa, cfl, perturb = a
    nu = nu_of(kappa)
    try:
        if kind == "s1":
            from cases.r0t_v1_1 import run

            if perturb:
                import cases.r0p1_unsteady_viscous as R

                orig = R.exact_cells

                def noisy(flow, n, t, nu_, U, _o=orig):
                    u, v = _o(flow, n, t, nu_, U)
                    if t == 0.0:
                        rng = np.random.default_rng(1)
                        u, v = u + perturb * rng.standard_normal(u.shape), v + perturb * rng.standard_normal(v.shape)
                    return u, v

                R.exact_cells = noisy
            r = run("mix", nu, N, cfl)
        else:
            from cases.r0p1_unsteady_viscous import run

            r = run(N, cfl, flow="mix", nu=nu, boost=True, variant="conserving", level="n", source="none", visc="be",
                    ghost_fix=False)
            r = {"errors": r.get("errors"), "failed": r.get("failed")}
        r.update({"kind": kind, "kappa_target": kappa, "nu": nu, "cfl": cfl, "perturb": perturb})
        r.pop("u", None)
        return r
    except Exception as exc:  # noqa: BLE001
        return {"kind": kind, "kappa_target": kappa, "cfl": cfl, "perturb": perturb, "error": repr(exc)[:300]}


def main():
    import multiprocessing as mp

    J = [(k, kap, c, 0.0) for k in ("s1", "current") for kap in KAPPAS for c in (0.5, 0.25)]
    J.append(("s1", 20.0, 0.5, 1e-10))
    path = os.path.join("docs", "figures", "r0t_v1_2.json")
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "4"))) as pool:
        for r in pool.imap_unordered(_job, J):
            res.append(r)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)
            print(r["kind"], r["kappa_target"], r["cfl"], r["perturb"], r.get("error") or
                  [("%.3e" % e["max"]) for e in (r.get("errors") or [])], flush=True)


if __name__ == "__main__":
    main()
