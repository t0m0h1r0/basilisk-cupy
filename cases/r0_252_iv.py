"""#252 (iv), the 4th edition (a record, no verdict): the long runs of condition 3's 4 set-ups (static drop 60 steps,
capillary wave 150 steps, rising bubble to t = 0.3, R10 (1000, 55) Poiseuille by force with the interface on a face to
t = 0.07; cases.r0_252), with the coarse density "mean" and "min":
  - the difference of the fields (u at the end) and of the physical quantities (max|u| in time; the bubble's rise
    velocity and centroid),
  - the floor: the same coarse density with the initial velocity perturbed by 1e-15 (random, absolute: every set-up
    starts at rest, so a relative perturbation of 0 is 0; the velocity scale is O(1)),
  - the control: "mean" with every tolerance (viscous AND pressure) divided by 10.
Every run's viscous solves recorded (cycles, the limit, the residual).

    python -m cases.r0_252_iv        # docs/figures/r0_252_iv.json
"""

from __future__ import annotations

import contextlib
import json
import os

import numpy as np


@contextlib.contextmanager
def varied(perturb=0.0, tol_scale=1.0, seed=1):
    from basilisk_cupy.time import basilisk_centered as bcm

    orig = bcm.CenteredNS.start

    def start(self, *a, **k):
        self.tolerance = self.tolerance * tol_scale
        if perturb:
            rng = np.random.default_rng(seed)
            for c in self.u.components:
                c.interior = c.interior + perturb * rng.standard_normal(np.asarray(c.interior).shape)
        return orig(self, *a, **k)

    bcm.CenteredNS.start = start
    try:
        yield
    finally:
        bcm.CenteredNS.start = orig


CASES = {
    "static_drop": ("static_drop", {}),
    "capwave": ("capwave", {}),
    "bubble": ("bubble", {}),
    "R10 (1000,55) face": ("layers", dict(kind="poiseuille", drive="force", ratio=(1000.0, 55.0), position="face",
                                          n=32)),
}
VARIANTS = (("mean", 0.0, 1.0), ("min", 0.0, 1.0), ("mean", 1e-15, 1.0), ("min", 1e-15, 1.0), ("mean", 0.0, 0.1))


def job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    import cases.r0_252 as R

    case, (mode, perturb, scale) = a
    fn, kw = CASES[case]
    with varied(perturb, scale):
        r = getattr(R, fn)(mode=mode, **kw)
    if fn == "bubble":
        from cases.r0_252 import LAST

        r["u"] = LAST["u"].tolist() if r.get("u") is None else r["u"]
    return {"case": case, "mode": mode, "perturb": perturb, "tol_scale": scale, "steps": r["steps"],
            "cycles_total": r["cycles_total"], "cycles_max": r["cycles_max"],
            "not_converged_steps": r["not_converged_steps"], "umax_series": [p["umax"] for p in r["per_step"]],
            "u": r["u"]}


def main():
    import multiprocessing as mp

    J = [(c, v) for c in CASES for v in VARIANTS]
    with mp.get_context("spawn").Pool(6) as pool:
        res = pool.map(job, J)
    with open(os.path.join("docs", "figures", "r0_252_iv.json"), "w") as fh:
        json.dump(res, fh, default=float)
    for c in CASES:
        rs = {(r["mode"], r["perturb"], r["tol_scale"]): r for r in res if r["case"] == c}
        base = np.array(rs[("mean", 0.0, 1.0)]["u"])

        def d(key):
            return float(np.abs(np.array(rs[key]["u"]) - base).max())

        print(c, "min-mean %.2e" % d(("min", 0.0, 1.0)), "floor(mean) %.2e" % d(("mean", 1e-15, 1.0)),
              "floor(min) vs min %.2e" % float(np.abs(np.array(rs[("min", 1e-15, 1.0)]["u"]) -
                                                     np.array(rs[("min", 0.0, 1.0)]["u"])).max()),
              "control(tol/10) %.2e" % d(("mean", 0.0, 0.1)), flush=True)


if __name__ == "__main__":
    main()
