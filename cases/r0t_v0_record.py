"""#240: the recorder of every V0 / V1 run (the user's instruction 3-3, #240's body): the inner viscous solves, the
pressure solves and the outer coupled iterations SEPARATELY; the cost of each (wall time); the approximate
projection's residual R_p (dt max |div interp(u)|, the centred velocity's, ``CenteredNS.divergence_residuals``) at
the end of each recorded step; the number of the viscous solves at their limit and their largest residual (a run
with an unconverged solve is not used for a verdict: #252); the coarse density of the viscous multigrid (main has
only the child average); the host reads (``backend.to_float`` / ``to_numpy``: on a GPU, the syncs); PC-1's inner
solves (``pc1_inner`` filled by cases.r0t_v0_pc1).

    with recorded() as rec:
        ... build and step a CenteredNS ...
    rec["solves"], rec["steps"], rec["host_reads"]
"""

from __future__ import annotations

import contextlib
import importlib
import math
import time

SITES = (("basilisk_cupy.linear.viscosity", "viscous"), ("basilisk_cupy.terms.viscous", "viscous"),
         ("basilisk_cupy.linear.poisson", "pressure"))


def _solve_record():
    return {"solves": 0, "cycles": 0, "at_limit": 0, "unconverged": 0, "nonfinite": 0, "max_residual": 0.0,
            "max_residual_over_tolerance": 0.0, "seconds": 0.0}


@contextlib.contextmanager
def recorded(every_step=True, r_p=True):
    from basilisk_cupy import backend
    from basilisk_cupy.linear.multigrid import NITERMAX
    from basilisk_cupy.time import basilisk_centered as bcm

    rec = {"solves": {"viscous": _solve_record(), "pressure": _solve_record()}, "steps": [], "host_reads": 0,
           "pc1_inner": [], "viscous_rho_coarsening": getattr(bcm.CenteredNS, "viscous_rho_coarsening",
                                                               "mean (main: the child average only)")}
    saved = []
    for modname, kind in SITES:
        mod = importlib.import_module(modname)
        orig = mod.mg_solve
        r = rec["solves"][kind]

        def solve(*a, _o=orig, _r=r, **k):
            t0 = time.perf_counter()
            st = _o(*a, **k)
            _r["seconds"] += time.perf_counter() - t0
            _r["solves"] += 1
            _r["cycles"] += st.i
            _r["at_limit"] += st.i >= k.get("nitermax", NITERMAX)
            fin = math.isfinite(st.resa)
            _r["nonfinite"] += not fin
            if fin:
                _r["max_residual"] = max(_r["max_residual"], st.resa)
                if st.tolerance > 0:
                    _r["max_residual_over_tolerance"] = max(_r["max_residual_over_tolerance"], st.resa / st.tolerance)
            if not (fin and st.resa <= st.tolerance):
                _r["unconverged"] += 1
            return st

        saved.append((mod, "mg_solve", orig))
        mod.mg_solve = solve
    import sys

    for modname in [m for m in list(sys.modules) if m.startswith("basilisk_cupy")]:
        mod = sys.modules[modname]
        for name in ("to_float", "to_numpy"):
            if getattr(mod, name, None) is getattr(backend, name):     # every module's alias of the host read
                orig = getattr(mod, name)

                def wrap(*a, _o=orig, **k):
                    rec["host_reads"] += 1
                    return _o(*a, **k)

                saved.append((mod, name, orig))
                setattr(mod, name, wrap)
    orig_step = bcm.CenteredNS.step

    def step(self, *a, **k):
        before = {kd: dict(v) for kd, v in rec["solves"].items()}
        t0 = time.perf_counter()
        out = orig_step(self, *a, **k)
        sec = time.perf_counter() - t0
        if every_step:
            info = dict(getattr(self, "coupled_info", {}) or {})
            s = {"i": self.clock.i, "t": float(self.clock.t), "dt": float(self.clock.dt), "seconds": sec,
                 "outer_iterations": info.get("iterations"), "converged": info.get("converged"),
                 "momentum_residual": (self.coupled_residuals[-1] if getattr(self, "coupled_residuals", None)
                                       else None)}
            for kd, v in rec["solves"].items():
                s[kd + "_solves"] = v["solves"] - before[kd]["solves"]
                s[kd + "_cycles"] = v["cycles"] - before[kd]["cycles"]
                s[kd + "_seconds"] = v["seconds"] - before[kd]["seconds"]
            if s["outer_iterations"]:
                s["seconds_per_outer_iteration"] = sec / s["outer_iterations"]
            if r_p:
                n0 = rec["host_reads"]
                face, cell = self.divergence_residuals()
                rec["host_reads"] = n0                    # the diagnostics' own reads are not counted
                s["R_p"], s["face_divergence"] = cell, face
            rec["steps"].append(s)
        return out

    saved.append((bcm.CenteredNS, "step", orig_step))
    bcm.CenteredNS.step = step
    try:
        yield rec
    finally:
        for obj, name, orig in reversed(saved):
            setattr(obj, name, orig)


def usable(rec):
    """A run is usable for a verdict only if every solve converged (#252)."""
    return all(v["unconverged"] == 0 and v["nonfinite"] == 0 for v in rec["solves"].values())
