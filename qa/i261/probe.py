"""E (QA), issue #261: rerun representative density-ratio-1000 experiments, recording every multigrid solve.
Criterion (fixed in #261 before measuring): a conclusion is "not affected" if NO viscous solve ends at the iteration
limit or above its tolerance (a non-finite residual counts as not reached).

    PYTHONPATH=<tree> python probe.py <case> <out.json>        (cwd = tree; one thread; CPU)
The library is not changed: linear.viscosity.mg_solve / linear.poisson.mg_solve are wrapped."""
import json, math, os, subprocess, sys, time, warnings

sys.path.insert(0, os.getcwd())
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import importlib
_p = importlib.import_module("basilisk_cupy.linear.poisson")      # the modules: linear re-exports functions
_v = importlib.import_module("basilisk_cupy.linear.viscosity")     # of the same names
from basilisk_cupy.linear.multigrid import NITERMAX
from basilisk_cupy.time.basilisk_centered import CenteredNS

STEP = [0]
_step = CenteredNS.step
def step(self, *a, **k):
    STEP[0] = self.clock.i + 1
    return _step(self, *a, **k)
CenteredNS.step = step

REC = {}
def wrap(mod, label):
    orig = mod.mg_solve
    r = REC[label] = {"solves": 0, "unconverged": 0, "at_limit": 0, "nonfinite": 0, "max_cycles": 0,
                      "max_resid": 0.0, "max_resid_over_tol": 0.0, "first_bad_step": None, "last_bad_step": None,
                      "bad_steps": 0, "last_step": 0}
    def solve(*a, **k):
        s = orig(*a, **k)
        r["solves"] += 1
        r["max_cycles"] = max(r["max_cycles"], s.i)
        r["at_limit"] += s.i >= k.get("nitermax", NITERMAX)
        finite = math.isfinite(s.resa)
        r["nonfinite"] += not finite
        if finite:
            r["max_resid"] = max(r["max_resid"], s.resa)
            r["max_resid_over_tol"] = max(r["max_resid_over_tol"], s.resa / s.tolerance)
        if not (finite and s.resa <= s.tolerance):
            r["unconverged"] += 1
            if r["first_bad_step"] is None:
                r["first_bad_step"] = STEP[0]
            if r["last_bad_step"] != STEP[0]:
                r["bad_steps"] += 1
            r["last_bad_step"] = STEP[0]
        r["last_step"] = max(r["last_step"], STEP[0])
        return s
    mod.mg_solve = solve
wrap(_v, "viscous")
wrap(_p, "pressure")


def run(case):
    from cases import r0_time179 as T
    MU = (1e-2, 1e-2 / 55.0)
    if case == "n122_E3_band2_viscous":          # note 122: free stream, viscous, full (with E3): diverged
        from cases.r0_combined import _job
        r = _job(("free", "full", dict(name="band2", ratio=1e3, U=(1.0, 0.37), mu=MU)))
        return {k: r.get(k) for k in ("max_err", "steps")}
    if case.startswith("n122_E3_"):              # note 122's other decisive runs: column / drop / vortex (N)
        from cases.r0_combined import _job
        w = case.split("_")[2]
        if w == "vortex":
            r = _job(("vortex", "full", dict(n=int(case.split("_")[3]), mu=MU)))
            return {k: r.get(k) for k in ("momentum_change", "steps", "failed")}
        r = _job(("free", "full", dict(name=w, ratio=1e3, U=(1.0, 0.37), mu=MU)))
        return {k: r.get(k) for k in ("max_err", "steps")}
    if case == "n123_E3band1_kappa10":           # note 123: E3 band form, kappa_L = 10: grows
        from cases.r0_trials import kappa_drop
        r = kappa_drop("E3band1", 10.0)
        return {k: r.get(k) for k in ("max_err", "steps")}
    if case in ("n130_poiseuille_base", "n130_poiseuille_a"):
        from cases.r0_198 import poiseuille
        r = poiseuille(mod="base" if case.endswith("base") else "a", ratio=1000.0, dtn=0.1, offset=0.0, t_end=8.0)
        return {k: r.get(k) for k in ("t", "steps", "blew", "xdev_second", "f_change", "error_L2")}
    if case in ("r10_force_centre", "r10_force_face"):    # PR #235's entry (its tree), config r0, (1000, 55), N = 16
        from cases import r0_eval as E
        out = E.run_one(E.config("r0"), "layers", dict(kind="poiseuille", n=16, ratio=(1000.0, 55.0),
                        position=case.split("_")[-1], tolerance=1e-10, mu1=1.0, drive="force"))
        return {"steps": out.get("steps"), "failed": out.get("failed"),
                "L2": [x["error"]["all"]["L2"] for x in out.get("rows", [])]}
    if case == "t4_kappa20_d1":
        r = T._t4_one(("kappa", "d1", dict(kappa=20)))
        return {k: r.get(k) for k in ("max_err", "steps", "failed")}
    if case == "t4_bubble_d1":
        r = T._t4_one(("bubble", "d1", dict(case=2, n=32)))
        return {k: r.get(k) for k in ("v_max", "yc_end", "mass", "steps", "failed")}
    raise SystemExit("unknown case " + case)


t0 = time.time()
result = run(sys.argv[1])
json.dump({"case": sys.argv[1], "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
           text=True).stdout.strip(), "result": result, "solvers": REC, "seconds": time.time() - t0},
          open(sys.argv[2], "w"), indent=1, default=float)
