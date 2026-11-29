"""監修 PR #235：R6・R7 を、現行の定義（design/168：漂流と寄生流を分ける）で読むとどうなるか。入口の configured() と
static_drop をそのまま使い、各ステップの後に質量加重の平均速度 U を足して記録する。usage: PYTHONPATH=. python audit/pr235/drift.py"""
import os, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")
OFF = ((0.0, 0.0), (0.5, 0.0), (0.3, 0.2), (0.25, 0.25), (0.1, 0.4))


def job(a):
    warnings.filterwarnings("ignore")
    name, off, curv = a
    from cases import r0_eval as E, r0_parts as P
    from basilisk_cupy.interface import two_phase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    conf = E.config(name)
    rec = {"drift": 0.0, "par": 0.0, "umax": 0.0, "drift_late": 0.0, "par_late": 0.0}
    holder = {}
    with E.configured(conf):
        init = two_phase.TwoPhase.__init__

        def keep(self, *x, **k):
            holder["tp"] = self
            init(self, *x, **k)

        two_phase.TwoPhase.__init__ = keep
        orig = CenteredNS.step

        def step(self):
            orig(self)
            f = np.clip(np.asarray(holder["tp"].f.interior), 0, 1)
            rho = f * (1 - 1e-3) + 1e-3
            u = [np.asarray(c.interior) for c in self.u.components]
            U = [float((rho * c).sum() / rho.sum()) for c in u]
            d = float(np.hypot(*U))
            p = float(np.hypot(u[0] - U[0], u[1] - U[1]).max())
            rec["drift"], rec["par"] = max(rec["drift"], d), max(rec["par"], p)
            rec["umax"] = max(rec["umax"], float(np.hypot(u[0], u[1]).max()))
            if self.clock.t >= 0.5:
                rec["drift_late"], rec["par_late"] = max(rec["drift_late"], d), max(rec["par_late"], p)

        CenteredNS.step = step
        try:
            pc = {"conserving": conf["conserving"], "fixes": conf.get("fixes"), "project_start": conf.get("project_start", False),
                  "face_density": conf["face_density"], "viscosity_mean": "arithmetic", "tolerance": conf.get("tolerance")}
            r = P.static_drop(n=32, curvature=curv, offset=off, conf=pc)
        finally:
            CenteredNS.step = orig
            two_phase.TwoPhase.__init__ = init
    rec["entry_umax"] = r["umax"]
    return a, rec


if __name__ == "__main__":
    J = [(c, o, "numerical") for c in ("r0", "basilisk", "conserving-base") for o in OFF]
    J += [(c, o, "exact") for c in ("r0", "conserving-base") for o in ((0.0, 0.0), (0.3, 0.2))]
    with mp.get_context("spawn").Pool(10, maxtasksperchild=1) as pool:
        out = dict(pool.map(job, J, chunksize=1))
    print("R7 N=32, t = 1: max over the run of drift |U|, parasitic max|u - U|, combined max|u| (entry's umax in brackets)")
    for c in ("r0", "basilisk", "conserving-base"):
        for o in OFF:
            r = out[(c, o, "numerical")]
            print("  %-16s %-12s drift %.3e  parasitic %.3e  max|u| %.3e (%.3e)" % (c, o, r["drift"], r["par"], r["umax"], r["entry_umax"]))
        print("  %-16s WORST        drift %.3e  parasitic %.3e  max|u| %.3e" % (c, *(max(out[(c, o, "numerical")][k] for o in OFF) for k in ("drift", "par", "umax"))))
    print("R6 exact curvature, N=32, t in [0.5, 1]: drift and parasitic")
    for c in ("r0", "conserving-base"):
        for o in ((0.0, 0.0), (0.3, 0.2)):
            r = out[(c, o, "exact")]
            print("  %-16s %-12s drift %.2e  parasitic %.2e" % (c, o, r["drift_late"], r["par_late"]))
