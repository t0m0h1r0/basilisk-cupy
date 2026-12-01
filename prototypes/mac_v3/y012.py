"""#319 V-3 Y0-12 (#445, F's decision (A): the stage-0 additions with the fix of the force timing, design/240 3.2).

(a) the static balance (Y3's form): the drop, exact curvature, N = 32, to t = 0.2: the parasitic and the drift (stage1's
    definitions) <= 1e-8 at every step; the t = 0 residual acceleration (gravity.residual_acceleration of the CSF force)
    <= 1e-11.
(b) the force timing
    (b1) the calls: one step of S1V3 (force_ff) and of S1Box (a 3-argument force) record the arguments: the predictor
         gets (f^n, None), C1 and C2 get (f^{n+1}, f^n) -- compared by identity with the step's input and output f.
    (b2) phi_bar's rule on a 4-cell example: both times defined -> the mean; only the new -> the new; only the old ->
         NaN; neither -> NaN.
    (b3) a wrong timing fails: Y4's U configuration (height functions, N = 32) to t = 0.2 -- the parasitic's max <= 0.1
         with the design's timing, and > 0.1 with the mutant that gives the corrections the OLD f (stage 1's form).
         Disclosure: the line 0.1 is set after A had seen stage 1's record (the old form crossed 0.1 at t = 0.070) and
         C's check on #445 (the design's form: 0.052 over t <= 1).
"""

from __future__ import annotations

import numpy as np


def static_balance():
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.gravity import residual_acceleration
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.surface import tension_force
    from prototypes.mac_v3.y0 import initial_fraction
    from cases.r0_shear import RHO
    r, _ = S.drop_run(n=32, curvature="exact", t_end=0.2)
    gf = Grid3(32, True, True, rho=RHO)
    f = initial_fraction(32, "drop")
    acc = residual_acceleration(gf, f, *tension_force(gf, f, 1.0, "exact", 1.0 / S.R_DROP))
    par = max(r["probe"]["run_max"]["parasitic"], 0.0)
    dri = r["probe"]["run_max"]["drift"]
    return {"status": r["status"], "parasitic_max": par, "drift_max": dri, "acc0": acc,
            "pass": bool(r["status"] == "DONE" and par <= 1e-8 and dri <= 1e-8 and acc <= 1e-11)}


def calls():
    from cases.r0_shear import MU, RHO
    from prototypes.mac_v3.grid3 import Grid3, S1Box
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import initial_fraction
    n = 32
    f = initial_fraction(n, "drop")
    out = {}
    for name in ("S1V3", "S1Box"):
        rec = []

        def force(t, ff, f_old=None):
            rec.append((ff, f_old))
            return np.zeros((n, n)), np.zeros((n, n))
        if name == "S1V3":
            g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
            I = S1V3(g, force_ff=force, tol=1e-10, uref=1.0)
        else:
            g = Grid3(n, True, True, rho=RHO)
            I = S1Box(g, force=force, tol=1e-10, uref=1.0)
        u, v = g.zeros()
        u = u + 0.1
        f_in = f.copy()
        f_out, _, _ = I.step(f_in, u, v, 0.0, 1e-3)
        ok = (len(rec) == 3 and rec[0][0] is f_in and rec[0][1] is None
              and all(r[0] is f_out and r[1] is f_in for r in rec[1:]))
        out[name] = {"calls": len(rec), "ok": bool(ok)}
    out["pass"] = all(v["ok"] for v in out.values())
    return out


def phibar_rule():
    from prototypes.mac_v3.gravity import phi_bar
    nan = np.nan
    new, old = np.array([1.0, 2.0, nan, nan]), np.array([3.0, nan, 4.0, nan])
    got = phi_bar(new, old)
    ok = got[0] == 2.0 and got[1] == 2.0 and np.isnan(got[2]) and np.isnan(got[3])
    return {"got": [None if np.isnan(x) else float(x) for x in got], "pass": bool(ok)}


def wrong_timing():
    import prototypes.mac_v3.s1v3 as M
    from prototypes.mac_v3 import stage1 as S
    good, _ = S.drop_run(n=32, curvature="hf", t_end=0.2)
    orig = M.S1V3._Fs

    def mutant(self, t, f, f_old):                          # the corrections get the OLD f (stage 1's form)
        return orig(self, t, f_old if f_old is not None else f, None)
    M.S1V3._Fs = mutant
    try:
        bad, _ = S.drop_run(n=32, curvature="hf", t_end=0.2)
    finally:
        M.S1V3._Fs = orig
    g_par, b_par = good["probe"]["run_max"]["parasitic"], bad["probe"]["run_max"]["parasitic"]
    return {"design": {"status": good["status"], "parasitic_max": g_par},
            "mutant_old_f": {"status": bad["status"], "parasitic_max": b_par},
            "pass": bool(good["status"] == "DONE" and g_par <= 0.1 and (b_par > 0.1 or bad["status"] != "DONE"))}


def y012():
    out = {"a_static": static_balance(), "b1_calls": calls(), "b2_phibar": phibar_rule(), "b3_timing": wrong_timing()}
    out["pass"] = all(v["pass"] for v in out.values())
    return out
