"""#319 V-3 Y0-5b (design/319 17.9 (3); F's decision: a stage-0 gate row) and the synthetic seeded records of Y0-8's
rows 27-32 (17.9 (4)).

Synthetic records are MADE BY the evaluation entry's own procedure (cases.r0_eval_seeded.seeded_loop, called as in
stage1.seeded: probe_s0=True, rule_e=True) with a fake ``one`` whose probe is stage1.FaceProbe's (the entry's
Probe.summary); nothing of the record's shape is written by hand.

Y0-5b (each on Y2 (45 degrees, the box centre, G-exact, N = 32) and Y3 (the drop, exact curvature, N = 32))
  (a) the seed-0 path (eps = 0 through FaceProbe) gives exactly the unperturbed run's fields (one step)
  (b) (PR #439) the initial projection converges at the run's tolerance (no unconverged solve in the run's count) and
      the divergence after it, h max|div| / U_ref (U_ref = 1), is within the steps' criterion tol x U_ref = 1e-10
      (17.9; C's minor), eps = 1e-10
  (c) eps1 (the first step's max |u_S - u_U|) >= 0.1 eps, eps = 1e-10
  (d) the reading: reading3.seeded_word on seeded_state of synthetic records (rows 27-32 of Y0-8, here as the
      seeded_state status and why), and the record's procedure is design/264 section 9's (PROCEDURE_S0) with the rule
      E entry present (F's record on PR #436, condition 1)
  (e) a run that exceeds the speed cap is recorded as diverged and seeded_state reads FAIL (F's condition 2): a Y2
      run with the cap lowered for the check only (stage1.SPEED_CAP patched to 1e-30 inside the check)
"""

from __future__ import annotations

import numpy as np

A = 2.0 ** -33              # a synthetic base level (exact binary multiples keep g = 1.5 exact)


def synth_seeded(row="Y3", scen=None):
    """A seeded record of ``row`` (Y2: speed / component; Y3: parasitic / drift) from seeded_loop with a fake one.
    scen: {"g": {q: g}, "stopped": run name, "lin": ratio S2/S1, "s0_rise": True, "m1_low": True, "drop_S2": True}."""
    from cases.r0_eval_seeded import CRITERIA, seeded_loop
    from prototypes.mac_v3.stage1 import FaceProbe, entry_record

    scen = scen or {}
    if row == "Y2":
        window, qs, absq = (0.0, 20.0), ["speed"], ["component"]
    else:
        window, qs, absq = (0.5, 1.0), ["parasitic", "drift"], ["parasitic", "drift"]
    a, b = window
    t = np.linspace(0.0, b, 321)[1:]
    calls = []

    def level(name, q, tt):
        if name == "U":
            return 2.0 ** -50 + 0.0 * tt
        if name == "S0":
            base = 1e-12                                  # its entry level eps1 = eps0 (rule E: no rise)
            if scen.get("s0_rise"):
                return np.where(tt <= a + (b - a) / 8, base, base * 64)
            return base + 0.0 * tt
        if scen.get("m1_low"):
            return 2.0 ** -49 + 0.0 * tt
        lvl = A * (8.0 if name == "S2" else 1.0) * (scen.get("lin", 8.0) / 8.0 if name == "S2" else 1.0)
        g = scen.get("g", {}).get(q, 1.0)
        k = np.clip(np.ceil((tt - a) / ((b - a) / 8)), 1, 8)
        return np.where(k >= 8, lvl * g, lvl)

    def one(eps, ref, tol_scale=1.0):
        if eps == 0:
            name = "U"
        elif eps == 1e-12:
            name = "S0"
        elif calls and calls[-1][0] == "S1" and abs(eps - 10 * calls[-1][1]) <= 1e-9 * eps:
            name = "S2"                                   # seeded_loop runs S2 = 10 eps right after its S1
        else:
            name = "S1"
        calls.append((name, eps))
        pr = FaceProbe(eps, ref)
        p = pr.p
        first = np.full(4, eps)
        p.first, p.first_um = first, np.zeros(2)
        p.eps1 = float(eps) if eps else 0.0
        p.eps1_q = {q: p.eps1 for q in qs + absq}
        stop = scen.get("stopped") == name
        tt = t[: len(t) // 3] if stop else t
        p.t = tt.tolist()
        for q in dict.fromkeys(qs + absq):
            p.q[q] = level(name, q, tt).tolist()
        rec = {"status": "STOPPED" if stop else "DONE", "tolerance": 1e-10 * tol_scale, "eps": eps}
        entry_record(rec, 0, 0, 10, not stop)
        rec["probe"] = p.summary(window, list(dict.fromkeys(qs + absq)))
        return rec, (first, np.zeros(2), ("Ut" if tol_scale != 1.0 else "U") if eps == 0 else None)

    rec = {"seeded": True, "row": row, "case": "synthetic", "case_args": dict(scen), "window": list(window),
           "quantities": qs, "abs_quantities": absq, "record_only": row == "Y2", "criteria": CRITERIA,
           "attempts": []}
    rec = seeded_loop(rec, one, qs, absq, probe_s0=True, rule_e=True)
    if scen.get("drop_S2") and rec.get("attempts"):
        rec["attempts"][-1].pop("S2", None)
    return rec


def state(rec):
    from cases.r0_eval_seeded import seeded_state
    return seeded_state(rec)


def direct_step(row, kw):
    """One step of the same configuration, built without FaceProbe and without the perturbation code."""
    import math

    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.grid3 import Grid3, S1Box
    n = kw["n"]
    if row == "Y2":
        from prototypes.mac_v3.gravity import gravity_force
        g = Grid3(n, False, False, rho=(1.0, 1e-3))
        th = math.radians(kw["theta"])
        G = (-math.sin(th), -math.cos(th))
        f = S.y2_fraction(n, kw["theta"], kw["off"])
        pg = S.exact_phi_gamma(kw["theta"], kw["off"])
        I = S1Box(g, force=lambda t, ff, f_old=None: gravity_force(g, ff, G, "exact", pg, f_old=f_old), tol=S.TOL, uref=1.0)
        u, v = g.zeros()
        f, u, v = I.step(f, u, v, 0.0, 0.098 / n)
    else:
        from cases.r0_shear import MU, RHO
        from prototypes.mac_v3.s1v3 import S1V3
        from prototypes.mac_v3.surface import tension_force
        from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
        from prototypes.mac_v3.y0 import initial_fraction
        g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
        gf = Grid3(n, True, True, rho=RHO)
        f = initial_fraction(n, "drop")
        # #445: the design's force timing (P: f^n; C1, C2: f^{n+1} with phi_bar), as the run function
        I = S1V3(g, force_ff=lambda t, ff, fo: tension_force(gf, ff, 1.0, "exact", 1.0 / S.R_DROP, f_old=fo),
                 tol=S.TOL, uref=1.0)
        u, v = g.zeros()
        f, u, v = I.step(f, u, v, 0.0, S.capillary_dt(n))
    return np.concatenate([u.ravel(), v.ravel()])


def y05b():
    import contextlib

    from cases.r0_eval_seeded import PROCEDURE_S0
    from prototypes.mac_v3 import reading3 as R3
    from prototypes.mac_v3 import stage1 as S

    out = {}
    eps = 1e-10
    one_step = {"Y2": dict(theta=45.0, off=0.0, n=32, form="exact", t_end=0.098 / 32),
                "Y3": dict(n=32, curvature="exact", t_end=S.capillary_dt(32))}
    for row, kw in one_step.items():
        fn = S.y2_run if row == "Y2" else S.drop_run
        plain, pp = fn(**kw)
        direct = direct_step(row, kw)                      # the solver stepped once without FaceProbe
        same = bool(np.array_equal(pp.p.last_u, direct))
        pert, ps = fn(probe=S.FaceProbe(eps, (pp.p.first, pp.p.first_um, "U")), **kw)
        div_u, div_s = plain["div0"], pert["div0"]            # after the initial projection (before the steps)
        e1 = ps.p.eps1
        unconv = pert["solves"]["pressure"]["unconverged"]
        b_ok = bool(unconv == 0 and div_u <= 1e-10 and div_s <= 1e-10)   # tol x U_ref (C's minor)
        out[row] = {"a_same": same, "b_div_unperturbed": div_u, "b_div_perturbed": div_s, "b_unconverged": unconv,
                    "b_ok": b_ok, "c_eps1": e1, "c_ok": bool(e1 >= 0.1 * eps),
                    "pass": bool(same and b_ok and e1 >= 0.1 * eps)}
    # (d) synthetic records through seeded_state and reading3's mapping (17.9 (4))
    want = [("PASS", {}, "PASS", "in"), ("g drift 1.6", {"g": {"drift": 1.6, "parasitic": 1.25}}, "FAIL", "out"),
            ("S1 stopped", {"stopped": "S1"}, "FAIL", "failed"), ("linearity 400 / 8", {"lin": 400.0}, "INVALID",
                                                                     "unconfirmed"),
            ("rule G", {"s0_rise": True}, "INVALID", "unconfirmed"), ("S2 absent", {"drop_S2": True}, "MISSING",
                                                                       "unconfirmed"),
            ("premise m1", {"m1_low": True}, "INVALID", "unconfirmed")]
    rows = []
    for label, scen, st_want, word_want in want:
        rec = synth_seeded("Y3", scen)
        st = state(rec)
        rows.append({"case": label, "status": st["status"], "why": st.get("why"), "word": R3.seeded_word(st),
                     "procedure_ok": rec.get("procedure") == PROCEDURE_S0, "rule_E": "rule_E" in rec,
                     "ok": bool(st["status"] == st_want and R3.seeded_word(st) == word_want
                                and rec.get("procedure") == PROCEDURE_S0 and "rule_E" in rec)})
    out["d"] = {"rows": rows, "pass": all(r["ok"] for r in rows)}
    # (e) the speed cap -> diverged -> seeded_state FAIL (by divergence)
    with contextlib.ExitStack():
        old = S.SPEED_CAP
        S.SPEED_CAP = 1e-30
        try:
            r, _ = S.y2_run(theta=45.0, off=0.0, n=32, form="exact", t_end=3 * 0.098 / 32)
        finally:
            S.SPEED_CAP = old
    syn = synth_seeded("Y2", {"stopped": "S0"})
    st = state(syn)
    out["e"] = {"status": r["status"], "diverged": r.get("diverged"), "steps": r["steps"],
                "synthetic_state": st["status"], "synthetic_why": st.get("why"),
                "pass": bool(r["status"] == "STOPPED" and r.get("diverged") and r["steps"] == 1
                             and st["status"] == "FAIL" and "diverged" in str(st.get("why")))}
    out["pass"] = all(out[k]["pass"] for k in ("Y2", "Y3", "d", "e"))
    return out
