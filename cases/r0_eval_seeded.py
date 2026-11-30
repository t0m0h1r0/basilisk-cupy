"""#264 (design/264 sections 2.2-2.5 and 7, design/168 R5 / R6 / R7, the user's decision (b) of 2026-11-29): the
seeded-perturbation runs of the evaluation entry and their verdicts, fixed before the measurement.

R5, R6 (and R6's extended record): one compound job per placement (``run_seeded``, called by ``r0_eval.run_one`` for
``fn == "seeded"``), in one worker, in this order:
  U       the unperturbed run (the same case and arguments as the row's own run; the probe below only reads).
  n0      per quantity, the largest value of U's FIRST interval of the window W (W cut in 8 equal intervals).
  eps     max(1e-12, 100 max_q n0_q) (R6: one eps for both quantities, from the larger n0). n0 > 1e-8: the seeded
          runs are NOT RUN (U already breaks 1e-8 in the window's first interval).
  S1, S2  eps and 10 eps: after ``start()`` and before the first step, ``eps * (2 U(0, 1) - 1)`` added to the cell
          velocities, drawn ONCE with ``numpy.random.default_rng(20261129)`` in the shape (component, i, j) on the
          host, then sent to the device; the ghosts filled again.
  checks  (1) eps1 = max |u_S - u_U| after the first step >= 0.1 eps, (2) per quantity m_1(S) >= 30 n0. Not met: eps
          x 10 (capped at 1e-6: the last attempt is eps = 1e-6) and both run again; every attempt kept. S2 is run
          when S1 is usable and meets the checks (S2 at 10 eps also when eps = 1e-6).
  record  every run's record (``run_one``'s, with ``probe``: the window's 8 interval maxima per quantity, the
          largest over the run and over the window, eps1, the largest |f - f0|, a thinned series).
The verdicts (``seeded_state``, design/264 section 2.5, in the table's order) and the breakdown (``breakdown``,
section 7.2: I / A / X) are computed from the record only (rejudgeable). R7: the median reading (``median_rows``,
section 7.3: three runs with the existing 1e-12 spread perturbation, seeds 1, 2, 3, at every position).

design/264 section 8 (decided after E's review of PR #288): U_ref of a perturbed run is the placement's (the
unperturbed field's speed, 1 at rest; r0_eval's monitor); every run run enters R4; R5's absolute condition, its
NOT RUN and the breakdown read A_U (the largest velocity COMPONENT, ``abs_quantities``) in the window, the envelope,
n0, eps, the floor and the checks read the speed; eps is capped at 1e-6.
Quantities: "speed" = max over cells of |u| (R5; the monitor's largest speed, #168 minor 3), "parasitic" =
max |u - U_m| and "drift" = |U_m| with U_m the mass-weighted mean velocity (R6; as cases.r0_parts.static_drop).
"""

from __future__ import annotations

import math
import time

import numpy as np

SEED = 20261129               # design/264 section 2.5: fixed, not a configuration choice
EPS_MIN, EPS_MAX = 1e-12, 1e-6
NOISE_FACTOR = 100.0          # eps = max(1e-12, 100 n0)
FLOOR_FACTOR = 3.0            # m_k below 3 n0 read as 3 n0 (n0 = 0: 1e-14) in g
ZERO_FLOOR = 1e-14
PRE_EPS1, PRE_M1 = 0.1, 30.0  # eps1 >= 0.1 eps, m_1 >= 30 n0
LIN_RANGE = (3.0, 30.0)       # m_k(10 eps) / m_k(eps)
LIN_ABOVE = 10.0              # intervals k >= 2 read for the linearity when both m_k >= 10 x the floor
G_LIMIT = 1.5
ABS_LIMIT = 1e-8
BREAK_84, BREAK_81 = 2.5, 10.0
S0_EPS = 1e-12                # design/264 section 9 (PR #295, NOT the formal procedure yet): the probe run's seed
PROCEDURE_S0 = "design/264 section 9 (S0 probe, rules G and L)"
PROBE_GUARD = 10.0            # rule G: max_{k>=2} m_k(S0) <= 10 n0 (design/264 9.7.5)
RULE_E = "design/264 9.8.2 (rule E, 3rd edition; PR #298, the user's conditional approval 2026-11-30)"
RULE_E_ENABLED = True         # judge 2026-11-30h: section 9 with the rules L, G and E
RULE_E_RISE, RULE_E_ENTRY, RULE_E_DROP, RULE_E_TOL = 1.5, 10.0, 3.0, 0.1
CRITERIA = {"seed": SEED, "eps": [EPS_MIN, EPS_MAX], "noise_factor": NOISE_FACTOR, "floor_factor": FLOOR_FACTOR,
            "zero_floor": ZERO_FLOOR, "pre_eps1": PRE_EPS1, "pre_m1": PRE_M1, "linearity": list(LIN_RANGE),
            "linearity_above_floor": LIN_ABOVE, "g_limit": G_LIMIT, "abs_limit": ABS_LIMIT,
            "breakdown": [BREAK_84, BREAK_81], "design": "design/264 sections 2.2-2.5, 7; design/168 R5-R7"}


# --- the probe: the perturbation after start() and the per-step quantities ---------------------------------------------
class Probe:
    """Entered by ``r0_eval.monitored`` (``_PROBE``): ``start(ns)`` after ``CenteredNS.start``, ``step(ns)`` after
    every step. Only the first solver started is read (each case builds one)."""

    def __init__(self, eps=0.0, ref_first=None):
        self.ref_name = None
        if isinstance(ref_first, tuple):              # (the reference's first field, its first mass-weighted mean
            if len(ref_first) == 3:                   # [, its name "U" / "Ut"]) (rule E, 9.8.2)
                ref_first, self.ref_um, self.ref_name = ref_first
            else:
                ref_first, self.ref_um = ref_first
        else:
            self.ref_um = None
        self.eps, self.ref_first = float(eps), ref_first
        self.nsid, self.first, self.eps1, self.f0 = None, None, None, None
        self.first_um, self.eps1_q = None, {}
        self.t, self.q, self.df = [], {}, 0.0

    def start(self, ns):
        if self.nsid is not None:
            return
        from basilisk_cupy.backend import to_numpy

        self.nsid = id(ns)
        comps = list(ns.u.components)
        shape = (len(comps),) + tuple(to_numpy(comps[0].interior).shape)
        self.drawn_shape = list(shape)
        u0 = np.stack([to_numpy(c.interior) for c in comps])
        sp = float(np.sqrt((u0 ** 2).sum(axis=0)).max())
        self.uref_placement = sp if sp > 0 else 1.0       # design/264 8.1: before the perturbation
        if self.eps > 0:
            d = self.eps * (2.0 * np.random.default_rng(SEED).random(shape) - 1.0)   # once, (component, i, j)
            for k, c in enumerate(comps):
                c.interior = c.interior + ns.grid.xp.asarray(d[k])
                c.fill_ghosts()
        tp = self._tp(ns)
        self.f0 = to_numpy(tp.f.interior).copy() if tp is not None else None

    @staticmethod
    def _tp(ns):
        from cases import r0_eval

        return r0_eval._REG.get(id(ns))

    def step(self, ns):
        if id(ns) != self.nsid:
            return
        from basilisk_cupy.backend import to_numpy

        u = np.stack([to_numpy(c.interior) for c in ns.u.components])
        self.last_u = u                               # design/264 9.9.2: the final field's digest (F, PR #309)
        first_step = self.first is None
        if first_step:
            self.first = u.copy()
            if self.ref_first is not None and self.ref_first.shape == u.shape:
                self.eps1 = float(np.sqrt(((u - self.ref_first) ** 2).sum(axis=0)).max())
            elif self.ref_first is None:
                self.eps1 = float(np.sqrt((u ** 2).sum(axis=0)).max())
            if self.eps1 is not None:
                self.eps1_q["speed"] = self.eps1          # rule E's entry level in the read quantity (9.8.2)
        self.t.append(float(ns.clock.t))
        vals = {"speed": float(np.sqrt((u ** 2).sum(axis=0)).max()),
                "component": float(np.abs(u).max())}       # design/264 8.3: R5's absolute condition (A_U)
        tp = self._tp(ns)
        if tp is not None:
            from cases.r0_parts import momentum

            P, M = momentum(tp, ns)
            Um = P / M
            if first_step:
                self.first_um = Um.copy()
                if self.ref_first is not None and self.ref_um is not None and self.ref_first.shape == u.shape:
                    du = (u - Um.reshape((-1,) + (1,) * (u.ndim - 1))) - \
                        (self.ref_first - self.ref_um.reshape((-1,) + (1,) * (u.ndim - 1)))
                    self.eps1_q["parasitic"] = float(np.sqrt((du ** 2).sum(axis=0)).max())
                    self.eps1_q["drift"] = float(np.hypot(*(Um - self.ref_um)[:2]))
            vals["drift"] = float(np.hypot(*Um[:2]))
            vals["parasitic"] = float(np.sqrt(sum((u[k] - Um[k]) ** 2 for k in range(len(Um)))).max())
            if self.f0 is not None:
                self.df = max(self.df, float(np.abs(to_numpy(tp.f.interior) - self.f0).max()))
        for k, v in vals.items():
            self.q.setdefault(k, []).append(v)

    def summary(self, window, quantities):
        T = np.asarray(self.t)
        a, b = float(window[0]), float(window[1])
        out = {"window": [a, b], "eps": self.eps, "seed": SEED if self.eps > 0 else None,
               "drawn_shape": getattr(self, "drawn_shape", None), "eps1": self.eps1, "eps1_q": dict(self.eps1_q),
               "eps1_ref": self.ref_name,
               "field_sha256": (__import__("hashlib").sha256(np.ascontiguousarray(self.last_u).tobytes()).hexdigest()
                                if getattr(self, "last_u", None) is not None else None),
               "f_change_max": self.df,
               "t_last": float(T[-1]) if T.size else None, "steps_read": int(T.size), "intervals": {},
               "window_max": {}, "run_max": {}, "series": {}, "series_t": T[:: max(1, T.size // 400)].tolist()}
        reached = T.size and T[-1] >= b * (1 - 1e-9) - 1e-12
        for q in quantities:
            x = np.asarray(self.q.get(q, []), dtype=float)
            iv = []
            for k in range(8):
                lo, hi = a + (b - a) * k / 8, a + (b - a) * (k + 1) / 8
                sel = ((T >= lo - 1e-12) if (k == 0 and a > 0) else (T > lo + 1e-15)) & (T <= hi + 1e-12)
                iv.append(float(x[sel].max()) if reached and x.size and sel.any() else None)
            out["intervals"][q] = iv
            inw = (T >= a - 1e-12) & (T <= b + 1e-12) if x.size else None
            out["window_max"][q] = float(x[inw].max()) if x.size and inw.any() else None
            out["run_max"][q] = float(x.max()) if x.size else None
            out["series"][q] = x[:: max(1, x.size // 400)].tolist()
        return out


# --- the compound job ---------------------------------------------------------------------------------------------------
def _state(run):
    from cases.r0_eval_judge import run_state

    return run_state({"r": run}, "r")[0] if run is not None else "MISSING"


def _checks(S, eps, n0, quantities):
    p = (S or {}).get("probe") or {}
    e1 = p.get("eps1")
    ok1 = isinstance(e1, float) and math.isfinite(e1) and e1 >= PRE_EPS1 * eps
    m1 = {q: ((p.get("intervals") or {}).get(q) or [None])[0] for q in quantities}
    ok2 = {q: m1[q] is not None and math.isfinite(m1[q]) and m1[q] >= PRE_M1 * n0[q] for q in quantities}
    return {"eps1": e1, "eps1_ok": ok1, "m1": m1, "m1_ok": ok2, "ok": bool(ok1 and all(ok2.values()))}


def run_seeded(conf, row, fn, kw, window, quantities, record_only=False, abs_quantities=None, probe_s0=False,
               rule_e=False):
    from cases import r0_eval

    t0 = time.time()
    quantities = list(quantities)
    absq = list(abs_quantities or quantities)       # design/264 8.3: the absolute condition's quantity (R5: A_U)

    def one(eps, ref, tol_scale=1.0):
        p = Probe(eps, ref)
        r0_eval._PROBE["p"] = p
        k = dict(kw)
        if tol_scale != 1.0:                        # rule E's S0t: the solvers' tolerance only, x tol_scale
            k["tolerance"] = tol_scale * (kw.get("tolerance") or conf.get("tolerance") or 1e-10)
        try:
            out = r0_eval.run_one(conf, fn, k)
        finally:
            r0_eval._PROBE["p"] = None
        out["probe"] = p.summary(window, list(dict.fromkeys(quantities + absq)))
        return out, (p.first, p.first_um, ("Ut" if tol_scale != 1.0 else "U") if eps == 0 else None)

    rec = {"seeded": True, "row": row, "case": fn, "case_args": dict(kw), "window": list(window),
           "quantities": quantities, "abs_quantities": absq, "record_only": record_only, "criteria": CRITERIA,
           "attempts": []}
    return seeded_loop(rec, one, quantities, absq, t0, probe_s0=probe_s0, rule_e=rule_e)


def s0t_wiring(rec, t):
    """S0t's checks (rule E only; never before the FAIL rows; design/264 9.8.2 with PR #305): Ut (the unperturbed
    run at the same tolerance) usable; precondition (1) read against Ut (eps1 >= 0.1 eps0, > 0); the record's seed
    and eps0 as S0's; the tolerance 1/10 of U's (and Ut's the same as S0t's). None when all hold; "MISSING:" prefix
    when Ut is absent."""
    ut = rec.get("Ut")
    if not isinstance(ut, dict):
        return "MISSING: Ut (the unperturbed run at S0t's tolerance) absent"
    st_u = _state(ut)
    if st_u is not None:
        return ("MISSING: Ut is %s" if st_u == "MISSING" else "Ut is %s") % st_u
    if ut.get("tolerance") != t.get("tolerance"):
        return "Ut's tolerance %s is not S0t's %s" % (ut.get("tolerance"), t.get("tolerance"))
    p = (t or {}).get("probe") or {}
    if p.get("eps1_ref") != "Ut":
        return "precondition (1) was not read against Ut"
    e1 = p.get("eps1")
    if not (_fin(e1) and e1 > 0 and e1 >= PRE_EPS1 * S0_EPS):
        return "precondition (1): eps1 = %s" % e1
    if p.get("eps") != S0_EPS or p.get("seed") != SEED:
        return "was not seeded as S0 (eps %s, seed %s)" % (p.get("eps"), p.get("seed"))
    tu, tt = (rec.get("U") or {}).get("tolerance"), t.get("tolerance")
    if not (_fin(tu) and _fin(tt) and abs(tt - RULE_E_TOL * tu) <= 1e-6 * tu):
        return "tolerance %s is not %g x U's %s" % (tt, RULE_E_TOL, tu)
    return None


def rule_e_raised(rec, q, run="S0"):
    """design/264 9.8.2: (the intervals where S0 rose above 1.5 r_k, r_k, eps_hat) for the quantity q; None when
    the entry level in the read quantity is absent (MISSING, never the speed's value: E's minor 3)."""
    e1 = (((rec.get(run) or {}).get("probe") or {}).get("eps1_q") or {}).get(q)
    m0 = (((rec.get(run) or {}).get("probe") or {}).get("intervals") or {}).get(q)
    mu = (((rec.get("U") or {}).get("probe") or {}).get("intervals") or {}).get(q)
    if not _fin(e1) or not m0 or not mu or None in m0 or None in mu:
        return None
    eh = min(e1, RULE_E_ENTRY * S0_EPS)
    r = [max(eh, x) for x in mu]
    return [k for k in range(8) if m0[k] > RULE_E_RISE * r[k]], r, eh


def seeded_loop(rec, one, quantities, absq, t0=None, probe_s0=False, rule_e=False):
    """The compound job's procedure (design/264 2.2, 8.3) with ``one(eps, ref_first) -> (run record with "probe",
    the first step's field)``: U, n0, eps, S1 / S2 and the retries, written into ``rec``. Shared by the evaluation
    entry and other experiments that read the same test (#178's scan, design/178 section 14)."""
    t0 = time.time() if t0 is None else t0
    U, first = one(0.0, None)
    rec["U"] = U
    if _state(U) is not None:
        rec["seeded_not_run"] = "the unperturbed run is not usable (%s)" % _state(U)
        rec["seconds"] = time.time() - t0
        return rec
    n0 = {q: (U["probe"]["intervals"].get(q) or [None])[0] for q in quantities}
    rec["n0"], rec["n0_run"] = n0, "U"
    if any(v is None or not math.isfinite(v) for v in n0.values()):
        rec["seeded_not_run"] = "n0 not measured"
        rec["seconds"] = time.time() - t0
        return rec
    n0max = max(n0.values())
    a1 = {q: (U["probe"]["intervals"].get(q) or [None])[0] for q in absq}     # A_U^(1) (design/264 8.3)
    rec["A_U1"] = a1
    if any(v is not None and v > ABS_LIMIT for v in a1.values()):
        rec["seeded_not_run"] = "A_U(1) = %.3g > 1e-8 (U breaks 1e-8 in the window's first interval)" % max(
            v for v in a1.values() if v is not None)
        rec["seconds"] = time.time() - t0
        return rec
    rec["breakdown_only"] = any((U["probe"]["window_max"].get(q) or 0.0) > ABS_LIMIT for q in absq)
    if probe_s0:                                     # design/264 9.2: n0 = max(U's, S0's first interval)
        rec["procedure"] = PROCEDURE_S0
        S0, _ = one(S0_EPS, first)
        rec["S0"] = S0
        e1 = (S0.get("probe") or {}).get("eps1")
        rec["checks_S0"] = {"eps1": e1, "eps1_ok": bool(_fin(e1) and e1 > 0 and e1 >= PRE_EPS1 * S0_EPS)}
        if _state(S0) is not None:
            rec["seeded_not_run"] = "the probe run S0 is not usable (%s)" % _state(S0)
            rec["seconds"] = time.time() - t0
            return rec
        s0 = {q: (S0["probe"]["intervals"].get(q) or [None])[0] for q in quantities}
        if any(v is None or not math.isfinite(v) for v in s0.values()):
            rec["seeded_not_run"] = "n0 not measured (S0)"
            rec["seconds"] = time.time() - t0
            return rec
        if rule_e:                                   # design/264 9.8.2: S0t only where S0 rose (not formal yet)
            rec["rule_E"] = RULE_E
            if any((rule_e_raised(rec, q) or ([1],))[0] for q in quantities) and one_tol_ok(one):
                # 9.8.2 (E's minor 1 on PR #297, PR #305): S0t is compared with Ut, the unperturbed run at the
                # SAME (1/10) tolerance, never with U (a tolerance change alone moves the field by ~3e-9 in R6)
                rec["Ut"], first_t = one(0.0, None, tol_scale=RULE_E_TOL)
                rec["S0t"], _ = one(S0_EPS, first_t, tol_scale=RULE_E_TOL)
        rec["n0_parts"] = {"U": dict(n0), "S0": s0}
        n0 = {q: max(n0[q], s0[q]) for q in quantities}
        rec["n0"], rec["n0_run"] = n0, "max(U, S0)"
        n0max = max(n0.values())
    eps = min(max(EPS_MIN, NOISE_FACTOR * n0max), EPS_MAX)      # 8.3: n0 above 1e-8 with A_U(1) not: eps = 1e-6
    rec["eps0"] = eps
    while True:
        S1, _ = one(eps, first)
        att = {"eps": eps, "S1": S1, "checks_S1": _checks(S1, eps, n0, quantities)}
        stop = _state(S1) is not None
        if not stop and att["checks_S1"]["ok"]:
            S2, _ = one(10 * eps, first)
            att["S2"] = S2
            att["checks_S2"] = _checks(S2, 10 * eps, n0, quantities)
            stop = _state(S2) is not None or att["checks_S2"]["ok"]
        rec["attempts"].append(att)
        if stop or eps >= EPS_MAX * (1 - 1e-12):
            break
        eps = min(10 * eps, EPS_MAX)
    rec["seconds"] = time.time() - t0
    return rec


def one_tol_ok(one):
    import inspect

    return "tol_scale" in inspect.signature(one).parameters


def sub_runs(rec, discarded=True):
    """[(name, run)] of a compound record: U, then each attempt's S1 / S2 ("a<i>|S1"); ``discarded=False``: only the
    last attempt's. None for a record that is not a compound one. A run that should be there and is not (U, an
    attempt's S1, or its S2 when S1 was usable and met the checks: design/264 8.2) is given as (name, None), so that
    it is MISSING, never skipped (E's minor 2 on PR #288). An S2 not run because S1 did not meet the checks is not
    expected."""
    if not isinstance(rec, dict) or not rec.get("seeded") or rec.get("error"):
        return None
    out = [("U", rec["U"] if isinstance(rec.get("U"), dict) else None)]
    if rec.get("procedure") == PROCEDURE_S0 and (rec.get("attempts") or "S0" in rec):   # 9.2 (4): S0 enters R4
        out.append(("S0", rec["S0"] if isinstance(rec.get("S0"), dict) else None))
    if "Ut" in rec:                                      # rule E's unperturbed run at the tolerance: R4 reads it
        out.append(("Ut", rec["Ut"] if isinstance(rec.get("Ut"), dict) else None))
    if "S0t" in rec:                                     # rule E's tolerance probe: a run run, R4 reads it (8.2)
        out.append(("S0t", rec["S0t"] if isinstance(rec.get("S0t"), dict) else None))
    att = rec.get("attempts") or []
    for i, a in enumerate(att):
        if not discarded and i != len(att) - 1:
            continue
        a = a if isinstance(a, dict) else {}
        s1 = a.get("S1") if isinstance(a.get("S1"), dict) else None
        out.append(("a%d|S1" % i, s1))
        s2_expected = s1 is not None and (a.get("checks_S1") or {}).get("ok") and _state(s1) is None
        if isinstance(a.get("S2"), dict) or s2_expected or "S2" in a:
            out.append(("a%d|S2" % i, a.get("S2") if isinstance(a.get("S2"), dict) else None))
    return out


# --- the verdicts ---------------------------------------------------------------------------------------------------------
def _solves_clean(run):
    sol = (run or {}).get("solves") or {}
    return bool(sol) and not any(v.get("unconverged") or v.get("nonfinite") for v in sol.values())


def _unconverged(run):
    sol = (run or {}).get("solves") or {}
    return {k: {"unconverged": v.get("unconverged"), "nonfinite": v.get("nonfinite"),
                "max_residual": v.get("max_residual")} for k, v in sol.items()}


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def g_of(m):
    return max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8))


def reading(rec, q):
    """One quantity of the last attempt: linearity, g of both runs (rows 6-9 of the table). (status, details)."""
    from cases.r0_eval_judge import FAIL, INVALID, MISSING, PASS

    att = rec["attempts"][-1]
    n0 = rec["n0"][q]
    floor = FLOOR_FACTOR * n0 if n0 > 0 else ZERO_FLOOR
    iv = [((att.get(s) or {}).get("probe") or {}).get("intervals", {}).get(q) for s in ("S1", "S2")]
    d = {"n0": n0, "floor": floor, "m_S1": iv[0], "m_S2": iv[1]}
    if any(x is None or len(x) != 8 or any(v is None for v in x) for x in iv):
        return MISSING, d
    if any(not _fin(v) for x in iv for v in x):
        return INVALID, dict(d, note="a non-finite m_k")
    ratios, ok = [], True
    for k in range(8):
        a, b = iv[0][k], iv[1][k]
        if k == 0 or (a >= LIN_ABOVE * floor and b >= LIN_ABOVE * floor):
            r = b / a if a > 0 else math.inf
            ratios.append([k + 1, r])
            ok = ok and LIN_RANGE[0] <= r <= LIN_RANGE[1]
    m1, m2 = ([max(v, floor) for v in x] for x in iv)
    if any(v <= 0 for v in m1 + m2):
        return INVALID, dict(d, note="m_k = 0 after the floor")
    g1, g2 = g_of(m1), g_of(m2)
    d.update(linearity=ratios, linearity_ok=ok, g_S1=g1, g_S2=g2)
    if not ok or (g1 > G_LIMIT) != (g2 > G_LIMIT):
        return INVALID, dict(d, note=("g above 1.5: S1 %.3g, S2 %.3g" % (g1, g2)) if max(g1, g2) > G_LIMIT else None)
    if g1 > G_LIMIT:
        mu = (rec["U"].get("probe") or {}).get("intervals", {}).get(q) or [None] * 8
        near = []
        for m in (m1, m2):
            j, k = max(((j, k) for j in range(1, 8) for k in range(j + 1, 8)), key=lambda p: m[p[1]] / m[p[0]])
            near.append(mu[k] is not None and m[k] <= 3 * max(mu[k], 0.0))
        return FAIL, dict(d, within_3x_of_U=any(near),
                          note="the m_k that makes g exceed is within 3x of U's: noise above 3 n0 possible"
                          if any(near) else None)
    if rec.get("procedure") == PROCEDURE_S0:          # design/264 9.7.5: before PASS only (PASS -> INVALID)
        bad = [k + 1 for k in range(8) if iv[0][k] >= LIN_ABOVE * floor
               and not (LIN_RANGE[0] <= iv[1][k] / iv[0][k] <= LIN_RANGE[1])]
        d["rule_L_intervals"] = bad                   # rule L: every interval with S1 >= 30 n0
        if bad:
            return INVALID, dict(d, rule="L", note="rule L: the linearity ratio outside 3-30 at intervals %s" % bad)
        m0 = ((rec.get("S0") or {}).get("probe") or {}).get("intervals", {}).get(q)
        if m0 is None or len(m0) != 8 or any(v is None for v in m0):
            return MISSING, dict(d, rule="G", note="rule G: S0's intervals absent")
        if not all(_fin(v) for v in m0):
            return INVALID, dict(d, rule="G", note="rule G: a non-finite S0 interval")
        d["S0_over_n0"] = [v / n0 if n0 > 0 else (math.inf if v > 0 else 1.0) for v in m0]
        if max(m0[1:]) > PROBE_GUARD * n0:            # rule G: the probe grew above 10 n0 in intervals 2-8
            return INVALID, dict(d, rule="G", note="rule G: S0 reached %.3g n0 in intervals 2-8"
                                 % (max(d["S0_over_n0"][1:])))
        if not rec.get("rule_E"):                     # C's / E's minor (PR #297): a section 9 record of judge h
            return MISSING, dict(d, rule="E", note="rule E: the record has no rule E mark (judge h needs it)")
        if rec.get("rule_E"):                         # rule E (9.8.2, 3rd edition)
            ra = rule_e_raised(rec, q)
            if ra is None:
                return MISSING, dict(d, rule="E", note="rule E: S0's entry level in %s absent" % q)
            raised, r, eh = ra
            d.update(rule_E_raised=[k + 1 for k in raised], rule_E_entry=eh,
                     rule_E_rise=[m0[k] / r[k] for k in raised])
            if raised:
                t = rec.get("S0t")
                st_t = _state(t) if isinstance(t, dict) else MISSING
                if st_t is not None:
                    return (MISSING if st_t == MISSING else INVALID), dict(d, rule="E",
                                                                           note="rule E: S0t is %s" % st_t)
                bad = s0t_wiring(rec, t)                  # C's important 1: S0t's checks only here (before PASS)
                if bad:
                    return (MISSING if bad.startswith("MISSING") else INVALID), dict(d, rule="E",
                                                                                     note="rule E: S0t %s" % bad)
                mt = ((t.get("probe") or {}).get("intervals") or {}).get(q)
                if not mt or None in mt or not all(_fin(v) for v in mt):
                    return MISSING, dict(d, rule="E", note="rule E: S0t's intervals absent")
                d["rule_E_drop"] = [mt[k] / m0[k] for k in raised]
                if any(mt[k] > max(m0[k] / RULE_E_DROP, RULE_E_RISE * r[k]) for k in raised):
                    return INVALID, dict(d, rule="E", note="rule E: S0 rose and did not fall with the tolerance")
            # #264 (B's recommendation): the PASS's path, so that the PASS of the limits (9.8.5) are counted apart
            d["rule_E_path"] = "E-2 rose, fell with the tolerance" if raised else "E-1 not raised"
    return PASS, d


def _g_part(rec):
    """Rows 5-9 for the last attempt (also used for a breakdown-only pair): (status, per quantity, checks)."""
    from cases.r0_eval_judge import INVALID, MISSING, PASS, worst

    att = rec["attempts"][-1] if rec.get("attempts") else None
    if att is None or att.get("S2") is None and att["checks_S1"]["ok"] and _state(att["S1"]) is None:
        return MISSING, {}, None
    for s in ("S1", "S2"):
        if att.get(s) is not None and _state(att[s]) is not None:
            return _state(att[s]), {}, None
    if not att["checks_S1"]["ok"] or not (att.get("checks_S2") or {}).get("ok"):
        return INVALID, {}, {"note": "the checks (eps1 >= 0.1 eps, m_1 >= 30 n0) not met up to eps = 1e-6",
                             "S1": att["checks_S1"], "S2": att.get("checks_S2")}
    per = {q: reading(rec, q) for q in rec["quantities"]}
    # design/264 9.7.5: the rules L and G move PASS -> INVALID only, for the PLACEMENT (C's important 1 on PR #297):
    # the quantities are combined first as if no rule had acted (a quantity stopped by a rule counts as PASS);
    # only if that is PASS do the rules' statuses decide. A FAIL of one quantity is never hidden by a rule on another.
    pre = worst(PASS if v.get("rule") else st for st, v in per.values())
    ruled = [st for st, v in per.values() if v.get("rule")]
    status = worst(ruled) if (pre == PASS and ruled) else pre
    return status, {q: dict(v, status=st) for q, (st, v) in per.items()}, None


def seeded_state(rec):
    """design/264 section 2.5, the rows in order: the (F2) status of one placement and its record."""
    from cases.r0_eval_judge import FAIL, INVALID, MISSING, NOT_RUN

    if isinstance(rec, dict) and rec.get("seeded") and rec.get("error"):      # a program error of the job itself
        return {"status": INVALID, "why": "the compound job failed: %s" % str(rec["error"])[:200]}
    if not rec or not rec.get("seeded") or "U" not in rec:
        return {"status": MISSING, "note": "no seeded record (a run before #264, or not run)"}
    U = rec["U"]
    qs = rec["quantities"]
    aq = rec.get("abs_quantities") or qs
    att = rec["attempts"][-1] if rec.get("attempts") else None
    s0 = [("S0", rec.get("S0"))] if (rec.get("procedure") == PROCEDURE_S0 and "S0" in rec
                                    and not rec.get("breakdown_only")) else []
    judged = [("U", U)] + s0 + ([] if rec.get("breakdown_only") or att is None else
                           [(s, att.get(s)) for s in ("S1", "S2") if att.get(s) is not None])
    base = {"procedure": rec.get("procedure", "design/264 sections 2-8"), "n0": rec.get("n0"),
            "eps0": rec.get("eps0"), "attempts": [
        {"eps": a["eps"], "eps1": a["checks_S1"]["eps1"], "checks_S1_ok": a["checks_S1"]["ok"],
         "checks_S2_ok": (a.get("checks_S2") or {}).get("ok")} for a in rec.get("attempts", [])],
        "U_window_max": (U.get("probe") or {}).get("window_max"), "U_intervals": (U.get("probe") or {}).get("intervals")}
    present = [(nm, r) for nm, r in judged if isinstance(r, dict)]   # an absent one (S0 = None): row 4
    for name, r in present:                                          # 1. diverged
        if r.get("diverged"):
            return dict(base, status=FAIL, why="%s diverged" % name, unconverged=_unconverged(r))
    for name, r in present:                                          # 2. unconverged / NaN / stopped / error
        st = _state(r)
        if st not in (None, MISSING, NOT_RUN):
            return dict(base, status=INVALID, why="%s is %s" % (name, st), unconverged=_unconverged(r))
    up = U.get("probe") or {}
    uiv = [(up.get("intervals") or {}).get(q) for q in qs]
    wmax = up.get("window_max") or {}
    if any(v is not None and not _fin(v) for x in uiv if x for v in x) or \
            any(wmax.get(q) is not None and not _fin(wmax[q]) for q in qs + aq):
        return dict(base, status=INVALID, why="a non-finite value in U's window")
    if any(_fin(wmax.get(q)) and wmax[q] > ABS_LIMIT for q in aq):  # 3. U breaks 1e-8 in the window (A_U)
        return dict(base, status=FAIL, why="U above 1e-8 in the window",
                    seeded=("NOT RUN: " + rec["seeded_not_run"]) if rec.get("seeded_not_run") else "breakdown only")
    if len(present) < len(judged) or any(_state(r) is not None for _, r in present) or \
            rec.get("seeded_not_run") or att is None:                # 4.
        return dict(base, status=MISSING, why=rec.get("seeded_not_run") or "a run is absent")
    if any(not _fin(wmax.get(q)) for q in qs + aq) or any(x is None or len(x) != 8 or None in x for x in uiv):
        return dict(base, status=MISSING, why="U's window not read")
    if rec.get("procedure") == PROCEDURE_S0:                          # 9.2: n0 = max(U, S0) first intervals
        s0iv = [((rec.get("S0") or {}).get("probe") or {}).get("intervals", {}).get(q) for q in qs]
        if any(x is None or len(x) != 8 or None in x for x in s0iv):
            return dict(base, status=MISSING, why="S0's window not read")
        if any(rec["n0"].get(q) != max(x[0], y[0]) for q, x, y in zip(qs, uiv, s0iv)):
            return dict(base, status=INVALID, why="n0 is not max(U, S0) of the first interval")
    elif any(rec["n0"].get(q) != x[0] for q, x in zip(qs, uiv)):     # n0 is U's first interval (section 2.2)
        return dict(base, status=INVALID, why="n0 is not U's first interval")
    if rec.get("procedure") == PROCEDURE_S0:                          # 9.2 (4): S0's precondition (1)
        e1 = ((rec.get("S0") or {}).get("probe") or {}).get("eps1")
        if not (_fin(e1) and e1 > 0 and e1 >= PRE_EPS1 * S0_EPS):
            return dict(base, status=INVALID, why="S0's precondition (1): eps1 = %s < 0.1 eps0" % e1)
    st, per, chk = _g_part(rec)                                      # 5.-9.
    return dict(base, status=st, quantities=per, checks=chk)


def _ratio(a, b):
    if a is None or b is None:
        return None
    if a == 0 and b == 0:
        return 1.0
    return a / b if b != 0 else math.inf


def breakdown(rec, config_status, f2):
    """design/264 section 7.2 (every placement that is not PASS): I / A / X, or "none" for a PASS."""
    from cases.r0_eval_judge import FAIL, PASS

    if config_status == PASS:
        return {"class": "none"}
    U = (rec or {}).get("U") or {}
    p = U.get("probe") or {}
    qs = (rec or {}).get("quantities") or []
    aq = (rec or {}).get("abs_quantities") or qs          # design/264 8.3: the absolute condition's quantity
    mu = {q: (p.get("intervals") or {}).get(q) for q in qs}
    r84 = {q: _ratio(m[7], m[3]) if m and None not in m else None for q, m in mu.items()}
    r81 = {q: _ratio(m[7], m[0]) if m and None not in m else None for q, m in mu.items()}
    out = {"U_m": mu, "m8_over_m4": r84, "m8_over_m1": r81, "f2": f2.get("status")}
    g_fail = False
    if rec and rec.get("attempts"):
        st, per, _ = _g_part(rec)
        g_fail = st == FAIL and any(v.get("status") == FAIL for v in per.values())
        out["g_reading"] = {"status": st, **{q: {"g_S1": v.get("g_S1"), "g_S2": v.get("g_S2")} for q, v in per.items()}}
    runs = [U] + ([rec["S0"]] if isinstance((rec or {}).get("S0"), dict) else []) + \
        [a.get(s) for a in ((rec or {}).get("attempts") or []) for s in ("S1", "S2") if a.get(s)]
    div_clean = any(r.get("diverged") and _solves_clean(r) for r in runs)
    wmax = p.get("window_max") or {}
    u_fast = (any(_fin(wmax.get(q)) and wmax[q] > ABS_LIMIT for q in aq) and _solves_clean(U)
              and any(v is not None and v > BREAK_84 for v in r84.values()))
    if g_fail or div_clean or u_fast:
        return dict(out, **{"class": "I", "why": "g" if g_fail else "diverged, solves converged" if div_clean
                            else "U above 1e-8, faster than linear"})
    rmax = p.get("run_max") or {}
    if (f2.get("status") == PASS and qs and all(r84[q] is not None and r84[q] <= BREAK_84 and r81[q] is not None
                                                and r81[q] <= BREAK_81 for q in qs)
            and all(_fin(rmax.get(q)) and rmax[q] <= ABS_LIMIT for q in aq)):
        return dict(out, **{"class": "A"})
    return dict(out, **{"class": "X"})


def combine(f1, f2):
    """design/264 section 7.1: PASS only if both; a FAIL wins; then INVALID, MISSING, NOT RUN."""
    from cases.r0_eval_judge import FAIL, INVALID, MISSING, NOT_RUN, PASS

    s = (f1, f2)
    if s == (PASS, PASS):
        return PASS
    for x in (FAIL, INVALID, MISSING, NOT_RUN):
        if x in s:
            return x
    return INVALID


def limit3_target(rec):
    """#264, design/264 9.9.1 (PR #304): a PASS of the section 9 procedure is a limit (3) target when n0 was set by the
    probe for some quantity, i.e. m_1(S0) > m_1(U) (R6: the parasitic flow or the drift). Returns those quantities
    ([] = an ordinary PASS)."""
    if not rec or rec.get("procedure") != PROCEDURE_S0:
        return []
    out = []
    for q in rec.get("quantities") or []:
        m1u = ((((rec.get("U") or {}).get("probe") or {}).get("intervals") or {}).get(q) or [None])[0]
        m10 = ((((rec.get("S0") or {}).get("probe") or {}).get("intervals") or {}).get(q) or [None])[0]
        if _fin(m1u) and _fin(m10) and m10 > m1u:
            out.append(q)
    return out


def limit3_record(rec):
    """9.9.1's record per placement (D): m_1(U), m_1(S0), the eps of version g's rule min(1e-6, max(1e-12, 100 m_1(U)))
    and version h's first eps."""
    out = {}
    for q in (rec or {}).get("quantities") or []:
        m1u = ((((rec.get("U") or {}).get("probe") or {}).get("intervals") or {}).get(q) or [None])[0]
        m10 = ((((rec.get("S0") or {}).get("probe") or {}).get("intervals") or {}).get(q) or [None])[0]
        out[q] = {"m1_U": m1u, "m1_S0": m10}
    m1us = [v["m1_U"] for v in out.values() if _fin(v["m1_U"])]
    return {"quantities": out, "eps_rule_g": min(EPS_MAX, max(EPS_MIN, NOISE_FACTOR * max(m1us))) if m1us else None,
            "eps_h_first": (rec or {}).get("eps0")}


def placement(rec, f1_status, f1_value=None):
    """One placement's measure: (F1), (F2), the combined status, the breakdown. A PASS that is a limit (3) target is
    the status "PASS (limit 3)" (never counted as a pass of the row: the user decides, #264)."""
    from cases.r0_eval_judge import PASS, PASS_L3, measure

    f2 = seeded_state(rec)
    st = combine(f1_status, f2["status"])
    l3 = limit3_target(rec) if st == PASS else []
    if l3:
        st = PASS_L3
    return measure(f1_value, status=st, f1=f1_status, f2=f2, breakdown=breakdown(rec, PASS if l3 else st, f2),
                   limit3_quantities=l3, limit3_record=limit3_record(rec) if rec and rec.get("seeded") else None)


# --- R7: the median of the three perturbed runs per position ---------------------------------------------------------------
def _pos_value(res, keys, path):
    """design/264 section 7.3: the three runs' states before the median: diverged -> FAIL, unconverged / NaN /
    stopped -> INVALID, absent -> MISSING; else (None, median, max - min, values)."""
    from cases.r0_eval_judge import FAIL, INVALID, MISSING, get, run_state

    rs = [run_state(res, k) for k in keys]
    sts = [s for s, _ in rs]
    if any(r is not None and r.get("diverged") for _, r in rs):
        return FAIL, None, None, None
    if any(s not in (None, MISSING) for s in sts):
        return INVALID, None, None, None
    if any(s == MISSING for s in sts):
        return MISSING, None, None, None
    vals = [get(r, *path) for _, r in rs]
    if any(v is None for v in vals):
        return MISSING, None, None, None
    if any(not _fin(v) for v in vals):
        return INVALID, None, None, None
    return None, float(np.median(vals)), max(vals) - min(vals), vals


def median_worst(res, keys_of, name, n, positions, path):
    """(status or None, worst median over the positions, the spread at the worst position)."""
    from cases.r0_eval_judge import FAIL, INVALID, MISSING

    per = [(p,) + _pos_value(res, keys_of(name, n, p), path) for p in positions]
    sts = [x[1] for x in per if x[1]]
    for s in (FAIL, INVALID, MISSING):
        if s in sts:
            return s, None, None, per
    w = max(per, key=lambda x: x[2])
    return None, w[2], w[3], per


def pair_record(res, keys, q):
    """The record of section 7.3 (not a verdict): d(t) = the largest difference between the three runs of the
    quantity's series (cases.r0_parts.static_drop's thinned series of the scalar quantity, NOT the field
    difference), its 8 interval maxima and g (no floor)."""
    from cases.r0_eval_judge import get

    runs = [res.get(k) for k in keys]
    ser = [get(r, q, "series") for r in runs]
    ts = [get(r, "series_t") for r in runs]
    if any(s is None for s in ser) or any(t is None for t in ts) or len({len(s) for s in ser}) != 1:
        return None
    if any(not np.allclose(ts[0], t, rtol=0, atol=1e-12) for t in ts[1:]):
        return None
    X = np.asarray(ser, dtype=float)
    d = np.max(X, axis=0) - np.min(X, axis=0)
    T = np.asarray(ts[0])
    tl = T[-1] if T.size else 0.0
    iv = [float(d[(T > tl * k / 8) & (T <= tl * (k + 1) / 8 + 1e-15)].max())
          if ((T > tl * k / 8) & (T <= tl * (k + 1) / 8 + 1e-15)).any() else None for k in range(8)]
    g = None
    if None not in iv and all(v > 0 for v in iv[1:]):
        g = g_of(iv)
    return {"quantity": q, "kind": "scalar series (not the field)", "intervals": iv, "g": g}
