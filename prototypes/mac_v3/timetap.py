"""#319 decision 19 item 6 / F's order 4 (instruction 20): the time-tap tests used by V-5 (E's method page,
branch qa/20261202-time-tap, qa/time-tap/DESIGN.md; this file implements two of its layers, no more).

TT-1 (L1, one argument at a time): the corrections' force force_ff(t, f, f_old) changes bitwise when f is shifted
      AND when f_old is shifted (design/240 3.2: phi-bar of old / new and grad f^{n+1}). Mutant "no_fold" (#447's type)
      must fail.
TT-2 (L2, taps at the creation points): one S1V3 step (N = 16, the drop, the height-function force, non-uniform
      velocity, fixed seed); each time level (f0, u0, Uh, f1, us, U1) is shifted by 1e-7 x a signature where it is made,
      and the stage inputs (P, T, C1, C2) are compared bitwise with the unshifted step. The response matrix must equal
      EXPECTED (built from the design's direct reads in E's page section 3 by following the step's data flow).
      Mutants "c1_old_f" (C1 / C2 solved with f^n) and "force_fn_only" (#445's type) must fail.
TT-3 (L1 at the call points; E's important 1 on #465): a spy on force_ff inside the step: P gets (f^n, None), C1 and
      C2 get (f^{n+1} from T, f^n bitwise). Mutants "c1_no_fold" / "c2_no_fold" (a correction's call drops f_old: TT-2
      cannot see it, the f0 tap reaches the inputs through f1 too) must fail.
Both for carry = "donor" and "KA". Deterministic (fixed seeds; run with one thread for the bitwise comparison).
Not covered (E's page section 5): the values' correctness, hidden state, levels inside the library.
"""

from __future__ import annotations

import contextlib
import json
import sys

import numpy as np

N, DELTA = 16, 1e-7
TAPS = ("f0", "u0", "Uh", "f1", "us", "U1")
SLOTS = [(s, a) for s in ("P", "T", "C1", "C2")
         for a in (("ru", "rv", "f", "fu", "fv") if s != "T" else ("f", "u", "v", "Uh", "Vh"))]
SLOTS_P1B = SLOTS[:5] + [("Ub", a) for a in ("ru", "rv", "f", "fu", "fv")] + SLOTS[5:]
_ALL_C = {"%s.%s" % (s, a) for s in ("C1", "C2") for a in ("ru", "rv", "f", "fu", "fv")}
# The direct reads (E's page 3): P reads f0, u0; T reads f0, u0, Uh; C1 / C2's density, viscosity and force read f1 (and
# f0 through phi-bar); C1's right side reads u0, u* (au); C2's reads u0, u*, U1 (k1). Followed through the step:
EXPECTED = {
    "f0": {"P.ru", "P.rv", "P.f", "P.fu", "P.fv", "T.f", "T.Uh", "T.Vh"} | _ALL_C,
    "u0": {"P.ru", "P.rv", "T.u", "T.v", "T.Uh", "T.Vh"} | _ALL_C,
    "Uh": {"T.Uh", "T.Vh"} | _ALL_C,
    "f1": {"C1.f", "C1.fu", "C1.fv", "C2.f", "C2.fu", "C2.fv", "C2.ru", "C2.rv"},   # C2's k1 = (U1 - u) / gd
    "us": {"C1.ru", "C1.rv", "C2.ru", "C2.rv"},
    "U1": {"C2.ru", "C2.rv"},
}


_UB = {"Ub.ru", "Ub.rv", "Ub.f", "Ub.fu", "Ub.fv"}
# #180 V-5b, P1b (design/180_r2_transport_time_form.md 2.1, 2.2): u~_b = the predictor's solve without the rate, reading
# f0 (density, viscosity, force) and u0; T carries u~_b (its u, v slots read f0, u0) by Uh; u* = T(u~_b) + (m0/m2)(u0 - u~_b)
# reads f1 through m2, so C1's right side reads f1 too (the mass of the new configuration); otherwise as EXPECTED.
EXPECTED_P1B = {
    "f0": EXPECTED["f0"] | {"Ub.f", "Ub.fu", "Ub.fv", "T.u", "T.v"},
    "u0": EXPECTED["u0"] | {"Ub.ru", "Ub.rv"},
    "Uh": set(EXPECTED["Uh"]),
    "f1": EXPECTED["f1"] | {"C1.ru", "C1.rv"},
    "us": set(EXPECTED["us"]),
    "U1": set(EXPECTED["U1"]),
}


def _setup():
    from cases.r0_shear import MU, RHO
    from prototypes.mac_v3 import y0
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    g = TwoPhaseGridV3(N, "periodic", rho=RHO, mu=MU, shear="area")
    gf = Grid3(N, True, True, rho=RHO)
    f0 = y0.initial_fraction(N, "drop")
    rng = np.random.default_rng(3)
    u0, v0 = g.zeros()
    u0 = u0 + 0.5 + 0.05 * rng.standard_normal(u0.shape)
    v0 = v0 + 0.3 + 0.05 * rng.standard_normal(v0.shape)
    mixed = (f0 > 1e-6) & (f0 < 1 - 1e-6)
    sig = {"f": rng.standard_normal(f0.shape) * mixed, "u": rng.standard_normal(u0.shape),
           "v": rng.standard_normal(v0.shape)}
    return g, gf, f0, u0, v0, sig


def _force(gf, mutant):
    from prototypes.mac_v3.surface import tension_force

    def ff(t, f, f_old):
        if mutant == "force_fn_only":                        # #445's type: the corrections' force from f^n only
            return tension_force(gf, f_old if f_old is not None else f, 1.0, "hf", 5.0)
        return tension_force(gf, f, 1.0, "hf", 5.0, f_old=None if mutant == "no_fold" else f_old)
    return ff


def _step(carry, tap=None, mutant=None, ctx=None, form="plain"):
    from prototypes.mac_v3.s1v3 import S1V3
    g, gf, f0, u0, v0, sig = ctx
    I = S1V3(g, force_ff=_force(gf, mutant), carry=carry, tol=1e-10, uref=1.0, form=form)
    names = ("P", "C1", "C2") if form == "plain" else ("P", "Ub", "C1", "C2")
    rec, calls = {}, {"n": 0}
    o_solve, o_T = I.S.solve, I.T.step
    cp = (lambda a: None if a is None else np.array(a, copy=True))  # noqa: E731

    def solve(ru, rv, f, tau, fu=None, fv=None, **kw):
        k = names[calls["n"]]
        calls["n"] += 1
        if mutant == "c1_old_f" and k in ("C1", "C2"):
            f = f_start
        rec[k] = {"ru": cp(ru), "rv": cp(rv), "f": cp(f), "fu": cp(fu), "fv": cp(fv)}
        U, V, p = o_solve(ru, rv, f, tau, fu, fv, **kw)
        if (tap == "Uh" and k == "P") or (tap == "U1" and k == "C1"):
            U, V = U + DELTA * sig["u"], V + DELTA * sig["v"]
        return U, V, p

    def Tstep(f, u, v, Uh, Vh, dt):
        rec["T"] = {"f": cp(f), "u": cp(u), "v": cp(v), "Uh": cp(Uh), "Vh": cp(Vh)}
        f1, us, vs = o_T(f, u, v, Uh, Vh, dt)
        if tap == "f1":
            f1 = f1 + DELTA * sig["f"]
        if tap == "us":
            us, vs = us + DELTA * sig["u"], vs + DELTA * sig["v"]
        return f1, us, vs
    I.S.solve, I.T.step = solve, Tstep
    f_in, u_in, v_in = f0.copy(), u0.copy(), v0.copy()
    if tap == "f0":
        f_in = f_in + DELTA * sig["f"]
    if tap == "u0":
        u_in, v_in = u_in + DELTA * sig["u"], v_in + DELTA * sig["v"]
    f_start = f_in
    I.step(f_in, u_in, v_in, 0.0, 0.01)
    return rec


def tt2(carry, mutant=None, ctx=None, form="plain", expected=None):
    """form "P1b": the slots include u~_b's solve (Ub) and the expectation EXPECTED_P1B; the run's form may differ from
    the expectation's (a mutant: e.g. form "V1" against EXPECTED_P1B)."""
    ctx = ctx or _setup()
    exp = expected if expected is not None else (EXPECTED if form == "plain" else EXPECTED_P1B)
    slots = SLOTS if form == "plain" else SLOTS_P1B
    base = _step(carry, None, mutant, ctx, form)
    M = {}
    for tp in TAPS:
        r = _step(carry, tp, mutant, ctx, form)
        M[tp] = sorted("%s.%s" % (s, a) for s, a in slots
                       if not (base[s][a] is None and r[s][a] is None) and not np.array_equal(base[s][a], r[s][a]))
    diff = {tp: {"missing": sorted(exp[tp] - set(M[tp])), "extra": sorted(set(M[tp]) - exp[tp])}
            for tp in TAPS}
    return {"matrix": M, "diff": {k: v for k, v in diff.items() if v["missing"] or v["extra"]},
            "pass": all(not v["missing"] and not v["extra"] for v in diff.values())}


def tt1(mutant=None, ctx=None):
    from prototypes.mac_v3 import y0
    g, gf, f0, u0, v0, sig = ctx or _setup()
    f1 = y0.initial_fraction(N, "drop")
    f1 = 0.7 * f1 + 0.3 * np.roll(np.roll(f1, 1, 0), 1, 1)          # a level different from f0
    ff = _force(gf, mutant)
    b = ff(0.0, f1, f0)
    out = {}
    for name, (a1, a0) in {"f": (f1 + DELTA * sig["f"], f0), "f_old": (f1, f0 + DELTA * sig["f"])}.items():
        r = ff(0.0, a1, a0)
        out[name] = bool(not (np.array_equal(b[0], r[0]) and np.array_equal(b[1], r[1])))
    return {"responds": out, "pass": bool(out["f"] and out["f_old"])}


def tt3(carry, mutant=None, ctx=None, form="plain"):
    """TT-3 (L1 at the call points, E's important 1 on #465): a spy on force_ff inside S1V3.step records each call's
    (f, f_old). The design (design/240 3.2): P with (f^n, None); C1 and C2 with (f^{n+1}, f^n), f^{n+1} the object T
    returned and f^n bitwise the step's input. Mutants "c1_no_fold" / "c2_no_fold": that correction's call drops
    f_old (emulated at the call point by a wrapper of S1V3._Fs on that call)."""
    from prototypes.mac_v3.s1v3 import S1V3
    g, gf, f0, u0, v0, sig = ctx or _setup()
    calls, made = [], {}
    base_ff = _force(gf, None)

    def spy(t, f, f_old):
        calls.append((f, f_old))
        return base_ff(t, f, f_old)
    I = S1V3(g, force_ff=spy, carry=carry, tol=1e-10, uref=1.0, form=form)
    o_T, o_Fs = I.T.step, I._Fs

    def Tstep(*a):
        r = o_T(*a)
        made["f1"] = r[0]
        return r
    k = {"n": 0}

    def Fs(t, f, f_old):
        i = k["n"]
        k["n"] += 1
        if (mutant == "c1_no_fold" and i == 1) or (mutant == "c2_no_fold" and i == 2):
            f_old = None
        return o_Fs(t, f, f_old)
    I.T.step, I._Fs = Tstep, Fs
    f_in = f0.copy()
    I.step(f_in, u0.copy(), v0.copy(), 0.0, 0.01)
    ok = {"three_calls": len(calls) == 3}
    if len(calls) == 3:
        ok["P"] = calls[0][0] is f_in and calls[0][1] is None
        for j, name in ((1, "C1"), (2, "C2")):
            f, fo = calls[j]
            ok[name] = bool(f is made.get("f1") and fo is not None and np.array_equal(fo, f0))
    return {"checks": ok, "pass": all(ok.values())}


def run_all():
    from prototypes.mac_v3.ka import default_ka
    ctx = _setup()
    res = {"TT-1": {"design": tt1(None, ctx), "mutant no_fold": tt1("no_fold", ctx)}, "TT-2": {}}
    for carry in ("donor", "KA"):
        with (default_ka() if carry == "KA" else contextlib.nullcontext()):
            res["TT-2"][carry] = {"design": tt2(carry, None, ctx)}
            for m in ("c1_old_f", "force_fn_only"):
                res["TT-2"][carry]["mutant " + m] = tt2(carry, m, ctx)
            res.setdefault("TT-3", {})[carry] = {"design": tt3(carry, None, ctx)}
            for m in ("c1_no_fold", "c2_no_fold"):
                res["TT-3"][carry]["mutant " + m] = tt3(carry, m, ctx)
    ok = (res["TT-1"]["design"]["pass"] and not res["TT-1"]["mutant no_fold"]["pass"]
          and all(v["design"]["pass"] and not v["mutant c1_old_f"]["pass"] and not v["mutant force_fn_only"]["pass"]
                  for v in res["TT-2"].values())
          and all(v["design"]["pass"] and not v["mutant c1_no_fold"]["pass"] and not v["mutant c2_no_fold"]["pass"]
                  for v in res["TT-3"].values()))
    # #180 V-5b: P1b (K-A's carry): TT-2 against EXPECTED_P1B with the mutants V1 (no m0/m2) and c1_old_f; TT-3 as plain
    with default_ka():
        p = {"design": tt2("KA", None, ctx, "P1b"), "mutant V1": tt2("KA", None, ctx, "V1", expected=EXPECTED_P1B),
             "mutant c1_old_f": tt2("KA", "c1_old_f", ctx, "P1b"), "TT-3": tt3("KA", None, ctx, "P1b"),
             "TT-3 mutant c2_no_fold": tt3("KA", "c2_no_fold", ctx, "P1b")}
    res["P1b"] = p
    ok = ok and p["design"]["pass"] and not p["mutant V1"]["pass"] and not p["mutant c1_old_f"]["pass"] \
        and p["TT-3"]["pass"] and not p["TT-3 mutant c2_no_fold"]["pass"]
    res["pass"] = bool(ok)
    return res


if __name__ == "__main__":
    r = run_all()
    json.dump(r, sys.stdout, ensure_ascii=False, default=str)
    print()
