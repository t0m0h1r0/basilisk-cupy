"""#145 G6 (B 7451871343 2; F): the formal 1-D run of form (d) with the right-side correction of the interface jump
(h^2 and h^3 terms), read with E's spec v1.3 (+ v1.4: the solution constant, after C's check) against D's #518 70
(head 9150f17; #482 D 7451843191), copied below BEFORE the run (D's text and A's reading apart).

The scheme (its name, B / C): the form that uses T = I - (h^2/24) D2 -- D2 the 2nd-derivative operator of the CCD
coupled system (the library's ccd_matrices, extrapolate closures) -- in the adjoint pair: NOT CCD itself; interior
order 4 (not CCD's 6). The matrix L of #555 (prototypes.iface1d.adjoint.build) unchanged; the correction only on the
right side (D's 70.2): gamma_Gamma = -J_Gamma on each cut interval's gradient, the flux b T^T (Gd u - gamma), the
right side f + (1/h) Dm T diag(b) T^T gamma, with (D's 70.1)
  J_Gamma = (h^2/2) B2(a) [1/beta] f(x_Gamma) - (h^3/3) B3(a) [1/beta] f'(x_Gamma),
  B2(a) = a^2 - a + 1/6, B3(a) = a (a - 1/2)(a - 1), [1/beta] = 1/beta_right - 1/beta_left
(prototypes.iface1d.adjoint.jumps / correction: written from D's text, not imported from D's script).
Scope: 1-D, steady, still interface; per-phase constant coefficients; periodic; f smooth at the interface (D's
70.4 P1-P7). Even if every word holds, the statement stops at "1-D, steady, still interface"; #145's G6 row stays
"未成立" (B 7451871343).
Reading: E's spec v1.3 (#145 7451484139) on the grids q = 9 .. 49, phases a = 1/8, 1/4, 3/8, 1/2 (both interfaces),
ratios 1, 10, 1e3, 0.1, 1e-3; the lines unchanged (1.8, 3.8, 1 + 1e-10). v1.4 (pending E, after C): the solution
constant for Q1 (CONST_ROW: the interior mean) and the residual gate 1e-10 max(1, r) (E #145 7454087004; a case off
the gate is not read; the measured floor x 10 too); fixed (SPEC_V14_FIXED).
Tool rows (all before any word; any fails: 読まない): T0 the gate (the operator called is the library's CCD with
extrapolate closures), T1 the reference 2nd order, the phase row, v1.3 (i)-(iii), and
  (iv) ratio 1: [1/beta] = 0, the correction is exactly zero: every error equal with and without it;
  (v) D's 70.1 T1 known answer: the uncorrected flux constant over the h^2 + h^3 formula, N = 336, ratio 10, phases
      (0.2, 0.6), (0.4, 0.8), (0.8, 0.4): D's 1.0002, 1.0004, 1.0002 within 1e-4.
The re-measure (F #557 7455733487, once; E's definition #557 7455772253 -- the measure only, the lines unchanged):
  (A2) L + (1e-16 x each row's largest |element|) x a normal on its non-zero elements (A.mat_add_row);
  (A1) the last two slopes (528 -> 656 -> 784) of every row for the plain solve and 3 such draws (seed fixed): a row
       whose slopes spread over 0.2 in either pair is 読めない（丸め）; a word that would use such a row is
       確かめられない（丸め） (no word from the readable cases only); the value floor x 10 stays (either one stops);
  refinement on the ratio 1e3 cases (E #557 7455886896 + spec 3): the residual in the flux form in np.longdouble,
       8 updates preconditioned by the double LU; converged if the last update <= 1e-16 max|x|; recorded beside with
       |plain - refined| and D's numbers (#557 7455865160), not read;
  tool row (vii) BEFORE any word: (a) the known violation (phase 1/2, ratio 1e3, plain) is 読めない（丸め）, (b) the
       known good case (phase 1/2, ratio 10) is readable, (c) with the perturbation 0 the spread is 0, (d) the plain
       errors (528, 656, 784) of both equal the approved run's record (707f66e) bit for bit (BLAS threads 1);
  tool row (viii): np.longdouble eps <= 2e-19; (e) ratio 10, phase 1/2, n = 784: refined within 1e-2 of the plain
       error and |plain - refined| <= 1 % of it; (f) ratio 1e3, phase 1/2, n = 784: converged, the flux-form residual
       <= 1e-3 x the plain one and <= 1e-12 x max|right side|.
Usage: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m prototypes.iface1d.adjoint_rhs <out.json> [--tools]
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes.iface1d import adjoint as A

CORR = 3                                   # the h^2 and h^3 terms
SPEC_V14_FIXED = True                      # E v1.4 fixed (#145 7454087004)
CONST_ROW = "Q1c"                          # v1.4: the constant by the interior nodes' mean (D 70.3)
RES_SCALED = True                          # v1.4: the residual gate 1e-10 max(1, r)
D_T1 = {(0.2, 0.6): 1.0002, (0.4, 0.8): 1.0004, (0.8, 0.4): 1.0002}
# D #557 7455865160 sec. 2 (fixed before the run; a check of the measure, not a reading line): the refined ratio-1e3
# errors at n = 784 (+-0.1 %) and the last two slopes in [3.99, 4.01]
D_REFINED = {1 / 8: 4.9013e-10, 1 / 4: 4.5806e-10, 3 / 8: 5.5350e-10, 1 / 2: 5.6518e-10}
ROUNDING = True                            # the re-measure (F 7455733487, E 7455772253)
REFINE_RATIOS = (1e3,)                     # F (b): refinement recorded for these ratios (not read)
# (vii)(d): Q1c|内部|Linf at n = 528, 656, 784 of the approved run (commit 707f66e, docs/figures/iface1d_adjoint_rhs.json)
REC_707F = {(0.5, 1e3): [2.686002714471528e-09, 1.1309311892160942e-09, 6.092797599090621e-10],
            (0.5, 10.0): [2.722761902039399e-09, 1.1416226492532394e-09, 5.612832520450111e-10]}

PRED_SOURCE = "D：#518 70 節（head 9150f17）・#482 7451843191。A：その読み（この台本の行）"
PRED = {
    "V1": {"D": "70.1：`J_Γ = (h²/2) B₂(a) [1/β] f(x_Γ) − (h³/3) B₃(a) [1/β] f′(x_Γ) + O(h⁴)`。"
                "残りは h² の速さで減る（1.0024 → 1.0001）",
           "A": "直さない形の流束の定数 ÷ 式（h²・h³）：比 ≠ 1 の全ての位相・比で、最も細かい格子（n = 784）で |−1| ≤ 1e-3"},
    "V3": {"D": "70.2：直した後、内部の解は 4 次（線：両方 ≥ 3.5）",
           "A": "Q1（定数は版 1.4 の取り方）[内部] L∞ の最後の 2 対の傾きが両方 ≥ 3.5（読んだ全ての位相・比）"},
    "際": {"D": "70.2：際は 2 次のまま（線 [1.65, 2.35]）",
           "A": "Q1 [際セル] L∞ の最後の 2 対の傾きが両方 [1.65, 2.35]（読んだ全ての位相・比）"},
    "V2": {"D": "70.2：流束の定数 |c|（傾き 176 → 656）線 ≥ 3.6（D の結果：位相 (0.1, 0.9) で外れ。c の h⁴ の項は導いていない）",
           "A": "直した後の |c| の、最初と最後の格子（n = 144 → 784）の傾き ≥ 3.6（比 ≠ 1、全ての位相）"},
    "D1-D5": {"D": "70.2 (b)：直しは右辺だけ：行列 L は同じなので、対称・保存・増幅なし（62 節の D1〜D5）は変わらない",
              "A": "版 1.3 の M3＝保存、M4＝対称・安定"},
    "M": {"D": "70 (2)：1 次元・定常・静止の界面では、形 (d) の行列を変えずに、右辺の既知の項 2 つで、内部の解が 4 次、際は 2 次。"
               "（E の線では、D の解き手で比 1e3 は 1 つ通り 2 つ通らない）",
          "A": "版 1.3 の語：M1＝内部 3.8 以上、M2＝界面の近く 2 次以上"},
    "R1-R3": {"D": "見込み無し", "A": "記録だけ（語は出す）"},
    "改良（記録だけ）": {"D": "#557 7455865160 2 節（#518 70.5、head 69e3e2e）：流束の形・拡張精度の改良で、比 1e3 の最後の 2 つの傾きは "
                              "4 組とも [3.99, 4.01]、n = 784 の誤差は 4.9013e-10・4.5806e-10・5.5350e-10・5.6518e-10（位相 1/8〜1/2、±0.1 %）",
                        "A": "改良した解の値と D の数を並べて記録する（refine_vs_D）。読みには使わない。外れても線は変えない（E 7455886896 6）"},
    "丸め": {"D": "（D の見込みではない。測りの定義：E #557 7455772253、F の決め 7455733487。再測は 1 回だけ）",
             "A": "行列の揺れ（各行の最大の 1e-16 倍、0 でない要素）3 本と素の値の 4 つで、最後の 2 対の傾きの差が 0.2 を超える行は"
                  "「読めない（丸め）」。その行を使う語（V3・M1 など）は「確かめられない（丸め）」。値の床（10 倍）も残し、どちらかで止める。"
                  "比 1e3 の反復改良の値は記録だけ。全ての組が読めなくても、それは「この精度では測れない」で、方式の外れでも届いたでもない"},
}


def c_measured(n, ph, r, corr=0):
    """The flux constant's error (D's mask) of one solve, the phase pair ``ph``."""
    L, b, T, info = A.build(n, ph, r, "adjoint")
    x, u, f = A.exact(n, ph, r)
    h = 1.0 / n
    gam = A.correction(n, ph, r, corr)
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = L
    M[:n, n] = 1.0
    M[n, 0] = 1.0
    sol = np.linalg.solve(M, np.r_[f + (Dm @ T @ (b * (T.T @ gam))) / h, u[0]])[:n]
    xm = x + h / 2
    F = b * (T.T @ (np.roll(sol, -1) - sol - gam))     # gamma sits on the cut intervals only (T = 1 there): outside D's mask
    return A.c_error(F - (np.sin(A.W * xm) + A.exact_c0(ph, r)), n, info["g"])


def c_formula(n, ph, r, order=3):
    g1, g2, a1, a2, x1, x2 = A.geometry(n, ph)
    J1, J2 = A.jumps(n, ph, r, order)
    return -(J1 + J2) / ((x2 - x1) / r + 1.0 - (x2 - x1))


def t_iv():
    """(iv) ratio 1: the correction is zero, every error the same (two grids, every phase)."""
    same = all(A.errors_one_grid(n, a, 1.0) == {k: v for k, v in A.errors_one_grid(n, a, 1.0, corr=CORR).items()
                                                if k[0] not in ("Q1c", "Q1a", "c")}
               for n in (144, 272) for a in A.SPEC_PHASES)
    return {"ok": bool(same)}


T4_G = lambda x: np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)        # noqa: E731  (i)'s smooth g
T4_B = lambda s: np.exp(-(s / 1.5) ** 2)                                      # noqa: E731  (i)'s bump (~5 nodes)


def _inner_slopes(errs, ns):
    return A.orders(errs, ns)


def t4_i():
    """E v1.4 T4 (i): e = h^4 g(x) + h^2 b((x - X)/h) at both interfaces (phase 1/4), q = 9 .. 49; [内部] L-inf
    (over max|u|, u from exact at ratio 10) last two slopes: every node's mean 3.0 (in [2.9, 3.1]), the interior mean
    4.0 (in [3.9, 4.1])."""
    ns = [16 * q for q in A.SPEC_QS]
    vals = {"all": [], "inner": []}
    for n in ns:
        x, u, f = A.exact(n, A._phase_pair(0.25), 10.0)
        X = A.Q_X(n, 0.25)
        h = 1.0 / n
        e = h ** 4 * T4_G(x) + h * h * np.sum([T4_B(np.where(np.abs(x - Xi) <= 0.5, x - Xi, x - Xi - np.sign(x - Xi))
                                                         / h) for Xi in X], axis=0)
        inner = A._dist(x, X) > A.DELTA
        vals["all"].append(np.abs((e - e.mean())[inner]).max())
        vals["inner"].append(np.abs((e - e[inner].mean())[inner]).max())
    sl = {k: _inner_slopes(v, ns) for k, v in vals.items()}
    return {"slopes": sl, "ok": all(2.9 <= v <= 3.1 for v in sl["all"]) and all(3.9 <= v <= 4.1 for v in sl["inner"])}


def t4_ii():
    """E v1.4 T4 (ii): form (d) uncorrected, ratio 1, the four phases: [内部] L-inf and L2v13 last two slopes, every
    node's mean (Q1a) in [2.9, 3.1] and the interior mean (Q1c) in [3.9, 4.1]."""
    ns = [16 * q for q in A.SPEC_QS]
    sl = {}
    for a in A.SPEC_PHASES:
        per = [A.errors_one_grid(n, a, 1.0, consts=True) for n in ns]
        for q in ("Q1a", "Q1c"):
            for ni, nm in ((0, "Linf"), (2, "L2v13")):
                sl["%g|%s|%s" % (a, q, nm)] = A.orders([p[(q, "内部")][ni] for p in per], ns)
    return {"slopes": sl, "ok": t4_ii_ok(sl)}


def t4_ii_ok(sl):
    return all((2.9 <= v <= 3.1) if "|Q1a|" in k else (3.9 <= v <= 4.1) for k, o in sl.items() for v in o)


def t_v(ref=None):
    """(v) D's 70.1 T1: c (uncorrected) / formula at N = 336, ratio 10 = D's values within 1e-4."""
    ref = D_T1 if ref is None else ref
    vals = {"%g,%g" % ph: c_measured(336, ph, 10.0) / c_formula(336, ph, 10.0) for ph in ref}
    return {"ratio": vals, "ok": all(abs(vals["%g,%g" % ph] - v) <= 1e-4 for ph, v in ref.items())}


def v1_rows():
    """V1: the uncorrected c over the formula on the spec grids, phases and ratios != 1."""
    ns = [16 * q for q in A.SPEC_QS]
    out = {}
    for a in A.SPEC_PHASES:
        for r in A.SPEC_RATIOS:
            if r == 1.0:
                continue
            ph = A._phase_pair(a)
            out["%g_%g" % (a, r)] = [c_measured(n, ph, r) / c_formula(n, ph, r) for n in ns]
    return out


def read_v1(rows, tol=1e-3):
    return "当たり" if all(abs(v[-1] - 1) <= tol for v in rows.values()) else "外れ"


def read_slopes(rec, key, test, ratios_skip=()):
    """Every read case's last two slopes of row ``key`` pass ``test``: '当たり' / '外れ' / '読めない' /
    '確かめられない（丸め）' (a case's slopes not reproduced under the matrix perturbation, E 7455772253)."""
    rows = [c["rows"].get(key) for (a, r), c in rec.items() if r not in ratios_skip]
    if any(x is None or x["under_floor"] or any(v is None for v in x["order"]) for x in rows):
        return "読めない"
    if any(x.get("round_unread") for x in rows):
        return "確かめられない（丸め）"
    return "当たり" if all(test(v) for x in rows for v in x["order"]) else "外れ"


def read_c_slope(rec):
    """V2: |c| slope from the first to the last grid >= 3.6 (ratios != 1); the last grid's |c| under 10 x the measured
    floor (``under_floor``): 読めない (C #557 7452137201)."""
    out, under, rnd = {}, False, False
    for (a, r), c in rec.items():
        if r == 1.0:
            continue
        row = c["rows"]["c|Linf"]
        e = row["err"]
        out["%g_%g" % (a, r)] = math.log(e[0] / e[-1]) / math.log(c["n"][-1] / c["n"][0])
        under = under or bool(row["under_floor"])
        rnd = rnd or bool(row.get("round_unread"))
    if under:
        return out, "読めない"
    if rnd:
        return out, "確かめられない（丸め）"
    return out, ("当たり" if all(v >= 3.6 for v in out.values()) else "外れ")


def readable(rec, scaled=True):
    """The cases the words read: on the residual gate (v1.4: 1e-10 max(1, r))."""
    return {k: c for k, c in rec.items() if c["res_max"] <= A.res_line(k[1], scaled)}


def t_vi():
    """E v1.4 (vi): the gate's known values: r = 1e3 -> 1e-7, 10 -> 1e-9, 1 / 0.1 / 1e-3 -> 1e-10."""
    want = {1e3: 1e-7, 10.0: 1e-9, 1.0: 1e-10, 0.1: 1e-10, 1e-3: 1e-10}
    return {"ok": all(abs(A.res_line(r, True) - v) <= 1e-12 * v for r, v in want.items())}


def t_round():
    """(vii) E 7455772253 5 + 6: (a) known violation unreadable, (b) known good readable, (c) zero perturbation zero
    spread, (d) the plain errors equal the approved record bit for bit."""
    K = "Q1c|内部|Linf"
    ns = [16 * q for q in A.SPEC_QS][-3:]
    out = {}
    for (a, r), want in REC_707F.items():
        plain = [A.errors_one_grid(n, a, r, corr=CORR) for n in ns]
        got = [p[("Q1c", "内部")][0] for p in plain]
        rr = A.round_rep(a, r, CORR, ns, plain)[K]
        out["%g_%g" % (a, r)] = {"plain": got, "bit_equal": got == want, "slopes": rr["slopes"], "spread": rr["spread"],
                                 "unread": rr["unread"]}
        if r == 1e3:
            z = A.round_rep(a, r, CORR, ns, plain, eps=0.0)[K]
            out["zero"] = {"spread": z["spread"], "unread": z["unread"]}
    v, g = out["0.5_1000"], out["0.5_10"]
    out["ok"] = bool(v["unread"] and not g["unread"] and out["zero"]["spread"] == [0.0, 0.0]
                     and not out["zero"]["unread"] and v["bit_equal"] and g["bit_equal"])
    return out


def t_refine():
    """(viii) E #557 7455886896 3, 5 (+ spec 3): extended precision, (e) the ratio-10 control, (f) the ratio-1e3
    refinement's convergence and residual."""
    eps = float(np.finfo(np.longdouble).eps)
    out = {"ld_eps": eps, "ld_ok": eps <= A.LD_EPS_MAX}
    K = ("Q1c", "内部")
    for (a, r) in ((0.5, 10.0), (0.5, 1e3)):
        p = A.errors_one_grid(784, a, r, corr=CORR)
        q = A.errors_one_grid(784, a, r, corr=CORR, refine=1)
        if q.get("refine_failed"):
            out["%g_%g" % (a, r)] = {"refine": q["refine"], "failed": True}
            continue
        e0, e1 = p[K][0], q[K][0]
        out["%g_%g" % (a, r)] = {"plain": e0, "refined": e1, "rel": abs(e1 - e0) / e0, "refine": q["refine"]}
    c, v = out.get("0.5_10", {}), out.get("0.5_1000", {})
    out["e"] = bool(not c.get("failed") and c.get("rel", 1.0) <= 1e-2)          # |plain - refined| <= 1 % covers both
    fi = v.get("refine", {}) or {}
    out["f"] = bool(not v.get("failed") and fi.get("converged") and fi["res_refined"] <= 1e-3 * fi["res_plain"]
                    and fi["res_refined"] <= 1e-12)
    out["ok"] = bool(out["ld_ok"] and out["e"] and out["f"])
    return out


def refine_vs_D(cases):
    """The refined ratio-1e3 values beside D's numbers (record only)."""
    out = {}
    for a, want in D_REFINED.items():
        row = cases.get((a, 1e3), {}).get("rows", {}).get("Q1c|内部|Linf", {}).get("refined")
        if row is None:
            out["%g" % a] = None
            continue
        out["%g" % a] = {"err784": row["err"][-1], "D": want, "rel": row["err"][-1] / want - 1, "slopes": row["order"],
                         "in_D": bool(abs(row["err"][-1] / want - 1) <= 1e-3 and all(3.99 <= x <= 4.01 for x in row["order"]))}
    return out


def env_record():
    """E 6: the BLAS threads and the versions."""
    import os
    info = {"numpy": np.__version__, "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "longdouble_eps": float(np.finfo(np.longdouble).eps)}
    try:
        info["blas"] = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    except Exception as exc:                       # noqa: BLE001 -- recorded
        info["blas"] = "読めない：%s" % type(exc).__name__
    return info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "spec": {"version": "1.3", "v1.4_fixed": SPEC_V14_FIXED,
                                                              "const_row": CONST_ROW, "res_scaled": RES_SCALED}}
    tools = {"T0": A.gate_row(), "T1": A.t1_row()}
    tools["phase"] = all(abs(A.geometry(16 * q, A._phase_pair(a))[2] - a) <= 1e-9
                         and abs(A.geometry(16 * q, A._phase_pair(a))[3] - a) <= 1e-9
                         for q in A.SPEC_QS for a in A.SPEC_PHASES)
    t13 = A.tools_v13()
    tiv, tv, t4 = t_iv(), t_v(), {"i": t4_i(), "ii": t4_ii()}
    t4["ok"] = t4["i"]["ok"] and t4["ii"]["ok"]
    tvi = t_vi()
    tvii = t_round() if ROUNDING else {"ok": True, "skipped": True}
    tviii = t_refine() if ROUNDING else {"ok": True, "skipped": True}
    rec["env"] = env_record()
    rec["tools"] = {"T0": {x: tools["T0"][x] for x in ("status", "class")}, "T1": tools["T1"], "phase": tools["phase"],
                    "v13": t13, "iv": tiv, "v": tv, "T4": t4, "vi": tvi, "vii": tvii, "viii": tviii}
    rec["tool_record"] = tools["T0"]["record"]
    ok = (tools["T0"]["status"] == "OK" and tools["T0"]["class"] == "CCD" and tools["T1"]["ok"] and tools["phase"]
          and t13["ok"] and tiv["ok"] and tv["ok"] and t4["ok"] and tvi["ok"] and tvii["ok"] and tviii["ok"])
    print("TOOLS T0=%s/%s T1=%s phase=%s v13=%s iv=%s v=%s T4=%s/%s %s" % (
        tools["T0"]["status"], tools["T0"]["class"], tools["T1"]["ok"], tools["phase"], t13["ok"], tiv["ok"], tv["ok"],
        t4["i"]["ok"], t4["ii"]["ok"], {k: round(v, 6) for k, v in tv["ratio"].items()}), flush=True)
    if ROUNDING:
        print("TOOLS vii=%s violation=%s/%s good=%s/%s zero=%s bit=%s/%s" % (
            tvii["ok"], tvii["0.5_1000"]["unread"], [round(x, 3) for x in tvii["0.5_1000"]["spread"]],
            tvii["0.5_10"]["unread"], [round(x, 3) for x in tvii["0.5_10"]["spread"]], tvii["zero"]["spread"],
            tvii["0.5_1000"]["bit_equal"], tvii["0.5_10"]["bit_equal"]), flush=True)
        print("TOOLS viii=%s ld_eps=%.3g e=%s f=%s" % (tviii["ok"], tviii["ld_eps"], tviii["e"], tviii["f"]), flush=True)
    stop = None
    if argv[1:] == ["--tools"]:
        stop = "stage=tools"
    elif not ok:
        rec["words"] = {"all": "読まない（道具の行）"}
        stop = "stage=stopped (tools)"
    elif not SPEC_V14_FIXED:
        rec["words"] = {"all": "読まない（版 1.4 待ち）"}
        stop = "stage=stopped (spec v1.4)"
    if stop:
        json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print(stop, flush=True)
        return 0 if stop == "stage=tools" else 1
    cases = {(a, r): A.read_case_spec(a, r, corr=CORR, rounding=ROUNDING, refine_ratios=REFINE_RATIOS if ROUNDING else ())
             for a in A.SPEC_PHASES for r in A.SPEC_RATIOS}
    st = [A.structure(16 * q, A._phase_pair(a), r) for a in A.SPEC_PHASES for r in A.SPEC_RATIOS for q in A.SPEC_QS[:2]]
    words = A.make_words_spec(cases, tools, "L2v13", CONST_ROW, RES_SCALED)
    words.update(A.m34_v13(st))
    rd = readable(cases, RES_SCALED)
    v1 = v1_rows()
    cs, v2 = read_c_slope(rd)
    preds = {"V1": read_v1(v1),
             "V3": read_slopes(rd, CONST_ROW + "|内部|Linf", lambda v: v >= 3.5),
             "際": read_slopes(rd, CONST_ROW + "|際セル|Linf", lambda v: 1.65 <= v <= 2.35),
             "V2": v2}
    rec.update({"cases": {"%g_%g" % k: v for k, v in cases.items()}, "structure": st, "v1_rows": v1, "c_slopes": cs,
                "words": {"v1.3": words}, "pred_read": preds, "refine_vs_D": refine_vs_D(cases) if ROUNDING else None, "summary": A.summary(words, len(cases))})
    json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print(rec["summary"].replace("SUMMARY", "SUMMARY v1.3"), flush=True)
    print("PRED " + " ".join("%s=%s" % kv for kv in preds.items()), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
