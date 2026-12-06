"""#145 G1: the NO-SLIP wall formal run (D's #518 sec. 92, head ccfda45; F #482 7466167351: N2 read too). The slip-wall
run of #573 (prototypes/g1/wall_t6.py, wall_t6_run.py) with ONE change in the wall-normal viscosity of u (D 92.1):
  slip      Luy = Dy @ Gy            (the interior vertex columns only: tau_wall = 0)
  no-slip   Luy = Ddiv @ Ggr         (all vertex columns 0..N: the wall vertex rows carry the stress
                                      tau_wall = -(Hv^-1 Ddiv^T u)_wall with the wall value 0)
with Ddiv = Hc^-1 D (N x (N + 1)) and Ggr = -Hv^-1 D^T ((N + 1) x N) of the pair; everything else as #573: Lvy = (Ggr Ddiv)
on the interior vertices, the divergence Dy = Ddiv[:, 1:n], the gradient Gy = Ggr[1:n, :] (v = 0 at the walls), the x
symbols (the periodic T6 and the CCD's D2: ccd_periodic), the stage systems (wall_t6.build's layout), the border (kx = 0
only), SDIRK2 and the GPU loop of #469's W-n (prototypes/g1/formal_wn.run).
Method identity: y (wall-normal) = "CCD から導いた作用素" (D's T6 difference form with end rows rebuilt from the CCD tuple,
type C; the pair D = Hc^-1 D, G = -Hv^-1 D^T; the viscosity built from the pair -- the CCD's D2 is NOT used in y);
x (periodic) = the periodic T6 (CCD から導いた作用素) and the CCD's D2 (CCD). Control (L): T4 with the library's closures.
Manufactured solutions (D 92.2; walls u = v = 0): N1 = #469's W-n (formal_wn.fields): psi = sin(kx) g(y) e^-t,
g = y^2 (1 - y)^2 e^y; N2: x wave number 2k, g2 = P2(y) e^y, P2 = y^2 (1 - y)^2 (1 + 3y) / 2; p = 0.5 sin(a x) sin(k y) e^-t.
Usage: OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 WORKERS=2 python -m prototypes.g1.wall_t6_ns <outdir> <out.json> [--tools]
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
from numpy.polynomial import polynomial as Pn

from prototypes.g1.formal import GAM, K, NU, T_END, _avc, _avs

T16 = 16384
NS = (32, 64, 128, 256)
TIME_STEPS = (16, 32, 64, 128)
SOLS = ("N1", "N2")
LINE_W = {32: 1e-12, 64: 1e-12, 128: 3e-12, 256: 6e-12}       # #469's divergence lines (D 92.3 K1)
K2_LINE = 1e-10
K3_BAND = (3.6, 4.6)                                            # D 92.3 K3: the main form, both solutions
K3_CONTROL = (1.7, 2.3)
K4_BAND = (3.3, 4.7)
K5_LINE = {128: 0.005, 256: 0.001}                              # D 92.3 K5 (N1 and N2)
PREMISE = 0.01                                                  # #469 (a): d/3 <= 0.01 e(256)
KNOWN_N32 = {("C10", "N1"): 4.318357e-05, ("L", "N1"): 2.208680e-03,
             ("C10", "N2"): 3.021092e-04, ("L", "N2"): 4.733424e-03}   # D 92.3: N = 32, T/16384 (D's script, 1 x mode)
KNOWN_TOL = 1e-4                                                # D's guide (relative); A's line
SLIP_REC = 6.581173107e-05                                      # #573's record: C10, M1 (slip), N = 32, T/16384
SLIP_TOL = 1e-8
# the tool rows' tolerances, named (E #586 7466837405: each pinned by a test)
TOOL_LINES = {"walls": 1e-14, "fields_n1": 1e-14, "sym": 1e-12, "slip": SLIP_TOL, "gpu_cpu": 1e-10, "border_lambda": 1e-12}
POOL_CONTEXT = "spawn"                                          # the tool rows initialise CUDA in the parent (#573)
WN_REC = (1.646004453532829e-04, 1.2270339613831838e-05, 8.339526598993147e-07, 5.428337613026975e-08)  # #469 W-n record
_P1 = Pn.polymul(Pn.polymul([0, 0, 1], [1, -1]), [1, -1])      # y^2 (1 - y)^2
_P2 = Pn.polymul(_P1, [0.5, 1.5])                               # y^2 (1 - y)^2 (1 + 3y) / 2
SOL_DEF = {"N1": (1, _P1), "N2": (2, _P2)}                      # (x wave number / k, polynomial)


# ---------------------------------------------------------------- the operators
def y_ops(n, form, wall="noslip"):
    """(Dy, Gy, Luy, Lvy, Hc, Hv_in) of wall_t6.y_ops with the wall-normal viscosity of u for the wall type."""
    from prototypes.g1 import wall_t6 as W
    p = W.PAIRS[form](n)
    h = p["h"]
    Ddiv = p["D"] / p["Hc"][:, None]
    Ggr = p["G"]
    Dy, Gy = Ddiv[:, 1:n], Ggr[1:n, :]
    Luy = Ddiv @ Ggr if wall == "noslip" else Dy @ Gy            # D 92.1: the one change
    Lvy = (Ggr @ Ddiv)[1:n, 1:n]
    return Dy, Gy, Luy, Lvy, h * p["Hc"], h * p["Hv"][1:n]


def build(n, b, form="C10", wall="noslip", border_all=False):
    """wall_t6.build with y_ops above (the same block layout and border)."""
    from prototypes.g1 import wall_t6 as W
    X = W.x_symbols(n)
    Dy, Gy, Luy, Lvy, _, _ = y_ops(n, form, wall)
    m = n - 1
    out, divop = [], []
    for kx in range(n):
        Au = (1 - b * NU * X["Lx"][kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * X["Lx"][kx]) * np.eye(m) - b * NU * Lvy
        Cu = X["Dx"][kx] * X["Tx"][kx] * np.eye(n)
        C = np.hstack([Cu, Dy])
        Gm = np.vstack([-np.conj(Cu).T, Gy])
        A = np.zeros((3 * n, 3 * n), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
        if kx == 0 or border_all:
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0
        else:
            A[3 * n - 1, 3 * n - 1] = 1.0
        out.append(np.linalg.inv(A))
        divop.append(C)
    return out, divop


# ---------------------------------------------------------------- the manufactured solutions
def g_deriv(y, m, P):
    """d^m/dy^m of P(y) e^y."""
    out = 0.0
    for j in range(m + 1):
        out = out + math.comb(m, j) * Pn.polyval(y, Pn.polyder(P, j) if j else P)
    return out * np.exp(y)


def fields(n, t, part, sol="N1"):
    """formal_wn.fields generalised (D 92.2): x wave number a = mult k, the polynomial P; p = 0.5 sin(ax) sin(ky)."""
    mult, P = SOL_DEF[sol]
    a = mult * K
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    yc = ((np.arange(n) + 0.5) * h)[None, :]
    yv = (np.arange(1, n) * h)[None, :]
    e = math.exp(-t)
    su = _avs(a, i - h / 2, i + h / 2)
    cv = _avc(a, i, i + h)
    qu = su * g_deriv(yc, 1, P) * e
    qv = -a * cv * g_deriv(yv, 0, P) * e
    if part == "q":
        return qu, qv
    c = -1.0 + NU * a * a
    fu = su * (c * g_deriv(yc, 1, P) - NU * g_deriv(yc, 3, P)) * e + 0.5 * a * e * _avc(a, i - h / 2, i + h / 2) * np.sin(K * yc)
    fv = -a * cv * (c * g_deriv(yv, 0, P) - NU * g_deriv(yv, 2, P)) * e + 0.5 * K * e * _avs(a, i, i + h) * np.cos(K * yv)
    return fu, fv


# ---------------------------------------------------------------- the run (formal_wn.run's loop)
def run(n, steps, sol="N1", form="C10", wall="noslip", xp_name="cupy"):
    xp = __import__(xp_name)
    dt = T_END / steps
    gd = GAM * dt
    t0 = time.time()
    inv, C = build(n, gd, form, wall)
    m = 2 * n - 1
    Ai = xp.asarray(np.stack([a[:m, :m] for a in inv]))
    Cg = xp.asarray(np.stack(C))
    del inv
    qu, qv = fields(n, 0.0, "q", sol)
    Q = xp.asarray(np.concatenate([np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)], axis=1))

    def Fq(t):
        fu, fv = fields(n, t, "f", sol)
        return xp.asarray(np.concatenate([np.fft.fft(fu, axis=0), np.fft.fft(fv, axis=0)], axis=1))
    solve = lambda R: xp.matmul(Ai, R[:, :, None])[:, :, 0]      # noqa: E731
    div = 0.0
    for s in range(steps):
        t = s * dt
        U1 = solve(Q + gd * Fq(t + gd))
        k1 = (U1 - Q) / gd
        Q = solve(Q + (1 - GAM) * dt * k1 + gd * Fq(t + dt))
        d = xp.fft.ifft(xp.matmul(Cg, Q[:, :, None])[:, :, 0], axis=0).real
        div = max(div, float(xp.abs(d).max()))
    Qh = Q.get() if hasattr(Q, "get") else Q
    uu, vv = np.fft.ifft(Qh[:, :n], axis=0).real, np.fft.ifft(Qh[:, n:], axis=0).real
    ex = fields(n, T_END, "q", sol)
    eu, ev = np.abs(uu - ex[0]), np.abs(vv - ex[1])
    return {"sol": sol, "form": form, "wall": wall, "n": n, "steps": steps, "error": float(max(eu.max(), ev.max())),
            "div_max": div, "seconds": time.time() - t0, "field": (uu, vv)}


def run_slip_m1(n, steps):
    """#573's slip run (M1, formal.run_W) with this file's build in the slip form: the one change is the only change."""
    from prototypes.g1 import formal as F
    from prototypes.g1 import walls_sbp as WS
    saved = WS.build
    try:
        WS.build = lambda m, b, border_all=False: build(m, b, "C10", "slip", border_all)
        return F.run_W(n, steps, "M1")
    finally:
        WS.build = saved


# ---------------------------------------------------------------- readings
def runs():
    out = []
    for form in ("C10", "L"):
        out += [(form, sol, n, T16) for sol in SOLS for n in NS]
        out += [(form, "N1", 64, s) for s in TIME_STEPS]
    out += [("C10", "N1", 256, 8192)]
    out += [("C5", "N1", n, T16) for n in NS]
    return out


def name(form, sol, n, s):
    return "%s_%s_n%d_T%d" % (form, sol, n, s)


def amplification(n, steps, form):
    """K2: the largest mass-weighted norm of the homogeneous SDIRK2 step over the x modes (u, v block)."""
    dt = T_END / steps
    gd = GAM * dt
    inv, _ = build(n, gd, form)
    _, _, _, _, hc, hv = y_ops(n, form)
    w = np.sqrt(np.r_[hc, hv])
    m = 2 * n - 1
    worst = 0.0
    for a in inv:
        P = a[:m, :m]
        S = P @ (np.eye(m) + (1 - GAM) * dt * (P - np.eye(m)) / gd)
        worst = max(worst, float(np.linalg.norm(w[:, None] * S / w[None, :], 2)))
    return worst


def _slopes(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


def words(R, amp):
    """R: {(form, sol, n, steps): {"error", "div_max", "field"}}; amp: {(form, steps): norm}."""
    w = {}
    invalid = sorted(name(*k) for k, r in R.items() if r["div_max"] > LINE_W[k[2]])
    missing = sorted(name(*k) for k in runs() if k not in R)
    w["K1"] = {"word": "当たり" if not invalid and not missing else ("確かめられない（欠け）" if not invalid else "外れ"),
               "invalid": invalid, "missing": missing}
    w["K2"] = {"word": ("当たり" if max(amp.values()) <= 1 + K2_LINE else "外れ") if amp else "確かめられない（欠け）",
               "norms": {"%s_%d" % k: v for k, v in (amp or {}).items()}}
    dif = lambda a, b: float(max(np.abs(a[q] - b[q]).max() for q in (0, 1)))   # noqa: E731
    a, b = R.get(("C10", "N1", 256, T16)), R.get(("C10", "N1", 256, 8192))
    prem = None if not (a and b) else {"d_over_3": dif(a["field"], b["field"]) / 3, "e256": a["error"]}
    if prem:
        prem["value"] = prem["d_over_3"] / prem["e256"]
        prem["ok"] = bool(prem["d_over_3"] <= PREMISE * prem["e256"])
    w["premise"] = prem
    for form, band in (("C10", K3_BAND), ("L", K3_CONTROL)):
        for sol in SOLS:
            ks = [(form, sol, n, T16) for n in NS]
            key = "K3_%s_%s" % (form, sol)
            if any(k not in R for k in ks) or prem is None:
                w[key] = {"word": "確かめられない（本が欠けている）"}
                continue
            e = [R[k]["error"] for k in ks]
            s = _slopes(e)
            if any(name(*k) in invalid for k in ks):
                word = "確かめられない（本が無効）"
            elif not prem["ok"]:
                word = "確かめられない（時間の誤差）"
            else:
                word = "当たり" if all(band[0] <= x <= band[1] for x in s[1:]) else "外れ"
            w[key] = {"word": word, "errors": e, "slopes": s}
    for form in ("C10", "L"):
        tk = [(form, "N1", 64, s) for s in TIME_STEPS]
        if any(k not in R for k in tk):
            w["K4_" + form] = {"word": "確かめられない（本が欠けている）"}
            continue
        d = [dif(R[tk[i]]["field"], R[tk[i + 1]]["field"]) for i in range(3)]
        rt = [d[0] / d[1], d[1] / d[2]]
        w["K4_" + form] = {"word": "当たり" if all(K4_BAND[0] <= x <= K4_BAND[1] for x in rt) else "外れ",
                           "differences": d, "ratios": rt}
    for sol in SOLS:
        q = {}
        for n in (64, 128, 256):
            a, b = R.get(("C10", sol, n, T16)), R.get(("L", sol, n, T16))
            q[n] = None if not (a and b) else a["error"] / b["error"]
        if q[128] is None or q[256] is None:
            w["K5_" + sol] = {"word": "確かめられない（本が欠けている）", "ratios": q}
        else:
            w["K5_" + sol] = {"word": "当たり" if all(q[n] <= K5_LINE[n] for n in K5_LINE) else "外れ", "ratios": q}
    main_n1 = [R.get(("C10", "N1", n, T16)) for n in NS]
    w["K6"] = {"word": "記録", "over_Wn": [None if r is None else r["error"] / x for r, x in zip(main_n1, WN_REC)]}
    c5 = [R.get(("C5", "N1", n, T16)) for n in NS]
    w["C5"] = {"word": "記録", "errors": [None if r is None else r["error"] for r in c5],
               "slopes": _slopes([r["error"] for r in c5]) if all(c5) else None}
    return w


# ---------------------------------------------------------------- tool rows
TOOL_ROWS = ("walls", "fields_n1", "sym_neg", "gate", "L_weights", "known", "slip", "gpu_cpu", "border")


def tools_ok(out):
    return bool(all(k in out and out[k]["ok"] for k in TOOL_ROWS))


def tools():
    from prototypes.g1 import wall_t6 as W
    from prototypes.g1 import wall_t6_run as WR
    out = {"walls": walls_row(), "fields_n1": fields_row(), "sym_neg": sym_neg_row()}
    gr = W.gate_rows()
    out["gate"] = {"status": gr["status"], "class": gr["class"], "record": gr["record"],
                   "ok": bool(gr["status"] == "OK" and gr["class"] == "CCD から導いた作用素")}
    hv = W.pair_l(64)["Hv"][:8]
    out["L_weights"] = {"hv": hv.tolist(), "ok": WR.l_weights_ok(hv)}
    kn = {"%s_%s" % k: run(32, T16, k[1], k[0])["error"] for k in KNOWN_N32}
    out["known"] = {"errors": kn, "rel": {"%s_%s" % k: kn["%s_%s" % k] / v - 1 for k, v in KNOWN_N32.items()},
                    "ok": bool(all(abs(kn["%s_%s" % k] / v - 1) <= KNOWN_TOL for k, v in KNOWN_N32.items()))}
    e_slip = run_slip_m1(32, T16)["error"]
    out["slip"] = {"error": e_slip, "record": SLIP_REC, "ok": bool(abs(e_slip / SLIP_REC - 1) <= TOOL_LINES["slip"])}
    rel = []
    for n in (32, 64):
        a, b = run(n, 8, "N1", "C10", xp_name="cupy"), run(n, 8, "N1", "C10", xp_name="numpy")
        rel.append(max(float(np.abs(a["field"][q] - b["field"][q]).max() / np.abs(b["field"][q]).max()) for q in (0, 1)))
    out["gpu_cpu"] = {"rel": rel, "ok": bool(max(rel) <= TOOL_LINES["gpu_cpu"])}
    out["border"] = border_row()
    out["ok"] = tools_ok(out)
    return out


def walls_row():
    y = np.array([0.0, 1.0])
    gw = {s: [float(np.abs(g_deriv(y, m, SOL_DEF[s][1])).max()) for m in (0, 1)] for s in SOLS}
    return {"g_g1_at_walls": gw, "ok": bool(max(max(v) for v in gw.values()) <= TOOL_LINES["walls"])}


def fields_row():
    from prototypes.g1 import formal_wn as FW
    dfw = max(float(np.abs(a - b).max()) for part in ("q", "f") for a, b in zip(fields(32, 0.3, part, "N1"),
                                                                              FW.fields(32, 0.3, part)))
    return {"diff": dfw, "ok": bool(dfw <= TOOL_LINES["fields_n1"])}


def sym_neg_ok(v):
    return bool(v["sym_u"] <= TOOL_LINES["sym"] and v["sym_v"] <= TOOL_LINES["sym"] and v["eig_u"] < 0 and v["eig_v"] < 0)


def sym_neg_row():
    sn = {}
    for form in ("C10", "L", "C5"):
        for n in (32, 64):
            Dy, Gy, Lu, Lv, hc, hv = y_ops(n, form)
            HL, HV = hc[:, None] * Lu, hv[:, None] * Lv
            sn["%s_%d" % (form, n)] = {"sym_u": float(np.abs(HL - HL.T).max() / np.abs(HL).max()),
                                       "sym_v": float(np.abs(HV - HV.T).max() / np.abs(HV).max()),
                                       "eig_u": float(np.linalg.eigvals(Lu).real.max()),
                                       "eig_v": float(np.linalg.eigvals(Lv).real.max())}
    return {"rows": sn, "ok": bool(all(sym_neg_ok(v) for v in sn.values()))}


def border_row():
    bd = {}
    rng = np.random.default_rng(0)
    for n in (32, 64):
        inv, C = build(n, 0.01, "C10")
        m = 2 * n - 1
        lam = res = 0.0
        for kx in range(n):
            x = inv[kx] @ np.concatenate([rng.standard_normal(m), np.zeros(n + 1)])
            lam, res = max(lam, abs(x[-1])), max(res, float(np.abs(C[kx] @ x[:m]).max()))
        bd[n] = {"lambda": lam, "Cx": res}
    return {"rows": bd, "ok": border_ok(bd)}


def border_ok(bd):
    """bd: {n: {"lambda", "Cx"}}: the border's multiplier at roundoff, the constraint within #469's line of that n."""
    return bool(all(v["lambda"] <= TOOL_LINES["border_lambda"] and v["Cx"] <= LINE_W[n] for n, v in bd.items()))


def _do(a):
    outdir, (form, sol, n, s) = a
    p = os.path.join(outdir, name(form, sol, n, s))
    r = run(n, s, sol, form)
    np.savez(p + ".tmp.npz", u=r["field"][0], v=r["field"][1])
    os.replace(p + ".tmp.npz", p + ".npz")
    with open(p + ".json.tmp", "w") as fh:
        json.dump({k: v for k, v in r.items() if k != "field"}, fh)
    os.replace(p + ".json.tmp", p + ".json")
    print("run=%s %.0fs" % (name(form, sol, n, s), r["seconds"]), flush=True)
    return p


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    argv = sys.argv[1:] if argv is None else argv
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    if argv[2:3] != ["--tools"] and os.listdir(outdir):
        print("stage=stopped (the output place is not empty: no run is read back)", flush=True)
        return 2
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    tl = tools()
    print("TOOLS " + " ".join("%s=%s" % (k, tl[k]["ok"]) for k in TOOL_ROWS), flush=True)
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "tools": tl, "tool_seconds": time.time() - t0, "wall": "no-slip",
           "note": "壁の種類：粘着壁（壁で u = v = 0、壁の値 0）。y の作用素は CCD から導いた作用素（T₆ の型 C の対と、対から作る粘性）。"
                   "x は周期の T₆ と CCD の D₂。2 次元の組み立ては門が機械で読む物ではない"}
    if argv[2:3] == ["--tools"] or not tools_ok(tl):
        ok = tools_ok(tl)
        if not ok:
            rec["words"] = {"all": "読まない（道具の行）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("stage=tools" if ok else "stage=stopped (tools)", flush=True)
        return 0 if ok else 1
    todo = sorted(runs(), key=lambda k: -k[2] ** 2 * k[3])
    # spawn: the tool rows initialised CUDA in this process (#573)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), mp_context=multiprocessing.get_context(POOL_CONTEXT)) as ex:
        list(ex.map(_do, [(outdir, k) for k in todo]))
    amp = {(f, s): amplification(64, s, f) for f in ("C10", "L") for s in (T16, 16)}
    R = {}
    for k in runs():
        p = os.path.join(outdir, name(*k))
        if os.path.exists(p + ".json"):
            R[k] = json.load(open(p + ".json"))
            z = np.load(p + ".npz")
            R[k]["field"] = (z["u"], z["v"])
    rec["words"] = words(R, amp)
    rec["errors"] = {name(*k): r["error"] for k, r in R.items()}
    rec["div_max"] = {name(*k): r["div_max"] for k, r in R.items()}
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v["word"]) for k, v in rec["words"].items() if isinstance(v, dict)
                              and "word" in v), flush=True)
    print("stage=done", flush=True)
    return 0


PRED_SOURCE = "D：#518 92 節（head ccfda45）・77.5 節・78.2 節、F #482 7466167351（N2 も読む）。A：その読み（この台本の行）"
PRED = {
    "K1": {"D": "92.3 K1：離散の発散の最大（全ての本）：丸め（台本：N1 ≤ 5.7e-13、N2 ≤ 1.4e-12〔N = 256〕。対照 ≤ 3.7e-13・1.3e-12）。"
                "#469 の線（N = 32・64 で 1e-12、128 で 3e-12、256 で 6e-12）。越えた本は読まない。堅い",
           "A": "全ての本の div_max が、その N の線以下"},
    "K2": {"D": "92.3 K2：右辺 0 の 1 ステップの写像の、質量の重みのノルム（N = 64、T/16384・T/16、全ての x のモード）：1 − 1.5e-05・"
                "1 − 1.5e-02（主・対照とも）。≤ 1 + 1e-10。堅い",
           "A": "C10・L × T/16384・T/16 の 4 つの最大 ≤ 1 + 1e-10"},
    "K3": {"D": "92.3 K3：空間の次数（最後の 2 対：64 → 128 → 256）。主 N1：4.211・4.136、N2：4.239・4.167。対照 N1：1.941・1.972、"
                "N2：1.854・1.935。主：2 つとも [3.6, 4.6]（G1 の線「4 以上」）。対照：2 つとも [1.7, 2.3]。読み",
           "A": "形ごと・製造解ごとに、T/16384 の誤差の log₂ の比（64→128、128→256）が 2 つともその帯。前提が外れたら読まない"},
    "前提": {"D": "92.3 前提：|場(256, T/8192) − 場(256, T/16384)| の最大 ÷ 3 ÷ e(256)：N1 1.33e-03（N2 7.61e-04）。≤ 0.01"
                  "（#469 の (a)）。外れたら次数を読まない",
             "A": "主・N1・N = 256 で d/3 ≤ 0.01 × e(256)"},
    "K4": {"D": "92.3 K4：時間の次数（N1・N = 64、T/16〜128 の場の差の比 2 つ）：主 4.0052・4.0023（差 9.472211e-06・2.364999e-06・"
                "5.909145e-07）、対照 4.0051・4.0023。2 つとも [3.3, 4.7]（#469 の読み）。読み",
           "A": "形ごとに、場の差の比 2 つが [3.3, 4.7]"},
    "K5": {"D": "92.3 K5：主の誤差 ÷ 対照の誤差（同じ製造解・格子・Δt）：N1 7.693e-04（N = 128）・1.717e-04（256）、N2 2.246e-03・"
                "4.781e-04。N = 128 で ≤ 0.005、N = 256 で ≤ 0.001（N1・N2 の両方）。N = 64 は記録（3.710e-03・1.174e-02）。読み",
           "A": "製造解ごとに、N = 128 の比 ≤ 0.005、N = 256 の比 ≤ 0.001"},
    "K6": {"D": "92.3 K6：主の誤差 ÷ #469 の W-n（6/3 の SBP の対）の記録（N1）：0.262・0.183・0.145・0.127。記録だけ",
           "A": "記録"},
    "C5": {"D": "92.3 C5：最小の幅の形（N1）：誤差と傾き（3.949・3.975）。記録だけ", "A": "記録"},
    "言えない": {"D": "92.4：主の傾きが 4 より上（4.1〜4.2）に見えるのは漸近の前。F 7466167351：「4 次より上」とは書かない",
                 "A": "読みの行では「4 以上の帯の内」とだけ書く"},
}


if __name__ == "__main__":
    raise SystemExit(main())
