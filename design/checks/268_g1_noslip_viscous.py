"""#268 / #469 (G1 の W-n：粘着壁の、壁の向きの粘性の閉じ方。F の依頼 2026-12-02)

閉じ方（設計は design/268_g1_wall_closure.md の 8 節。ここは確かめ）
  壁に平行な成分 u（セル中心 y_c。壁は頂点で、u の点ではない。壁の値 g_0・g_N を与える）:
      τ = -H_v^{-1} D_vc^T H_c u + H_v^{-1} (e_N g_N - e_0 g_0)     （全ての頂点 0..N。内部の頂点では D_cv u に一致。
                                                                    壁の頂点では (D_cv u)_壁 ∓ (外挿した壁の値 - g) / H_v,壁）
      L_u u = D_vc τ
  壁に垂直な成分 v（頂点。壁の頂点の値 v_0・v_N は与える）:  L_v v = D_cv (D_vc v) の内部の行。
実行の前に固定した予測（s = 端の次数。2 次の対 s = 1、4 次の対 s = 2、6 次の対 s = 3）
  V1  2 次の対の L_u は、ふつうの MAC の鏡像（ゴースト）の閉じ方に一致：壁のセルの行 (u_1 - 3 u_0 + 2 g) / h^2
      （行列とデータの差 <= 1e-12 × 1/h^2）。
  V2  H_c L_u と H_v L_v は対称（相対 1e-12）で、負定値（最大の固有値 < 0）。3 つの対とも。
  V3  1 次元の Poisson（L u = f、両端 Dirichlet、壁の値は 0 でない、対称性のない解 e^y sin 3y + 0.3）:
      最大の誤差の傾き（128 → 256）が、u 型・v 型とも [s + 0.6, s + 1.4]（= 全体 s + 1 次）。
  V4  1 モードの定常の Stokes（x は e^{ikx}、k = 2π、ν = 0.05。粘着壁。ψ = sin(kx) y^2 (1-y)^2 e^y、
      p = cos(kx)(e^{-y} + y^2)）を、D・G（随伴の対）・L_u・L_v で解く：速度の最大の誤差の傾きが [s + 0.6, s + 1.4]、
      離散の発散が 1e-9 以下（相対）。
  V5  design/268_g1_wall_closure.md の 5 節で固定した予測：6 次の対の射影の模型（滑り壁）の傾き [3.6, 4.4]。
  6 次の対の係数は、A の写し（コミット c7a10f6 の prototypes/g1/sbp63.py：Shashkin ら 2025 の付録 A、A の読み 3 つ）を
  git show で読む。読めなければ 6 次の行は「係数なし」と書き、語を付けない。
  読み（固定）：V3・V4 が 3 つの対で当たり → 「この閉じ方で、粘着壁の全体の次数は、滑り壁の射影と同じ 端の次数 + 1」。
      外れ → その行を外れと書く。傾きが線より上（良い側）でも外れと数える。
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ws", os.path.join(_here, "268_g1_wall_structure.py"))
WS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WS)

A_COMMIT = "c7a10f6"


def _sbp63():
    try:
        src = subprocess.run(["git", "show", A_COMMIT + ":prototypes/g1/sbp63.py"], capture_output=True, text=True,
                             cwd=_here, check=True).stdout
    except Exception:                                       # noqa: BLE001
        return None
    ns = {"__name__": "sbp63"}
    exec(compile(src, "sbp63.py", "exec"), ns)              # A's module: numpy only, no side effects at import
    return ns["ops"]


OPS63 = _sbp63()


@functools.lru_cache(maxsize=None)
def pair(kind, n):
    """D_cv ((n+1) x n), D_vc (n x (n+1)), h_v (n+1), h_c (n) with h = 1/n (floats)."""
    h = 1.0 / n
    if kind == "sbp63":
        Dcv, Dvc, Hv, Hc, _, _ = OPS63(n)
        return Dcv, Dvc, np.diag(Hv).copy(), np.diag(Hc).copy()
    dcv, dvc, hv, hc = (WS.sbp42 if kind == "sbp42" else WS.sbp21)(n)
    return np.array(dcv, float) / h, np.array(dvc, float) / h, np.array(hv, float) * h, np.array(hc, float) * h


def visc(kind, n):
    """L_u (n x n) and its data map Bu (n x 2: columns g_0, g_N); L_v ((n-1) x (n-1)) and its data map Bv."""
    Dcv, Dvc, hv, hc = pair(kind, n)
    tau_u = -(Dvc.T * hc) / hv[:, None]                     # (n+1) x n
    tau_g = np.zeros((n + 1, 2))
    tau_g[0, 0], tau_g[n, 1] = -1.0 / hv[0], 1.0 / hv[n]
    Lu, Bu = Dvc @ tau_u, Dvc @ tau_g
    full = Dcv @ Dvc                                        # (n+1) x (n+1)
    Lv, Bv = full[1:n, 1:n], full[1:n][:, [0, n]]
    return Lu, Bu, Lv, Bv, Dcv, Dvc, hv, hc


def fex(y):
    return np.exp(y) * np.sin(3 * y) + 0.3


def d2fex(y):
    return np.exp(y) * (6 * np.cos(3 * y) - 8 * np.sin(3 * y))


def poisson(kind, n):
    h = 1.0 / n
    Lu, Bu, Lv, Bv, *_ = visc(kind, n)
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    g = np.array([fex(0.0), fex(1.0)])
    u = np.linalg.solve(Lu, d2fex(yc) - Bu @ g)
    v = np.linalg.solve(Lv, d2fex(yv) - Bv @ g)
    return float(np.abs(u - fex(yc)).max()), float(np.abs(v - fex(yv)).max())


K, NU = 2 * math.pi, 0.05


def gs(y):
    return y ** 2 * (1 - y) ** 2 * np.exp(y)


def _poly_derivs(y):
    """g = P e^y, P = y^2 (1-y)^2: g', g'', g''' from P's derivatives."""
    P = y ** 2 * (1 - y) ** 2
    P1 = 2 * y - 6 * y ** 2 + 4 * y ** 3
    P2 = 2 - 12 * y + 12 * y ** 2
    P3 = -12 + 24 * y
    e = np.exp(y)
    return (P + P1) * e, (P + 2 * P1 + P2) * e, (P + 3 * P1 + 3 * P2 + P3) * e


def stokes(kind, n):
    """u = sin(kx) U, v = cos(kx) V, p = cos(kx) F. U = g', V = -K g, F = e^{-y} + y^2. No-slip: U = V = 0 on the walls.
    -nu (U'' - K^2 U) - K F = fu;  -nu (V'' - K^2 V) + F' = fv;  K U + V' = 0."""
    h = 1.0 / n
    Lu, Bu, Lv, Bv, Dcv, Dvc, hv, hc = visc(kind, n)
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    g1c, g2c, g3c = _poly_derivs(yc)
    g1v, g2v, _ = _poly_derivs(yv)
    Ue, Ve = g1c, -K * gs(yv)
    F, dF = np.exp(-yc) + yc ** 2, -np.exp(-yv) + 2 * yv
    fu = -NU * (g3c - K * K * g1c) - K * F
    fv = -NU * (-K * g2v + K ** 3 * gs(yv)) + dF
    Dy = Dvc[:, 1:n]
    Gy = -(Dy.T * hc) / hv[1:n, None]
    m = n - 1
    A = np.zeros((2 * n + m, 2 * n + m))
    A[:n, :n] = -NU * (Lu - K * K * np.eye(n))
    A[:n, n + m:] = -K * np.eye(n)
    A[n:n + m, n:n + m] = -NU * (Lv - K * K * np.eye(m))
    A[n:n + m, n + m:] = Gy
    A[n + m:, :n] = K * np.eye(n)
    A[n + m:, n:n + m] = Dy
    sol = np.linalg.solve(A, np.concatenate([fu, fv, np.zeros(n)]))     # wall data are 0 (no-slip)
    U, V = sol[:n], sol[n:n + m]
    return {"max": float(max(np.abs(U - Ue).max(), np.abs(V - Ve).max())),
            "div": float(np.abs(K * U + Dy @ V).max() / np.abs(K * Ue).max())}


def projection63(n):
    h = 1.0 / n
    Dcv, Dvc, hv, hc = pair("sbp63", n)
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    Dy = Dvc[:, 1:n]
    Hv = hv[1:n]
    Gy = -(Dy.T * hc) / Hv[:, None]
    k = WS.K
    Ue, Ve = WS.dg(yc), -k * WS.g(yv)
    Wu, Wv = Ue - k * WS.q(yc), Ve + WS.dq(yv)

    def P(wu, wv):
        F = np.linalg.solve(-k * k * np.eye(n) + Dy @ Gy, k * wu + Dy @ wv)
        return wu + k * F, wv - Gy @ F
    U, V = P(Wu, Wv)
    U2, V2 = P(U, V)
    nrm = lambda a, b: math.sqrt(float(hc @ a ** 2 + Hv @ b ** 2))      # noqa: E731
    return {"max": float(max(np.abs(U - Ue).max(), np.abs(V - Ve).max())),
            "div": float(np.abs(k * U + Dy @ V).max() / max(1.0, np.abs(k * Wu).max())),
            "idem": nrm(U2 - U, V2 - V) / nrm(U, V), "norm_ratio": nrm(U, V) / nrm(Wu, Wv)}


def main():
    res = {}
    # V1
    n = 16
    h = 1.0 / n
    Lu, Bu, *_ = visc("sbp21", n)
    ref = (np.eye(n, k=1) + np.eye(n, k=-1) - 2 * np.eye(n)) / h ** 2
    ref[0, 0] = ref[-1, -1] = -3 / h ** 2
    refB = np.zeros((n, 2))
    refB[0, 0] = refB[-1, 1] = 2 / h ** 2
    d1 = float(max(np.abs(Lu - ref).max(), np.abs(Bu - refB).max()) * h ** 2)
    res["V1"] = {"difference_times_h2": d1, "hit": d1 <= 1e-12}
    kinds = [("sbp21", 1), ("sbp42", 2)] + ([("sbp63", 3)] if OPS63 else [])
    ns = (32, 64, 128, 256)
    for kind, s in kinds:
        Lu, Bu, Lv, Bv, Dcv, Dvc, hv, hc = visc(kind, 64)
        Su, Sv = hc[:, None] * Lu, hv[1:64, None] * Lv
        sym = float(max(np.abs(Su - Su.T).max() / np.abs(Su).max(), np.abs(Sv - Sv.T).max() / np.abs(Sv).max()))
        ev = float(max(np.linalg.eigvalsh((Su + Su.T) / 2 / hc[:, None] ** 0.5 / hc[None, :] ** 0.5).max(),
                       np.linalg.eigvalsh((Sv + Sv.T) / 2 / hv[1:64, None] ** 0.5 / hv[None, 1:64] ** 0.5).max()))
        po = {m: poisson(kind, m) for m in ns}
        st = {m: stokes(kind, m) for m in ns}
        slu = [math.log2(po[a][0] / po[b][0]) for a, b in zip(ns[:-1], ns[1:])]
        slv = [math.log2(po[a][1] / po[b][1]) for a, b in zip(ns[:-1], ns[1:])]
        sls = [math.log2(st[a]["max"] / st[b]["max"]) for a, b in zip(ns[:-1], ns[1:])]
        lo, hi = s + 0.6, s + 1.4
        res[kind] = {"s": s, "V2_symmetry": sym, "V2_max_eigenvalue": ev, "V2_hit": bool(sym <= 1e-12 and ev < 0),
                     "V3_errors_u": [po[m][0] for m in ns], "V3_errors_v": [po[m][1] for m in ns],
                     "V3_slopes_u": slu, "V3_slopes_v": slv, "V3_hit": bool(lo <= slu[-1] <= hi and lo <= slv[-1] <= hi),
                     "V4_errors": [st[m]["max"] for m in ns], "V4_slopes": sls,
                     "V4_div_max": max(st[m]["div"] for m in ns),
                     "V4_hit": bool(lo <= sls[-1] <= hi and max(st[m]["div"] for m in ns) <= 1e-9), "line": [lo, hi]}
    if OPS63:
        pr = {m: projection63(m) for m in (16, 32, 64, 128, 256)}
        mm = (16, 32, 64, 128, 256)
        sl = [math.log2(pr[a]["max"] / pr[b]["max"]) for a, b in zip(mm[:-1], mm[1:])]
        res["V5"] = {"errors": [pr[m]["max"] for m in mm], "slopes": sl, "div_max": max(pr[m]["div"] for m in mm),
                     "idem_max": max(pr[m]["idem"] for m in mm), "norm_ratio_max": max(pr[m]["norm_ratio"] for m in mm),
                     "hit": bool(3.6 <= sl[-1] <= 4.4 and max(pr[m]["div"] for m in mm) <= 1e-9
                                 and max(pr[m]["idem"] for m in mm) <= 1e-9
                                 and max(pr[m]["norm_ratio"] for m in mm) <= 1 + 1e-12)}
    else:
        res["sbp63"] = "係数なし"
    allhit = all(res[k]["V3_hit"] and res[k]["V4_hit"] for k, _ in kinds) and len(kinds) == 3
    res["reading"] = ("この閉じ方で、粘着壁の全体の次数は、滑り壁の射影と同じ 端の次数 + 1" if allhit
                      else "外れ（か、6 次の係数なし）あり：上の文は書かない")
    json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
    print()
    print("V1", "当たり" if res["V1"]["hit"] else "外れ")
    for k, _ in kinds:
        print(k, "V2", "当たり" if res[k]["V2_hit"] else "外れ", "V3 %.2f %.2f" % (res[k]["V3_slopes_u"][-1], res[k]["V3_slopes_v"][-1]),
              "当たり" if res[k]["V3_hit"] else "外れ", "V4 %.2f" % res[k]["V4_slopes"][-1], "当たり" if res[k]["V4_hit"] else "外れ")
    if "V5" in res:
        print("V5 %.2f" % res["V5"]["slopes"][-1], "当たり" if res["V5"]["hit"] else "外れ")
    print(res["reading"])


if __name__ == "__main__":
    main()
