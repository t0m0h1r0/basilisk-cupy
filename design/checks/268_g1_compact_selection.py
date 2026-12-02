"""#268（G1。F の指示 2026-12-02：コンパクトな閉じ方の残り = 係数の選び方、時間発展で崩れないか。模型の範囲）
内部 6 次・端 3 次のコンパクトな閉じ方（design/268_g1_wall_closure.md の 6.2 節。T = A^{-1}、A は 5 重対角）の、解の族の中の選び方 2 つと、
粘着壁の 1 モードの非定常の Stokes の模型。**問い・選び方・予測・決まりは、流す前に、このコミットに固定して push する。**

足す条件（6.2 節に無かった物）  粘着壁の粘性の閉じ方（8.1 節）は、壁の頂点の応力 τ_0 と、壁の頂点の重み H_v,0 を使う。6.2 節の式は
    滑り壁の射影だけを見ていて、これを決めていなかった。壁で値 g を取る 3 次式までの u に対して τ_0 = u'(0) となる条件
    （A^T H_v τ = −Δ^T u − e_0 g の第 0 行）：H_v,0 + Σ_r B[r][0] = 1/2、Σ_r B[r][0] 2r = 1/4、Σ_r B[r][0] 3r² = 1/8（h = 1、B = H_v A）。
    未知数 61（B の 6 行 × 9 列、H_v の 6 点、H_v,0）、式 51。
選び方（2 つ。固定）
    S-min  内部の行の延長（H_v = 1、H_v,0 = 1/2）からの最小ノルムの解（6.2 節と同じ決まり）。
    S-acc  同じ線形の式の解の中で、端の行の 4 次式の残差（B X^(4) − H_v x^4、列の Σ_r B[r][c] 4r³ − [(c+½)^4 − (c−½)^4]、壁の行の
           Σ_r B[r][0] 4r³ − 1/16）の二乗和 + 1e-6 ×（延長からのずれの二乗）を最小にする解。
模型  x は 1 モード（k = 2π、微分は厳密）、y に粘着壁、ν = 0.05。ψ = sin(kx) y²(1−y)² e^y e^{−t}、p = cos(kx)(e^{−y} + y²) e^{−t}、
      外力は製造解から。段は SDIRK2（γ = 1 − 1/√2、拘束つき：各段で発散 0）。T = 0.5。
予測（固定）
  (K0) 道具：線形の式の残差 1e-10 以下。D・G の端の行が 3 次式まで正確（1e-9、N = 64）。壁の頂点の応力が、壁で 0 の 3 次式まで正確。
  (K1) H_v（壁の頂点を含む）が全て正、A の条件数が 10 以下（S-acc は弱い）。
  (K2) 構造：質量の行列 × 粘性の作用素が対称（相対 1e-10）。発散 0 の部分空間の上の作用素の固有値が全て 0 以下（強い）。
  (K3) 空間：Δt = T/4096 で、速度の最大の誤差の傾き（N = 64 → 128）が [3.6, 4.4]（中）。
  (K4) 時間：N = 64、ステップ数 16・32・64 の、同じ格子の Δt = T/4096 の解との差の比が 2 つとも [3.3, 4.7]（中）。
  (K5) 外力なし・乱数の初めの場（射影して発散 0）で、ν Δt / h² = 10 と 1000、200 ステップ：質量のノルムが増えない（比 1 + 1e-10 以下）、
       発散が 1e-9 以下（相対）（強い：構造から）。
  (K6) S-acc の端の 4 次式の誤差（D・G の端の行の最大、N = 64）が S-min の 0.5 倍以下、Stokes の誤差（N = 128）が 1.2 倍以下（弱い）。
決まり（固定）  S-acc が (K0)〜(K5) を満たし (K6) が当たり → 「選び方は S-acc を勧める」。そうでなく S-min が (K0)〜(K5) を満たす →
    「S-min を勧める（S-acc は、外した項目を書く）」。どちらも満たさない → 「この 2 つの選び方では、時間発展の模型で成り立たない」と書く。
    採用する係数の表は決めない（選び方の決まりまで。実装は A）。
"""

from __future__ import annotations

import importlib.util
import math
import os

import numpy as np
from scipy.linalg import lu_factor, lu_solve, null_space

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C6 = _load("c6", "268_g1_compact_closure6.py")
INNER = C6.INNER
R, NCOL = 6, 9
NB = R * NCOL
NU_ = NB + R + 1                                              # B, H_v(1..R), H_v0
K, NU, GAM, T = 2 * math.pi, 0.05, 1.0 - 1.0 / math.sqrt(2.0), 0.5


def system(hc):
    J = R + 6
    hcx = np.concatenate([hc, np.ones(J)])
    xc = np.arange(len(hcx)) + 0.5
    X = [np.ones(J + 1)] + [np.array([(k * hcx[:j] * xc[:j] ** (k - 1)).sum() for j in range(J + 1)]) for k in (1, 2, 3, 4)]
    idx = lambda r, c: (r - 1) * NCOL + c                     # noqa: E731
    con, rhs, obj, orhs = [], [], [], []
    for r in range(1, R + 1):
        for k in range(5):
            row = np.zeros(NU_)
            row[[idx(r, c) for c in range(NCOL)]] = X[k][:NCOL]
            row[NB + r - 1] = -float(r) ** k
            (con if k < 4 else obj).append(row)
            (rhs if k < 4 else orhs).append(0.0)
    for c in range(1, R + 3):
        for k in (1, 2, 3, 4):
            w = lambda r: k * float(r) ** (k - 1)             # noqa: E731
            fix = sum(INNER[c - r + 2] * w(r) for r in range(R + 1, R + 5) if abs(c - r) <= 2)
            row = np.zeros(NU_)
            for r in range(1, R + 1):
                row[idx(r, c)] = w(r)
            (con if k < 4 else obj).append(row)
            (rhs if k < 4 else orhs).append((c + 0.5) ** k - (c - 0.5) ** k - fix)
    for k in (1, 2, 3, 4):
        row = np.zeros(NU_)
        for r in range(1, R + 1):
            row[idx(r, 0)] = k * float(r) ** (k - 1)
        if k == 1:
            row[NU_ - 1] = 1.0
        (con if k < 4 else obj).append(row)
        (rhs if k < 4 else orhs).append(0.5 ** k)
    x0 = np.zeros(NU_)
    for r in range(1, R + 1):
        for o in range(-2, 3):
            if 0 <= r + o < NCOL:
                x0[idx(r, r + o)] = INNER[o + 2]
    x0[NB:NB + R] = 1.0
    x0[-1] = 0.5
    return np.array(con), np.array(rhs), np.array(obj), np.array(orhs), x0


def select(hc, kind):
    Ac, bc, Ao, bo, x0 = system(hc)
    dx, *_ = np.linalg.lstsq(Ac, bc - Ac @ x0, rcond=None)
    xp = x0 + dx
    if kind == "acc":
        Z = null_space(Ac)
        Aq = np.vstack([Ao @ Z, 1e-3 * Z])
        bq = np.concatenate([bo - Ao @ xp, 1e-3 * (x0 - xp)])
        z, *_ = np.linalg.lstsq(Aq, bq, rcond=None)
        xp = xp + Z @ z
    return {"hc": hc, "B": xp[:NB].reshape(R, NCOL), "hv": xp[NB:NB + R], "hv0": float(xp[-1]),
            "residual": float(np.abs(Ac @ xp - bc).max()), "obj": float(np.linalg.norm(Ao @ xp - bo))}


def build(n, sol):
    h = 1.0 / n
    A = np.zeros((n + 1, n + 1))
    A[0, 0] = A[n, n] = 1.0
    hv, hc = np.ones(n + 1), np.ones(n)
    for r in range(R + 1, n - R):
        A[r, r - 2:r + 3] = INNER
    for r in range(1, R + 1):
        for c in range(NCOL):
            A[r, c] = A[n - r, n - c] = sol["B"][r - 1, c] / sol["hv"][r - 1]
        hv[r] = hv[n - r] = sol["hv"][r - 1]
    hv[0] = hv[n] = sol["hv0"]
    for i in range(len(sol["hc"])):
        hc[i] = hc[n - 1 - i] = sol["hc"][i]
    Tm = np.linalg.inv(A)
    Dl = np.zeros((n, n + 1))
    for j in range(n):
        Dl[j, j], Dl[j, j + 1] = -1.0, 1.0
    Dfull = (Dl @ Tm) / (hc[:, None] * h)
    Hc, Hv = hc * h, hv * h
    Gfull = -(Dfull.T * Hc) / Hv[:, None]                     # all vertices; the wall rows are the adjoint's (8.1 節)
    Lu = Dfull @ Gfull                                        # no-slip (g = 0)
    Lv = (Gfull @ Dfull)[1:n, 1:n]
    return {"A": A, "D": Dfull, "G": Gfull, "Lu": Lu, "Lv": Lv, "Hc": Hc, "Hv": Hv, "Dy": Dfull[:, 1:n], "Gy": Gfull[1:n, :]}


def accuracy(n, sol):
    h = 1.0 / n
    O = build(n, sol)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for k in range(5):
        ed = np.abs(O["D"] @ xv ** k - (k * xc ** (k - 1) if k else 0 * xc))[:9].max()
        eg = np.abs(O["Gy"] @ xc ** k - (k * xv[1:n] ** (k - 1) if k else 0 * xv[1:n]))[:9].max()
        out[k] = (float(ed), float(eg))
    wall = max(abs(float((O["G"] @ xc ** k)[0]) - (1.0 if k == 1 else 0.0)) for k in (1, 2, 3))   # u = x^k vanishes on the wall
    return out, wall, float(np.linalg.cond(O["A"]))


def g0(y):
    return y ** 2 * (1 - y) ** 2 * np.exp(y)


def gder(y):
    P, P1, P2, P3 = y ** 2 * (1 - y) ** 2, 2 * y - 6 * y ** 2 + 4 * y ** 3, 2 - 12 * y + 12 * y ** 2, -12 + 24 * y
    e = np.exp(y)
    return (P + P1) * e, (P + 2 * P1 + P2) * e, (P + 3 * P1 + 3 * P2 + P3) * e


def stokes_ops(n, sol):
    O = build(n, sol)
    m = n - 1
    N = np.zeros((n + m, n + m))
    N[:n, :n] = NU * (O["Lu"] - K * K * np.eye(n))
    N[n:, n:] = NU * (O["Lv"] - K * K * np.eye(m))
    Gm = np.vstack([-K * np.eye(n), O["Gy"]])                 # grad of p = cos(kx) F: (-K F, Gy F)
    Dm = np.hstack([K * np.eye(n), O["Dy"]])
    M = np.concatenate([O["Hc"], O["Hv"][1:n]])
    return N, Gm, Dm, M


def march(n, sol, steps, forced=True, u0=None, tend=T):
    h = 1.0 / n
    N, Gm, Dm, M = stokes_ops(n, sol)
    m = n - 1
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    g1c, g2c, g3c = gder(yc)
    g1v, g2v, _ = gder(yv)
    Fq, dFq = np.exp(-yc) + yc ** 2, -np.exp(-yv) + 2 * yv
    ue = np.concatenate([g1c, -K * g0(yv)])
    fs = np.concatenate([-g1c - NU * (g3c - K * K * g1c) - K * Fq, K * g0(yv) - NU * (-K * g2v + K ** 3 * g0(yv)) + dFq])
    f = (lambda t: fs * math.exp(-t)) if forced else (lambda t: 0.0 * fs)
    tau = tend / steps
    S = np.zeros((2 * n + m, 2 * n + m))
    S[:n + m, :n + m] = np.eye(n + m) - GAM * tau * N
    S[:n + m, n + m:] = GAM * tau * Gm
    S[n + m:, :n + m] = Dm
    lu = lu_factor(S)
    u = ue.copy() if u0 is None else u0.copy()
    emax, dmax, e_prev = 0.0, 0.0, None
    t = 0.0
    for _ in range(steps):
        s1 = lu_solve(lu, np.concatenate([u + GAM * tau * f(t + GAM * tau), np.zeros(n)]))[:n + m]
        k1 = (s1 - u) / (GAM * tau)
        u_new = lu_solve(lu, np.concatenate([u + (1 - GAM) * tau * k1 + GAM * tau * f(t + tau), np.zeros(n)]))[:n + m]
        en = float(M @ u_new ** 2)
        if e_prev is not None:
            emax = max(emax, en / e_prev)
        e_prev = en
        dmax = max(dmax, float(np.abs(Dm @ u_new).max() / max(1e-300, np.abs(K * u_new[:n]).max())))
        u, t = u_new, t + tau
    return u, ue * math.exp(-tend), emax, dmax


def structure(n, sol):
    N, Gm, Dm, M = stokes_ops(n, sol)
    S = M[:, None] * N
    sym = float(np.abs(S - S.T).max() / np.abs(S).max())
    Z = null_space(Dm / np.sqrt(M)[None, :])                  # M-orthonormal basis of the divergence-free subspace (scaled)
    Ns = (np.sqrt(M)[:, None] * N) / np.sqrt(M)[None, :]
    ev = np.linalg.eigvalsh(Z.T @ ((Ns + Ns.T) / 2) @ Z)
    return sym, float(ev.max()), float(ev.min())


def main():
    hc = C6.hc_block(5)
    res = {}
    for kind in ("min", "acc"):
        sol = select(hc, kind)
        acc, wall, cond = accuracy(64, sol)
        k0 = sol["residual"] <= 1e-10 and all(max(acc[k]) <= 1e-9 for k in range(4)) and wall <= 1e-9
        k1 = min(sol["hv"].min(), sol["hv0"]) > 0 and cond <= 10
        sym, evmax, evmin = structure(48, sol)
        k2 = sym <= 1e-10 and evmax <= 1e-9 * abs(evmin)
        e = {}
        for n in (32, 64, 128):
            u, ue, _, dm = march(n, sol, 4096)
            e[n] = float(np.abs(u - ue).max())
        slope = [math.log2(e[32] / e[64]), math.log2(e[64] / e[128])]
        k3 = 3.6 <= slope[1] <= 4.4
        ref, _, _, _ = march(64, sol, 4096)
        te = [float(np.abs(march(64, sol, s)[0] - ref).max()) for s in (16, 32, 64)]
        tr = [te[0] / te[1], te[1] / te[2]]
        k4 = all(3.3 <= x <= 4.7 for x in tr)
        k5, rec5 = True, []
        rng = np.random.default_rng(20261202)
        N_, Gm, Dm, M = stokes_ops(64, sol)
        w = rng.standard_normal(len(M))
        Gs = -(Dm.T) / M[:, None]                             # M-adjoint gradient for the projection of the initial field
        w = w - Gs @ np.linalg.solve(Dm @ Gs, Dm @ w)
        for cfl in (10.0, 1000.0):
            tau = cfl * (1 / 64) ** 2 / NU
            _, _, emax, dm = march(64, sol, 200, forced=False, u0=w, tend=200 * tau)
            rec5.append((cfl, emax, dm))
            k5 &= emax <= 1 + 1e-10 and dm <= 1e-9
        res[kind] = dict(sol=sol, acc=acc, wall=wall, cond=cond, k=(k0, k1, k2, k3, k4, k5), e=e, slope=slope, tr=tr, te=te,
                         struct=(sym, evmax, evmin), rec5=rec5, end4=max(acc[4]))
        print("S-%s  H_v0 = %.4f、H_v = %s、cond(A) = %.3f、線形の式の残差 %.1e、4 次式の残差の和 %.3e" % (
            kind, sol["hv0"], np.round(sol["hv"], 4).tolist(), cond, sol["residual"], sol["obj"]), flush=True)
        print("   (K0) %s 端の精度（k = 0..3 の最大）%.1e、壁の応力 %.1e   (K1) %s" % (
            "当たり" if k0 else "外れ", max(max(acc[k]) for k in range(4)), wall, "当たり" if k1 else "外れ"))
        print("   (K2) %s 対称性 %.1e、固有値の最大 %.3e・最小 %.3e" % ("当たり" if k2 else "外れ", sym, evmax, evmin))
        print("   (K3) %s 誤差 %.3e %.3e %.3e、傾き %.2f・%.2f" % ("当たり" if k3 else "外れ", e[32], e[64], e[128], *slope))
        print("   (K4) %s 時間の誤差 %.3e %.3e %.3e、比 %.2f・%.2f" % ("当たり" if k4 else "外れ", *te, *tr))
        print("   (K5) %s " % ("当たり" if k5 else "外れ") + "；".join("νΔt/h² = %g：ノルムの比の最大 %.12f、発散 %.1e" % r for r in rec5))
        print("   端の 4 次式の誤差（D・G、N = 64）%.3e・%.3e" % acc[4], flush=True)
    k6 = res["acc"]["end4"] <= 0.5 * res["min"]["end4"] and res["acc"]["e"][128] <= 1.2 * res["min"]["e"][128]
    print("(K6) %s  端の 4 次式の誤差の比 %.3f、Stokes の誤差（N = 128）の比 %.3f" % (
        "当たり" if k6 else "外れ", res["acc"]["end4"] / res["min"]["end4"], res["acc"]["e"][128] / res["min"]["e"][128]))
    okm, oka = all(res["min"]["k"]), all(res["acc"]["k"])
    print("決まり：" + ("選び方は S-acc を勧める" if (oka and k6) else "S-min を勧める（S-acc は、外した項目を書く）" if okm
                      else "この 2 つの選び方では、時間発展の模型で成り立たない"))


if __name__ == "__main__":
    main()
