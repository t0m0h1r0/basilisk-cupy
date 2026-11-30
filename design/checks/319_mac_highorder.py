"""design/319 の H 節の確認：主の候補の高次化（面の値を作る変換 T を、恒等から T_4 = I − δ²/24 などに替える）が、
有限の区間（相の区間、壁）の端で構造的に妨げられないか。小さい行列だけ（ソルバーは動かさない）。

主張（導出は H 節。ここは数値の確認）
  有限の区間の上の T = I + N について、行の和が 1（N 1 = 0）、列の和が 1（N^T 1 = 0）なら、行 f の 1 次のモーメント
  ν_f = Σ_g N_fg (x_g − x_f) と 2 次のモーメント μ_f = Σ_g N_fg (x_g − x_f)² は
        Σ_f ν_f = 0、   Σ_f (μ_f + 2 x_f ν_f) = 0
  を満たす（1^T N x = 0 と 1^T N x² = 0 を、行ごとに書いたもの）。
  内部の行が T_4（μ = −h²/12、ν = 0）なら、端の行が全て 2 次（ν = 0）であることはできず、
  区間の両端は、合計でちょうど ± h/24 の 1 次のモーメントを負う（閉じ方に依らない）。

予測（実行の前に固定）
  (H1) 帯状の閉じ方（帯の幅 3、端の 5 行を自由）を、「行の和 1・列の和 1・全ての行で ν = 0・内部は T_4」の連立で解くと、
       解が無い（最小二乗の残差が 0 にならない：1e-6 以上）。ν = 0 を外すと解がある（残差 1e-12 以下）。
       そのときの各端の Σ ν は ± h/24（相対 1e-8 以内）。T_6（内部が I − δ²/24 + (3/640) δ⁴）でも同じ値。
  (H2) 層の二相の射影の試験（界面が格子の面の上、密度比 1e3。状態は双対の平均 q、面の値は u = T q。
       T は、界面に沿う方向は T_4（一様）、界面を横切る方向は T_4 を相ごとの区間に対称に切る）：
       面の値の最大の誤差は 1 次（N = 32 → 256 の次数 0.7〜1.3）で、N = 128・256 では T = I（2 次）より大きい。
       界面から 4 面以上離れた法線の面では、次数 3.5 以上。

実行の後に足したもの（(H2) の予測は外れた：誤差は 1 次ではなく約 3 次で、T = I より小さい。原因を確かめるための量）
  射影の前の面の値 T q*（q* は入力 w の厳密な双対の平均）の、w の面の値に対する誤差：端の行の 1 次のモーメントの欠陥が、
  ここには 1 次で現れるはず（(h/24) |w'|）。射影の後に消えていれば、欠陥は「界面をはさむ逆符号の対」で、ほぼ離散の勾配として
  射影が除いている。あわせて、射影の後の q の、厳密な双対の平均（質量平均）に対する誤差も出す。

実行：python design/checks/319_mac_highorder.py        （numpy。数秒）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_layered", pathlib.Path(__file__).with_name("319_mac_layered.py"))
_ly = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ly)


def interior(n, kind):
    """N = T − I of the interior rows on an interval of n faces (h = 1), rows without a full stencil left empty."""
    N = np.zeros((n, n))
    reach = 1 if kind == "T4" else 2
    for f in range(reach, n - reach):
        N[f, f - 1:f + 2] += np.array([-1.0, 2.0, -1.0]) / 24
        if kind == "T6":
            N[f, f - 2:f + 3] += 3.0 / 640 * np.array([1.0, -4.0, 6.0, -4.0, 1.0])
    return N


def closure(n, kind, consistent, free=5, band=3):
    """Least-squares solution for the entries of the `free` rows at each end (within `band` of the diagonal).
    Constraints: row sums 0, column sums 0, and (if `consistent`) first moments 0 in every row. Returns the residual
    and the sums of the first moments of the rows at the two ends."""
    N0 = interior(n, kind)
    rows = list(range(free)) + list(range(n - free, n))
    unknown = [(f, g) for f in rows for g in range(max(0, f - band), min(n, f + band + 1))]
    idx = {fg: k for k, fg in enumerate(unknown)}
    for f in rows:
        N0[f, :] = 0.0
    x = np.arange(n, dtype=float)
    A, b = [], []
    for f in rows:                                             # row sums, first moments
        r = np.zeros(len(unknown))
        r1 = np.zeros(len(unknown))
        for g in range(max(0, f - band), min(n, f + band + 1)):
            r[idx[(f, g)]] = 1.0
            r1[idx[(f, g)]] = x[g] - x[f]
        A.append(r)
        b.append(0.0)
        if consistent:
            A.append(r1)
            b.append(0.0)
    for g in range(n):                                         # column sums (the fixed interior rows on the right-hand side)
        r = np.zeros(len(unknown))
        for f in rows:
            if (f, g) in idx:
                r[idx[(f, g)]] = 1.0
        if r.any() or abs(N0[:, g].sum()) > 0:
            A.append(r)
            b.append(-N0[:, g].sum())
    A, b = np.array(A), np.array(b)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    res = float(np.abs(A @ sol - b).max())
    N = N0.copy()
    for (f, g), k in idx.items():
        N[f, g] = sol[k]
    nu = N @ x - x * N.sum(axis=1)
    mu = N @ (x * x) - 2 * x * (N @ x) + x * x * N.sum(axis=1)
    return res, float(nu[:n // 2].sum()), float(nu[n // 2:].sum()), float(np.abs((mu + 2 * x * nu).sum()))


def layered(n, ratio, kind, a=0.25, b=0.75, m=1):
    """The layered projection test with the state q = dual mass averages and the face values u = T q.
    Returns the errors of the face values: (max over the normal faces, max over the tangential rows,
    max over the normal faces at least 4 faces away from the interfaces)."""
    fields, k = _ly.exact(a, b, ratio, m)
    h = 1.0 / n
    th = k * h
    wrap = lambda y: a + np.mod(y - a, 1.0)                    # noqa: E731
    xq, wq = np.polynomial.legendre.leggauss(12)
    sinc = np.sin(th / 2) / (th / 2)

    def average(lo, hi, fun, weighted):
        """(mass-weighted) average of fun(y) over [lo, hi], split at the interfaces."""
        cuts = [lo, hi] + [e for e in (a, b, a + 1, b + 1, a - 1, b - 1) if lo < e < hi]
        cuts.sort()
        num = den = 0.0
        for l, r in zip(cuts[:-1], cuts[1:]):
            y = 0.5 * (l + r) + 0.5 * (r - l) * xq
            p, dp, rho = fields(wrap(y))
            wgt = rho if weighted else np.ones_like(rho)
            num = num + (fun(y, p, dp, rho) * wgt * wq).sum() * 0.5 * (r - l)
            den = den + (wgt * wq).sum() * 0.5 * (r - l)
        return num / den, den / (hi - lo)

    ux_fun = lambda y, p, dp, rho: -1j * k * p / rho           # noqa: E731
    uy_fun = lambda y, p, dp, rho: np.cos(2 * np.pi * y) - dp / rho   # noqa: E731
    wy_fun = lambda y, p, dp, rho: np.cos(2 * np.pi * y) + 0j  # noqa: E731
    rho_row = np.array([average(j * h, (j + 1) * h, wy_fun, True)[1] for j in range(n)])
    ux_face = np.array([average(j * h, (j + 1) * h, ux_fun, False)[0] for j in range(n)])       # rows are pure here
    rho_dual = np.array([average((j - 0.5) * h, (j + 0.5) * h, wy_fun, True)[1] for j in range(n)])
    w_dual = np.array([average((j - 0.5) * h, (j + 0.5) * h, wy_fun, True)[0] for j in range(n)]) * sinc
    yf = np.arange(n) * h
    pf, dpf, rhof = fields(wrap(yf + 1e-12))
    uy_face = (np.cos(2 * np.pi * yf) - dpf / rhof) * sinc
    # the transform: x-lines (uniform density along x) by the symbol; y-lines cut into single-phase runs, symmetric
    pure = np.isclose(np.roll(rho_row, 1), rho_row)            # face j between rows j − 1 and j
    Ty = np.eye(n)
    tx = 1.0
    if kind == "T4":
        tx = 1.0 + np.sin(th / 2) ** 2 / 6
        for j in range(n):
            j2 = (j + 1) % n
            if pure[j] and pure[j2] and np.isclose(rho_dual[j], rho_dual[j2]):
                Ty[j, j] += 1 / 24
                Ty[j2, j2] += 1 / 24
                Ty[j, j2] -= 1 / 24
                Ty[j2, j] -= 1 / 24
    dx = 2j * np.sin(th / 2) / h
    D = np.zeros((n, 2 * n), complex)
    for j in range(n):
        D[j, j] = dx
        D[j, n + (j + 1) % n] += 1 / h
        D[j, n + j] -= 1 / h
    T = np.zeros((2 * n, 2 * n))
    T[:n, :n] = tx * np.eye(n)
    T[n:, n:] = Ty
    B = D @ T
    mass = np.concatenate([rho_row, rho_dual])
    q0 = np.concatenate([np.zeros(n), w_dual]).astype(complex)
    S = (B / mass) @ B.conj().T
    q = q0 - (B.conj().T @ np.linalg.solve(S, B @ q0)) / mass
    u = T @ q
    en, et = np.abs(u[n:] - uy_face), np.abs(u[:n] - ux_face)
    before = np.abs((T @ q0)[n:] - np.cos(2 * np.pi * yf) * sinc).max()
    q_exact = np.array([average((j - 0.5) * h, (j + 0.5) * h, uy_fun, True)[0] for j in range(n)]) * sinc
    eq = np.abs(q[n:] - q_exact).max()
    ja, jb = int(round(a * n)), int(round(b * n))
    far = np.array([min(abs(j - ja), abs(j - jb), abs(j - ja - n), abs(j - jb + n)) >= 4 for j in range(n)])
    return float(en.max()), float(et.max()), float(en[far].max()), float(before), float(eq)


if __name__ == "__main__":
    print("(H1) 区間の端の閉じ方（n = 40、h = 1、帯の幅 3、各端の 5 行を自由）")
    for kind in ("T4", "T6"):
        r2 = closure(40, kind, True)
        r1 = closure(40, kind, False)
        print("   %s：全ての行で 2 次（ν = 0）を課すと、連立の残差 %.2e。課さないと %.2e、各端の Σν = %+.6f・%+.6f（h/24 = %.6f）、"
              "恒等式 Σ(μ + 2xν) の残り %.1e" % (kind, r2[0], r1[0], r1[1], r1[2], 1 / 24, r1[3]))
    print("(H2) 層の二相の射影（界面が格子の面の上、密度比 1e3）。面の値 u = T q の最大の誤差")
    NS = (32, 64, 128, 256)
    for kind in ("I", "T4"):
        r = [layered(n, 1e3, kind) for n in NS]
        o = lambda i: np.log(r[0][i] / r[-1][i]) / np.log(NS[-1] / NS[0])   # noqa: E731
        print("   %-3s 法線 %s（次数 %.2f）  接線 %s（%.2f）  界面から 4 面以上離れた法線 %s（%.2f）"
              % (kind, " ".join("%.1e" % x[0] for x in r), o(0), " ".join("%.1e" % x[1] for x in r), o(1),
                 " ".join("%.1e" % x[2] for x in r), o(2)))
        print("       射影の前の面の値 T q* の誤差 %s（%.2f）   射影の後の q の、厳密な双対の平均との差 %s（%.2f）"
              % (" ".join("%.1e" % x[3] for x in r), o(3), " ".join("%.1e" % x[4] for x in r), o(4)))
    print("   波数ごと（監修の判定で足した）。全ての面 = 法線と接線の最大の大きい方。N = 32 → 256 と次数")
    for m in (1, 2, 4, 8):
        for kind in ("I", "T4"):
            r = [layered(n, 1e3, kind, m=m) for n in NS]
            al = [max(x[0], x[1]) for x in r]
            od = lambda v: np.log(v[0] / v[-1]) / np.log(NS[-1] / NS[0])   # noqa: E731
            print("     波数 %d %-3s 法線 %.1e → %.1e（%.2f）  接線 %.1e → %.1e（%.2f）  全ての面 %.1e → %.1e（%.2f）"
                  % (m, kind, r[0][0], r[-1][0], od([x[0] for x in r]), r[0][1], r[-1][1], od([x[1] for x in r]), al[0], al[-1], od(al)))
    r1 = [layered(n, 1.0, "T4") for n in NS]
    print("   対照（密度比 1、T_4、切らない）：法線 %s（次数 %.2f）" % (" ".join("%.1e" % x[0] for x in r1), np.log(r1[0][0] / r1[-1][0]) / np.log(8)))
    print("ok（予測との照合は H 節）")
