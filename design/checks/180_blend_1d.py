"""design/180 の自己点検（一次元・単相・定速の線形の模型。ソルバーは動かさない）。

現行の輸送の 1 回の掃過は、面の体積の流束（CFL 数 C）× 面の値。面の値を
    u^L = u_i + (1 - C)/2 g_i              （現行：g は中心差分の勾配。vof.h・BCG の形）
    u^H = u_i + (1 - C)/2 h u'_i + (1 - C)(1 - 2C)/12 h^2 u''_i   （平均を保つ放物線の掃過の平均。u'・u'' は CCD）
    u   = u^L + theta_F (u^H - u^L)
と混ぜたときの、1 ステップの写像 M（u_i <- u_i - C (u_{i+1/2} - u_{i-1/2})）の
    スペクトル半径 rho(M)、過渡的な増幅 max_k ||M^k||_2
を、(1) theta が一様な場合、(2) theta が区間の中だけ 1（端から w セルは 0）で、CCD をその区間だけに張る場合
（端の式は ccd_matrices の "extrapolate"）、(3) 端で theta を 2 セルかけて滑らかに落とす場合、で見る。
密度の跳びと動く界面を入れた Floquet の解析は、設計の 6 節の実験（A）で、ここでは行わない。

実行：PYTHONPATH=. python design/checks/180_blend_1d.py      （numpy。数十秒）
"""

import numpy as np

from basilisk_cupy.discretization.ccd import ccd_matrices


def step_matrix(n, C, theta_face, run=None):
    """n periodic cells, velocity > 0 (face i+1/2 takes its value from cell i). theta_face[i]: the blend on the face
    i+1/2. run = (a, b): CCD only on cells a..b-1 with extrapolation closures (None: periodic CCD on all cells)."""
    I = np.eye(n)
    S = lambda k: np.roll(I, -k, axis=0)              # (S(k) u)_i = u_{i+k}
    g = (S(1) - S(-1)) / 2.0
    low = I + (1.0 - C) / 2.0 * g
    D1, D2 = np.zeros((n, n)), np.zeros((n, n))
    if run is None:
        d1, d2 = ccd_matrices(n, 1.0, "periodic", "periodic")[:2]
        D1[:, :], D2[:, :] = d1, d2
    else:
        a, b = run
        d1, d2 = ccd_matrices(b - a, 1.0, "extrapolate", "extrapolate")[:2]
        D1[a:b, a:b], D2[a:b, a:b] = d1, d2
    high = I + (1.0 - C) / 2.0 * D1 + (1.0 - C) * (1.0 - 2.0 * C) / 12.0 * D2
    th = np.diag(np.asarray(theta_face, dtype=float))
    face = low + th @ (high - low)                    # row i: the value on the face i+1/2
    return I - C * (face - S(-1) @ face)


def radius(M):
    return float(max(abs(np.linalg.eigvals(M))))


def transient(M, steps):
    P, worst = np.eye(M.shape[0]), 1.0
    for _ in range(steps):
        P = M @ P
        worst = max(worst, float(np.linalg.norm(P, 2)))
    return worst


def profile(n, a, b, w, ramp=0):
    """theta on the faces: 1 on the faces whose two cells are in [a + w, b - w), 0 elsewhere; ramp: linear over
    `ramp` more faces on each side (inside the run)."""
    th = np.zeros(n)
    lo, hi = a + w, b - w
    for i in range(n):
        if lo <= i and i + 1 < hi:
            d = min(i - lo, hi - 2 - i)               # faces from the edge of the theta = 1 region
            th[i] = 1.0 if ramp == 0 else min(1.0, (d + 1.0) / (ramp + 1.0))
    return th


if __name__ == "__main__":
    n = 64
    print("(1) theta が一様（周期、N = %d）：スペクトル半径 - 1" % n)
    print("    C      " + "".join("theta=%-8g" % t for t in (0.0, 0.25, 0.5, 0.75, 1.0)))
    for C in (1 / 16, 1 / 4, 1 / 2):
        row = [radius(step_matrix(n, C, np.full(n, t))) - 1.0 for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
        print("    %-6g " % C + "".join("%-14.1e" % r for r in row))
        assert max(row) < 1e-9, (C, row)

    print("(2)(3) theta が区間 [8, 56) の中だけ（CCD は区間だけ、端の式は外挿）。rho - 1 と、過渡的な増幅 max_k ||M^k||_2")
    print("    C      端からの幅 w   theta の落とし方    rho - 1      max ||M^k||   （theta = 0 の現行：下の行）")
    a, b = 8, 56
    for C in (1 / 16, 1 / 4, 1 / 2):
        steps = int(4 * n / C)
        base = transient(step_matrix(n, C, np.zeros(n)), steps)
        for w in (0, 2):
            for ramp in (0, 2):
                M = step_matrix(n, C, profile(n, a, b, w, ramp), run=(a, b))
                print("    %-6g %-14d %-18s %-12.1e %.3f" % (C, w, "段" if ramp == 0 else "2 面で直線", radius(M) - 1.0, transient(M, steps)))
        print("    %-6g %-14s %-18s %-12.1e %.3f" % (C, "-", "theta = 0", radius(step_matrix(n, C, np.zeros(n))) - 1.0, base))
    print("ok")
