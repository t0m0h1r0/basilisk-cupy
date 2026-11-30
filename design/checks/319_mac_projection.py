"""design/319 の 1 節の確認：固定の MAC 格子で、面の法線の速度だけを状態にした射影の、代数の性質。
小さい行列（n × n、n = 6・8）を密に作って、等式を数値で確かめる。ソルバーは動かさない。

  面の速度の空間の計量  M = diag(m_F)   （m_F：面のまわりの固定の双対の制御体積の質量。ここでは乱数〔密度比 1000 まで〕）
  圧力の空間の計量      W = diag(V_i)
  発散                  (D0 u)_i = (1 / V_i) sum_F s_iF S_F u_F     （壁の面は未知数に入れない：法線の速度 0）
  圧力による加速度      G_A = -M^-1 D0^T W
  射影                  P = I - M^-1 D0^T (D0 M^-1 D0^T)^+ D0

確かめる等式：随伴性、D0 P = 0、P^2 = P、P^T M = M P、エネルギーの非増加、圧力の仕事、総運動量（周期）、
射影用の計量が質量と違う場合の総運動量、時間幅に依らないこと。対照：セル中心の近似射影（一様密度・周期）の非冪等性。

実行：python design/checks/319_mac_projection.py        （numpy。数秒）
"""

import numpy as np


def mac(n, periodic, rng, ratio=1000.0):
    """Faces: x-faces (i, j) between cells (i-1, j) and (i, j); y-faces likewise. Returns D0 (cells x faces), the
    face masses, the indices of the x-faces among the unknowns, h."""
    h = 1.0 / n
    xf = [(i, j) for i in (range(n) if periodic else range(1, n)) for j in range(n)]
    yf = [(i, j) for i in range(n) for j in (range(n) if periodic else range(1, n))]
    nf = len(xf) + len(yf)
    D = np.zeros((n * n, nf))
    cell = lambda i, j: (i % n) * n + (j % n)  # noqa: E731
    for k, (i, j) in enumerate(xf):               # x-face i: outflow of cell i-1, inflow of cell i
        D[cell(i - 1, j), k] += 1.0 / h
        D[cell(i, j), k] -= 1.0 / h
    for k, (i, j) in enumerate(yf):
        D[cell(i, j - 1), len(xf) + k] += 1.0 / h
        D[cell(i, j), len(xf) + k] -= 1.0 / h
    # cell densities 1 or 1 / ratio in a random pattern; the face mass is the mean of the two cells' masses
    rho = np.where(rng.random((n, n)) < 0.5, 1.0, 1.0 / ratio)
    m = np.empty(nf)
    for k, (i, j) in enumerate(xf):
        m[k] = 0.5 * (rho[(i - 1) % n, j] + rho[i % n, j]) * h * h
    for k, (i, j) in enumerate(yf):
        m[len(xf) + k] = 0.5 * (rho[i, (j - 1) % n] + rho[i, j % n]) * h * h
    return D, m, len(xf), h, rho


def projector(D, m):
    Minv = 1.0 / m
    S = (D * Minv) @ D.T                           # D0 M^-1 D0^T (singular: the constants)
    return np.eye(len(m)) - (Minv[:, None] * D.T) @ np.linalg.pinv(S, rcond=1e-12) @ D


def check(n, periodic, seed):
    rng = np.random.default_rng(seed)
    D, m, nx, h, rho = mac(n, periodic, rng)
    nf, nc = len(m), n * n
    W = np.full(nc, h * h)
    GA = -(1.0 / m)[:, None] * D.T * W             # -M^-1 D0^T W
    P = projector(D, m)
    u, p = rng.standard_normal(nf), rng.standard_normal(nc)
    out = {}
    out["随伴性 <u, G_A p>_M + <D0 u, p>_W"] = abs(u @ (m * (GA @ p)) + (D @ u) @ (W * p))
    out["D0 P"] = np.abs(D @ P).max() * h
    out["P^2 - P"] = np.abs(P @ P - P).max()
    out["P^T M - M P"] = np.abs(P.T * m - m[:, None] * P).max() / m.max()
    ev = np.linalg.eigvalsh((np.sqrt(m)[:, None] * P / np.sqrt(m)) + (np.sqrt(m)[:, None] * P / np.sqrt(m)).T) / 2.0
    out["M^(1/2) P M^(-1/2) の固有値（0 か 1 からのずれ）"] = float(np.minimum(np.abs(ev), np.abs(ev - 1.0)).max())
    v = P @ u
    out["エネルギー ||P u||_M^2 - ||u||_M^2（負か 0）"] = float(v @ (m * v) - u @ (m * u))
    out["圧力の仕事 <P u, G_A p>_M"] = abs(v @ (m * (GA @ p)))
    # the pressure step in terms of a time width tau: u1 = u - tau G_A dp, L dp = D0 u / tau: independent of tau
    L = D @ GA
    res = []
    for tau in (1.0, 1e-3):
        dp = np.linalg.lstsq(L, D @ u / tau, rcond=None)[0]
        res.append(u - tau * (GA @ dp))
    out["時間幅 tau への依存（tau = 1 と 1e-3 の差）"] = np.abs(res[0] - res[1]).max()
    out["同、P u との差"] = np.abs(res[0] - v).max()
    if periodic:
        # the total momentum of the x-faces: the pressure step changes it by -tau sum_F m_F (G p)_F
        dp = np.linalg.lstsq(L, D @ u, rcond=None)[0]
        out["総運動量（x）の変化、射影の計量 = 質量"] = abs((m * (GA @ dp))[:nx].sum()) / np.abs(m * u)[:nx].sum()
        # a projection whose metric is NOT the mass: the harmonic mean of the two cells' densities (GFM-like)
        mh = np.empty(nf)
        xf = [(i, j) for i in range(n) for j in range(n)]
        for k, (i, j) in enumerate(xf):
            a, b = rho[(i - 1) % n, j], rho[i % n, j]
            mh[k] = 2.0 * a * b / (a + b) * h * h
        for k, (i, j) in enumerate(xf):
            a, b = rho[i, (j - 1) % n], rho[i, j % n]
            mh[nx + k] = 2.0 * a * b / (a + b) * h * h
        GH = -(1.0 / mh)[:, None] * D.T * W
        dph = np.linalg.lstsq(D @ GH, D @ u, rcond=None)[0]
        out["総運動量（x）の変化、射影の計量 ≠ 質量（調和平均）"] = abs((m * (GH @ dph))[:nx].sum()) / np.abs(m * u)[:nx].sum()

        # the exact condition (the audit's counter-example): with the metric m' = m / r, the sum over the x-faces is
        # sum_F r_F S_F (p_L - p_R): zero for every p iff r is constant along every x-line (it may differ line by line)
        def change(r):
            mp = m / r
            Gp = -(1.0 / mp)[:, None] * D.T * W
            dq = np.linalg.lstsq(D @ Gp, D @ u, rcond=None)[0]
            dmom = m * (Gp @ dq)
            return max(abs(dmom[:nx].sum()) / np.abs(m * u)[:nx].sum(), abs(dmom[nx:].sum()) / np.abs(m * u)[nx:].sum())
        jj = np.array([j for i in range(n) for j in range(n)])     # the x-faces' j, the y-faces' i (same ordering)
        ii = np.array([i for i in range(n) for j in range(n)])
        rj, ri = 10.0 ** rng.uniform(-0.1, 1.0, n), 10.0 ** rng.uniform(-0.1, 1.0, n)
        out["総運動量の変化、計量 = 質量の定数倍（3 m）"] = change(np.full(nf, 1.0 / 3.0))
        out["総運動量の変化、比が格子の線ごとに一定（線ごとに違う）"] = change(np.concatenate([rj[jj], ri[ii]]))
        out["総運動量の変化、比が任意 ≠（反例）"] = change(10.0 ** rng.uniform(-0.1, 1.0, nf))
    return out


def collocated(n):
    """The cell-centred approximate projection, uniform density, periodic: u_c <- u_c - C G L^+ D I u_c."""
    h = 1.0 / n
    rng = np.random.default_rng(0)
    D, m, nx, h, _ = mac(n, True, rng, ratio=1.0)
    nc = n * n
    G = -D.T                                       # (p_R - p_L) / h on the faces (uniform density, V = h^2)
    cell = lambda i, j: (i % n) * n + (j % n)      # noqa: E731
    I = np.zeros((2 * nx, 2 * nc))                 # cells -> faces (mean of the two cells)
    C = np.zeros((2 * nc, 2 * nx))                 # faces -> cells (mean of the cell's two faces)
    for i in range(n):
        for j in range(n):
            k = i * n + j
            I[k, cell(i - 1, j)] = I[k, cell(i, j)] = 0.5
            I[nx + k, nc + cell(i, j - 1)] = I[nx + k, nc + cell(i, j)] = 0.5
            C[cell(i, j), k] = C[cell(i, j), ((i + 1) % n) * n + j] = 0.5
            C[nc + cell(i, j), nx + k] = C[nc + cell(i, j), nx + i * n + (j + 1) % n] = 0.5
    Pc = np.eye(2 * nc) - C @ G @ np.linalg.pinv(D @ G, rcond=1e-12) @ D @ I
    lam = np.linalg.eigvals(Pc)
    return float(np.abs(Pc @ Pc - Pc).max()), float(np.abs(lam * (1 - lam)).max()), float(np.abs(D @ I @ Pc).max() * h)


if __name__ == "__main__":
    worst = {}
    for n in (6, 8):
        for periodic in (True, False):
            for seed in range(4):
                for k, v in check(n, periodic, seed).items():
                    worst[k] = max(worst.get(k, -np.inf), v) if "エネルギー" not in k else max(worst.get(k, -np.inf), v)
    print("固定 MAC の射影（n = 6・8、周期と壁、密度比 1000 の乱数の配置 4 通り）：最悪の値")
    for k, v in worst.items():
        print("   %-52s %.2e" % (k, v))
    tol = 1e-9
    for k, v in worst.items():
        if "任意" in k:
            assert v > 1e-3, k                      # an arbitrary ratio does not conserve
        elif "≠" in k:
            assert v > 1e-3, k                      # the metric of the projection must be the mass
        elif "エネルギー" in k:
            assert v <= 1e-12, k
        else:
            assert v < tol, (k, v)
    a, b, c = collocated(8)
    print("対照：セル中心の近似射影（一様密度・周期・n = 8）： max|P_c^2 - P_c| = %.3f、固有値の max|λ(1 - λ)| = %.3f、"
          "射影の後のセルの速度の発散（面に補間して）h × %.3f / h" % (a, b, c))
    assert b > 0.2
    print("ok")
