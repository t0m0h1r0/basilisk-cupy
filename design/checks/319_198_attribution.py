"""design/319 の 8.1 節の続き（#367 の 14、ユーザーの指示その 17 の 3）：#198（二層 Poiseuille、界面が格子の面の上）の増幅が、
試作（V-2）で出なかったことの帰属を、同じ線形の模型の族の 2 × 2 で分けられるかの検討。小さい行列だけ（ソルバーは動かさない）。

2 × 2（どれも、`design/198` と同じ省略：基底の流れによる擾乱の移流なし、粘性の係数の擾乱なし、VOF の上流の切り替えなし。
        N 行、x は Fourier のモード、界面は行 j0 − 1 と j0 の間の面、密度比 1000、粘度比 55、後退 Euler）
                              力を、段の外に（加速度 F/ρ を、擾乱した密度で、粘性とは別に足す）      力を、段の中に（力・圧力・粘性を、同じ質量で、同じ段に）
  セル中心 + 近似射影        A：`198_linear_mode.step_matrix`（既にある）                            **B：この台本（新しい）**
  固定 MAC + 厳密な射影      C：`319_mac_poiseuille.mac_step_matrix`（既にある）                     D：この台本（同じ省略の下では、δf が運動量に入らない）

B の作り（D の定義。ライブラリの連成の反復は収束しなかった〔16.7 節〕ので、測った方式ではない。centered.h の 1 ステップを、
          「粘性の段が、その段の最後の加速度 g'（力 + 圧力）を使う」形の不動点として書いたもの）
    ρ' (u' − u)/Δt = L u' + ρ' g',   g' = C(a_f − α_f G p),   a_f = F/ρ'_f,   u_f = I(u' − Δt g') + Δt (a_f − α_f G p),   D u_f = 0
  定常の基底（L u_b + ρ0 g_b = 0、g_b = F/ρ0、p_b = 0）のまわりの線形化：
    ρ0 (δu' − δu)/Δt = L δu' + δρ_c g_b + ρ0 δg',   δg' = C(δa_f − α G δp),   δa_f = −F δρ_f/ρ0²
  **セルの密度の擾乱 δρ_c と、面の密度の擾乱 δρ_f = cos(kh/2) δρ_c が違う**ので、δρ_c g_b + ρ0 C δa_f = (F δρ_c/ρ0) sin²(kh/2) が残る
  （固定 MAC の D では、力は V F で、質量の擾乱は「基底の加速度 = 0」に掛かるだけ：残らない）。
B'：B で、セルの力の加速度を、面の平均 C(F/ρ_f) ではなく、セルの密度 F/ρ_c で作る（`198_linear_mode` の cell_force と同じ診断。
    運動量の式でも、面の速度でも、δf の項が消える）。

期待（**実行の前に、このコミットに固定して push する**。値は、x のモード m ∈ {1, 2, 3, 4, 6, 8, 12, 16} の最大、N = 32、Δt N = 0.5・0.29・0.1・0.02）
  (A0) 道具：A は 19.1・10.8・3.88・1.19、C は 3.85・1.62・1.027・1.0007 を再現する（既にある記録。相対 1 %）
  (A1) **B の最大の半径は、Δt N = 0.5 で 1.05 を超え、A の値の 1/2 以下**（残る感度 sin²(kh/2) は、長波で 0、短波で 1 に近い。
       最も不安定なモードは m ≥ 6）。m = 1 の半径は 1.01 以下
  (A2) B' は、4 つの Δt とも 1 + 1e-6 以下
  (A3) D は、4 つの Δt とも 1 + 1e-9 以下
読み（**値を見る前に固定**）
  (A1)・(A2)・(A3) の全てが当たり → 「模型の中では、分けられる：力を段の中に置くことは、固定 MAC では帰還を消すが、セル中心 + 近似射影では、
      面とセルの平均の不整合の分（sin²(kh/2)）が残る。増幅が消えるのは、両方がそろったとき（D）と、セルの力をセルの密度で作ったとき（B'）」
  B が 4 つの Δt とも 1 + 1e-6 以下 → 「模型の中では、力の置き方だけで決まる：固定 MAC は、#198 には要らない」（(A1) は外れ）
  **それ以外 → 「分けられない」**（値と、外れた行を書く）
  どの場合も、ソルバーについての帰属は「未確認」のまま（模型の省略：基底の移流・粘性の係数の擾乱・上流の切り替え。B は測った方式ではない）。

結果（期待のコミット 6d5308f の後）：(A0)・(A2)・(A3) は当たり、**(A1) は外れ**（B は 303・102・12.1・1.11 で、A より大きい。m = 1 は 3.15）。
  固定した読みは「分けられない」。結果の後の点検：B は、F = 0 でも、密度比 1 でも、半径 1（増幅は、力と密度の跳びがあるときだけ）。
  読みは design/319 の 8.1a 節。

実行：python design/checks/319_198_attribution.py        （numpy。約 2 分）
"""

import importlib.util
import pathlib

import numpy as np


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


OLD = _load("lin198", "198_linear_mode.py")
MAC = _load("macp", "319_mac_poiseuille.py")
MODES = lambda n: sorted({1, 2, 3, 4, 6, 8, n // 4 + n // 8, n // 2})
DTS = (0.5, 0.29, 0.1, 0.02)


def _base(n, m, dtn, ratio, mu, F):
    h, dt, k = 1.0 / n, dtn / n, 2.0 * np.pi * m
    cx, dx = np.cos(k * h / 2.0), 2j * np.sin(k * h / 2.0) / h
    rho1, rho2 = 1.0, 1.0 / ratio
    j0 = n // 2
    f0 = np.where(np.arange(n) < j0, 1.0, 0.0)
    rho0 = rho2 + (rho1 - rho2) * f0
    mu0 = mu[1] + (mu[0] - mu[1]) * f0
    fy = np.empty(n + 1)
    fy[1:n] = 0.5 * (f0[:-1] + f0[1:])
    fy[0], fy[n] = f0[0], f0[-1]
    rhoy = rho2 + (rho1 - rho2) * fy
    muy = mu[1] + (mu[0] - mu[1]) * fy
    return dict(h=h, dt=dt, cx=cx, dx=dx, drho=rho1 - rho2, j0=j0, rho0=rho0, mu0=mu0, rhoy=rhoy, muy=muy, k2=-(dx * dx).real)


def cc_coupled(n, m, dtn, ratio=1000.0, mu=(1.0, 1.0 / 55.0), F=1.0, cell_force=False):
    """B (and B' with cell_force): the cell-centred approximate projection with the force inside the stage."""
    b = _base(n, m, dtn, ratio, mu, F)
    h, dt, cx, dx, drho, j0, rho0, mu0, muy = (b[q] for q in ("h", "dt", "cx", "dx", "drho", "j0", "rho0", "mu0", "muy"))
    ax, ay = 1.0 / rho0, 1.0 / b["rhoy"]
    V = np.zeros((n, n), dtype=complex)                       # rho0/dt - L  (cells; no-slip walls: ghost = -u)
    for j in range(n):
        lo, hi = muy[j] / h**2, muy[j + 1] / h**2
        V[j, j] = rho0[j] / dt + mu0[j] * b["k2"] + lo + hi
        if j > 0:
            V[j, j - 1] -= lo
        else:
            V[j, j] += lo
        if j < n - 1:
            V[j, j + 1] -= hi
        else:
            V[j, j] += hi
    Gy = np.zeros((n + 1, n), dtype=complex)                   # gyf = Gy p on the y-faces (0 on the walls)
    for j in range(1, n):
        Gy[j, j], Gy[j, j - 1] = -ay[j] / h, ay[j] / h
    Avg = np.zeros((n, n + 1))                                 # y-faces -> cells
    Iy = np.zeros((n + 1, n))                                  # cells -> y-faces (0 on the walls)
    for j in range(n):
        Avg[j, j] = Avg[j, j + 1] = 0.5
    for j in range(1, n):
        Iy[j, j - 1] = Iy[j, j] = 0.5
    Dy = np.zeros((n, n + 1))
    for j in range(n):
        Dy[j, j], Dy[j, j + 1] = -1.0 / h, 1.0 / h
    s2 = 1.0 - cx * cx
    Z = np.zeros((n, n), dtype=complex)
    # unknowns [u' (n), v' (n), p (n)]
    Sys = np.block([[V, Z, cx * dx * np.eye(n)],
                    [Z, V, -np.diag(rho0) @ Avg @ Gy],
                    [dx * cx * np.eye(n), Dy @ Iy, -dt * s2 * dx * dx * np.diag(ax) + dt * Dy @ (np.eye(n + 1) - Iy @ Avg) @ Gy]])
    Sinv = np.linalg.inv(Sys)
    size = 3 * n + 1                                           # [df, u, v, vI]

    def step(s):
        df, u, v, vI = s[:n].copy(), s[n:2 * n], s[2 * n:3 * n], s[3 * n]
        df[j0] += dt * vI / h
        df[j0 - 1] -= dt * vI / h
        drc = drho * df
        da = -F * cx * drc / rho0**2                           # x-face force acceleration (perturbation)
        if cell_force:                                         # the cells' force acceleration from the cells' density: no df term anywhere
            ru = rho0 * u / dt
            rd = np.zeros(n, dtype=complex)
        else:
            ru = rho0 * u / dt + (F * drc / rho0) * s2         # drho_c g_b + rho0 C da
            rd = -dt * s2 * dx * da                            # the face velocity keeps dt (1 - cx^2) da
        x = Sinv @ np.concatenate([ru, rho0 * v / dt, rd])
        u1, v1, p = x[:n], x[n:2 * n], x[2 * n:]
        gyf = Gy @ p
        ufy = Iy @ (v1 - dt * (Avg @ gyf)) + dt * gyf
        return np.concatenate([df, u1, v1, [ufy[j0]]])

    M = np.zeros((size, size), dtype=complex)
    for i in range(size):
        e = np.zeros(size, dtype=complex)
        e[i] = 1.0
        M[:, i] = step(e)
    return M


def mac_coupled(n, m, dtn, ratio=1000.0, mu=(1.0, 1.0 / 55.0), F=1.0):
    """D: the fixed MAC, the force (V F), the pressure and the viscosity in one stage with the same mass. Within the model's
    omissions the perturbation of the volume fraction does not enter the momentum (the mass perturbation multiplies the base
    acceleration, which is 0 in the steady base)."""
    b = _base(n, m, dtn, ratio, mu, F)
    h, dt, dx, j0, rho0, mu0, muy, rhoy = (b[q] for q in ("h", "dt", "dx", "j0", "rho0", "mu0", "muy", "rhoy"))
    Vu = np.zeros((n, n), dtype=complex)
    for j in range(n):
        lo, hi = muy[j] / h**2, muy[j + 1] / h**2
        Vu[j, j] = rho0[j] / dt + mu0[j] * b["k2"] + lo + hi
        if j > 0:
            Vu[j, j - 1] -= lo
        else:
            Vu[j, j] += lo
        if j < n - 1:
            Vu[j, j + 1] -= hi
        else:
            Vu[j, j] += hi
    Vv = np.zeros((n - 1, n - 1), dtype=complex)
    Gp = np.zeros((n - 1, n), dtype=complex)                   # (p_j - p_{j-1}) / h on the faces 1 .. n-1
    Dv = np.zeros((n, n - 1), dtype=complex)                   # d v / dy on the rows
    for a_ in range(n - 1):
        j = a_ + 1
        lo, hi = mu0[j - 1] / h**2, mu0[j] / h**2
        Vv[a_, a_] = rhoy[j] / dt + muy[j] * b["k2"] + lo + hi
        if a_ > 0:
            Vv[a_, a_ - 1] -= lo
        if a_ < n - 2:
            Vv[a_, a_ + 1] -= hi
        Gp[a_, j], Gp[a_, j - 1] = 1.0 / h, -1.0 / h
        Dv[j - 1, a_] += 1.0 / h
        Dv[j, a_] -= 1.0 / h
    Sys = np.block([[Vu, np.zeros((n, n - 1)), dx * np.eye(n)],
                    [np.zeros((n - 1, n)), Vv, Gp],
                    [dx * np.eye(n), Dv, np.zeros((n, n))]])
    Sinv = np.linalg.inv(Sys)                                  # k != 0: the pressure has no free constant
    size = n + n + (n - 1)

    def step(s):
        df, u, v = s[:n].copy(), s[n:2 * n], s[2 * n:]
        df[j0] += dt * v[j0 - 1] / h                           # face j0 is v[j0 - 1] in the 1 .. n-1 numbering
        df[j0 - 1] -= dt * v[j0 - 1] / h
        x = Sinv @ np.concatenate([rho0 * u / dt, rhoy[1:n] * v / dt, np.zeros(n)])
        return np.concatenate([df, x[:n], x[n:2 * n - 1]])

    M = np.zeros((size, size), dtype=complex)
    for i in range(size):
        e = np.zeros(size, dtype=complex)
        e[i] = 1.0
        M[:, i] = step(e)
    return M


def worst(fun, n, dtn, **kw):
    r = [(float(max(abs(np.linalg.eigvals(fun(n, m, dtn, **kw))))), m) for m in MODES(n)]
    return max(r)


def tool_check(n=32):
    a = [OLD.worst(n, d)[0] for d in DTS]
    c = [MAC.worst(n, d)[0] for d in DTS]
    return a, c


if __name__ == "__main__":
    import sys
    n = 32
    a, c = tool_check(n)
    print("A（セル中心 + 近似射影、段の外）  " + "  ".join("%.4g" % v for v in a))
    print("C（固定 MAC、段の外）             " + "  ".join("%.6g" % v for v in c))
    ok0 = all(abs(x / y - 1) < 0.01 for x, y in zip(a, (19.1, 10.8, 3.88, 1.19))) and all(abs(x / y - 1) < 0.01 for x, y in zip(c, (3.85, 1.62, 1.027, 1.0007)))
    print("(A0) %s" % ("当たり" if ok0 else "外れ"))
    if "--tool" in sys.argv:
        sys.exit(0)
    B = [worst(cc_coupled, n, d) for d in DTS]
    B1 = [float(max(abs(np.linalg.eigvals(cc_coupled(n, 1, d))))) for d in DTS]
    Bp = [worst(cc_coupled, n, d, cell_force=True) for d in DTS]
    D = [worst(mac_coupled, n, d) for d in DTS]
    print("B（セル中心 + 近似射影、段の中）  " + "  ".join("%.6g (m = %d)" % v for v in B) + "   m = 1：" + "  ".join("%.6g" % v for v in B1))
    print("B'（B + セルの力をセルの密度で） " + "  ".join("%.9g (m = %d)" % v for v in Bp))
    print("D（固定 MAC、段の中）             " + "  ".join("%.12g (m = %d)" % v for v in D))
    a1 = B[0][0] > 1.05 and B[0][0] <= 0.5 * a[0] and B[0][1] >= 6 and B1[0] <= 1.01
    a2 = all(v[0] <= 1 + 1e-6 for v in Bp)
    a3 = all(v[0] <= 1 + 1e-9 for v in D)
    print("(A1) %s   (A2) %s   (A3) %s" % tuple("当たり" if q else "外れ" for q in (a1, a2, a3)))
    if a1 and a2 and a3:
        print("読み：模型の中では、分けられる（両方がそろったとき〔D〕と、B' で、増幅が消える）")
    elif all(v[0] <= 1 + 1e-6 for v in B):
        print("読み：模型の中では、力の置き方だけで決まる")
    else:
        print("読み：分けられない")
