"""design/319 の 12 節（V-2、W4）：二層 Poiseuille の、固定 MAC・連成の段の 1 ステップの、定常の基底のまわりの線形化（x は Fourier のモード）。
監修の指摘（PR #361 の重要 2）を受けて作った。`319_mac_poiseuille.py`（8.1 節の模型）は、粘性を基底の質量で解き、力の加速度だけを
擾乱した密度で作る。設計した形（12.2 節：力 V F と粘性 K u を、同じ質量 m で、同じ連成の段に入れる）では、段の式は
    m (U − r)/Δt = K(μ) U − G p + V F,   D U = 0
で、質量の擾乱 δm は「基底の加速度 (U_b − r_b)/Δt」に掛かる。**定常に達した基底では、これは 0 である。**
この模型は、その形をそのまま線形化する。

状態     δf（界面のある行 j0 の体積率）、δu_j（行 j の x の面）、δv_j（y の面 j = 1..N−1）。重い相が下（行 < j0）、界面は行 j0 の中（下から off × h）。
1 ステップ（後退 Euler の連成の段。S1 の代わり）
  輸送   δf' = δf + Δt [(1 − f) δv_{j0} + f δv_{j0+1}]/h − Δt U_{j0} D⁻ δf            （D⁻：上流の差分）
         x の運動量：δP* = δP − Δt U D⁻ δP − Δt P_b D δu − Δt c [ρ^f_{j+1} Û_{j+1} δv_{j+1} − ρ^f_j Û_j δv_j]/h
                    （y の質量の流束の相：面 j ≤ j0 は重い相、j ≥ j0 + 1 は軽い相。運ぶ値 Û は両側の行の平均。c = cos(kh/2)）
         δr_u = (δP* − U_b δρ')/ρ_b、 δr_v = δv − Δt U^y D⁻ δv
  段     ρ_b (δU − δr_u)/Δt + α a_b δρ' = K_b(δU, δV) + δK[δf'] U_b − G δp,   D δU = 0
         α = 0：定常の基底（本来の形）。α = 1：立ち上がりの瞬間（基底の加速度 a_b = F/ρ_b。基底の速度 0 で使う：8.1 節の模型にあたる）
         δK：界面の下の節点（行 j0 − 1 と j0 の間）の粘度（調和 + 線分の割合）が、界面の位置で変わる分
基底     U_b：同じ離散の定常解（K_b U_b + F = 0、壁は粘着）

予測（実行の前に固定）
  (L1) 粘度比 1・密度比 1000・定常の基底（α = 0）：スペクトル半径 ≤ 1 + 1e-9（Δt N = 0.031・0.098・0.29・1、N = 32・64、off = 0.01・0.3、モード 1〜N/2）。
       理由：δK = 0 で、δf から運動量への帰還が、輸送（整合している）だけになる。
  (L2) 立ち上がりの瞬間（α = 1、基底の速度 0）・密度比 1000・N = 32・Δt N = 0.098：半径 > 1.005（8.1 節の模型の 1.026〜1.037 と同じ向き。
       離散が違う〔連成の後退 Euler〕ので、値は一致しない）。
  (L3) 粘度比 55・密度比 1000・定常の基底：**予測しない**（粘度の跳びの位置と基底のせん断の結合：物理の界面の不安定と同じ経路が入る）。
       1 時間あたりの成長率と、その Δt・N への依存を記録する。

実行：python design/checks/319_v2_linear_coupled.py          （予測つき）
      python design/checks/319_v2_linear_coupled.py --post   （結果の後に追加した走査と、8.1 節の模型との突き合わせ）
"""

import numpy as np


def base_and_ops(n, k, off, ratio, mu, F=1.0):
    h = 1.0 / n
    j0 = n // 2
    rho1, rho2 = 1.0, 1.0 / ratio
    f = np.where(np.arange(n) < j0, 1.0, 0.0)
    f[j0] = off
    rho = rho2 + (rho1 - rho2) * f                       # rows (x-face density)
    mu1, mu2 = mu
    muc = mu2 + (mu1 - mu2) * f                          # cells (for the normal stresses)
    mun = np.empty(n + 1)                                # nodes j = 0..n (between rows j-1 and j); harmonic, true share of the segment
    for j in range(n + 1):
        lo, hi = (j - 0.5) * h, (j + 0.5) * h            # the segment between the row centres
        yi = (j0 + off) * h
        th = float(np.clip((yi - lo) / h, 0.0, 1.0))     # the share of phase 1 (below the interface)
        mun[j] = 1.0 / (th / mu1 + (1 - th) / mu2)
    mun[0], mun[n] = mu1, mu2
    rhoy = np.empty(n + 1)
    rhoy[1:n] = 0.5 * (rho[:-1] + rho[1:])
    rhoy[0], rhoy[n] = rho[0], rho[-1]
    # base flow: d/dy(mun dU/dy) + F = 0, no slip
    A = np.zeros((n, n))
    for j in range(n):
        lo = mun[j] / h**2 * (2.0 if j == 0 else 1.0)
        hi = mun[j + 1] / h**2 * (2.0 if j == n - 1 else 1.0)
        A[j, j] = lo + hi
        if j > 0:
            A[j, j - 1] = -lo
        if j < n - 1:
            A[j, j + 1] = -hi
    U = np.linalg.solve(A, np.full(n, F))
    return dict(h=h, j0=j0, f=f, rho=rho, muc=muc, mun=mun, rhoy=rhoy, U=U, rho1=rho1, rho2=rho2, mu=mu, n=n, k=k, off=off, F=F)


def step_matrix(n, m, dtn, off=0.01, ratio=1000.0, mu=(1.0, 1.0 / 55.0), alpha=0.0, base_flow=True):
    k = 2.0 * np.pi * m
    b = base_and_ops(n, k, off, ratio, mu)
    h, j0, rho, muc, mun, rhoy = b["h"], b["j0"], b["rho"], b["muc"], b["mun"], b["rhoy"]
    U = b["U"] if base_flow else np.zeros(n)
    dt = dtn / n
    c = np.cos(k * h / 2.0)
    dx = 2j * np.sin(k * h / 2.0) / h                    # centred difference between staggered points
    dm = (1.0 - np.exp(-1j * k * h)) / h                 # upwind difference (U > 0)
    drho = b["rho1"] - b["rho2"]
    fb = b["f"][j0]
    nu_, nv_ = n, n - 1
    # unknown ordering of the stage: U (n), V faces 1..n-1 (n-1), p (n)
    iu = lambda j: j                                       # noqa: E731
    iv = lambda j: nu_ + (j - 1)                           # noqa: E731
    ip = lambda j: nu_ + nv_ + j                           # noqa: E731
    ns = nu_ + nv_ + n
    S = np.zeros((ns, ns), complex)                      # stage operator acting on (dU, dV, dp)
    # tau_xy at node j: mun_j [(u_j - u_{j-1})/h + dx v_j]; walls: u ghost = -u, v = 0
    def add_tauxy(row, coef, j):                         # add coef * tau_xy(node j) to the equation 'row'
        if j == 0:
            S[row, iu(0)] += coef * mun[0] * 2.0 / h
        elif j == n:
            S[row, iu(n - 1)] += -coef * mun[n] * 2.0 / h
        else:
            S[row, iu(j)] += coef * mun[j] / h
            S[row, iu(j - 1)] += -coef * mun[j] / h
            S[row, iv(j)] += coef * mun[j] * dx
    for j in range(n):                                   # x-momentum, row j
        r = iu(j)
        S[r, iu(j)] += rho[j] / dt
        S[r, iu(j)] += -(2.0 * muc[j] * dx * dx)         # -d/dx tau_xx,  tau_xx = 2 muc dx u
        add_tauxy(r, -1.0 / h, j + 1)
        add_tauxy(r, +1.0 / h, j)
        S[r, ip(j)] += dx
    for j in range(1, n):                                # y-momentum, face j (between rows j-1 and j)
        r = iv(j)
        S[r, iv(j)] += rhoy[j] / dt
        add_tauxy(r, -dx, j)                             # -d/dx tau_xy
        # -(tau_yy_j - tau_yy_{j-1})/h, tau_yy_j = 2 muc_j (v_{j+1} - v_j)/h
        for jj, sg in ((j, -1.0), (j - 1, +1.0)):
            for face, s2 in ((jj + 1, +1.0), (jj, -1.0)):
                if 1 <= face <= n - 1:
                    S[r, iv(face)] += sg * 2.0 * muc[jj] * s2 / h**2
        S[r, ip(j)] += 1.0 / h
        S[r, ip(j - 1)] += -1.0 / h
    for j in range(n):                                   # continuity, cell j
        r = ip(j)
        S[r, iu(j)] += dx
        if j + 1 <= n - 1:
            S[r, iv(j + 1)] += 1.0 / h
        if j >= 1:
            S[r, iv(j)] += -1.0 / h
    # the state: (df, du (n), dv (n-1))
    nstate = 1 + nu_ + nv_
    su = lambda j: 1 + j                                   # noqa: E731
    sv = lambda j: 1 + nu_ + (j - 1)                       # noqa: E731
    T = np.zeros((nstate, nstate), complex)              # transport: (df', dP*/..., dr_v) from the old state
    # df'
    T[0, 0] = 1.0 - dt * U[j0] * dm
    if j0 >= 1:
        T[0, sv(j0)] += dt * (1.0 - fb) / h
    if j0 + 1 <= n - 1:
        T[0, sv(j0 + 1)] += dt * fb / h
    # right-hand sides of the stage as linear maps of the old state
    Ru = np.zeros((nu_, nstate), complex)                # rho_b * dr_u / dt  (+ the terms proportional to df')
    Rv = np.zeros((nv_, nstate), complex)
    rhof = np.where(np.arange(n + 1) <= j0, b["rho1"], b["rho2"])     # the phase crossing the y-face j
    Uhat = np.zeros(n + 1)
    Uhat[1:n] = 0.5 * (U[:-1] + U[1:])
    Uy = Uhat.copy()                                     # the x-velocity at the y-faces (for the advection of dv)
    for j in range(n):
        # dP = rho_b du + U_b drho_x, drho_x = c drho df (row j0 only)
        P_du = rho[j]
        row = np.zeros(nstate, complex)
        row[su(j)] += P_du * (1.0 - dt * U[j] * dm) - dt * rho[j] * U[j] * dx * c     # dP - dt U D- dP - dt P_b D du (cell divergences averaged to the face: c)
        if j == j0:
            row[0] += U[j] * c * drho * (1.0 - dt * U[j] * dm)
        for face, sg in ((j + 1, -1.0), (j, +1.0)):
            if 1 <= face <= n - 1:
                row[sv(face)] += sg * dt * c * rhof[face] * Uhat[face] / h
        # dr_u = (dP* - U_b drho_x') / rho_b ; drho_x' = c drho df'
        if j == j0:
            row -= U[j] * c * drho * T[0, :]
        Ru[j, :] = row / dt                              # = rho_b dr_u / dt
        if j == j0 and alpha != 0.0:                     # the uncompensated force during the start-up: -alpha a_b drho_x', a_b = F / rho_b
            Ru[j, :] += -alpha * (b["F"] / rho[j]) * c * drho * T[0, :]
    for j in range(1, n):
        Rv[j - 1, sv(j)] = rhoy[j] * (1.0 - dt * Uy[j] * dm) / dt
    # dK[df'] U_b: the node j0 (between rows j0-1 and j0): d mun / d f = -mun^2 (1/mu1 - 1/mu2)  (the share th = 0.5 + off + df)
    if j0 >= 1 and 0.0 < 0.5 + off < 1.0:
        dmun = -mun[j0] ** 2 * (1.0 / mu[0] - 1.0 / mu[1])
        dtau = dmun * (U[j0] - U[j0 - 1]) / h            # per unit df (at the cell columns)
        Ru[j0, :] += -(1.0 / h) * (-1.0) * c * dtau * T[0, :] * 0.0 + (+1.0 / h) * (-1.0) * c * dtau * T[0, :] * (-1.0) * 0.0
        # x-momentum of row j: +(tau_{j+1} - tau_j)/h  ->  row j0 gets -dtau/h, row j0-1 gets +dtau/h (on the right-hand side)
        Ru[j0, :] += -(c * dtau / h) * T[0, :]
        Ru[j0 - 1, :] += +(c * dtau / h) * T[0, :]
        Rv[j0 - 1, :] += dx * dtau * T[0, :]             # y-momentum at the face j0: + d/dx tau_xy (df at the cell columns = the y-face columns)
    R = np.zeros((ns, nstate), complex)
    R[:nu_, :] = Ru
    R[nu_:nu_ + nv_, :] = Rv
    X = np.linalg.solve(S, R)                            # (dU, dV, dp) from the old state
    M = np.zeros((nstate, nstate), complex)
    M[0, :] = T[0, :]
    M[1:1 + nu_, :] = X[:nu_, :]
    M[1 + nu_:, :] = X[nu_:nu_ + nv_, :]
    return M


def worst(n, dtn, **kw):
    best = (0.0, 0)
    for m in sorted({1, 2, 3, 4, 6, 8, n // 4, n // 4 + n // 8, n // 2}):
        r = float(np.abs(np.linalg.eigvals(step_matrix(n, m, dtn, **kw))).max())
        best = max(best, (r, m))
    return best


def post():
    """結果の後に追加（予測は無い）：界面の位置と密度比の走査、8.1 節の模型との突き合わせ。"""
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("P", pathlib.Path(__file__).with_name("319_mac_poiseuille.py"))
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    dts = (0.031, 0.098, 0.29, 1.0)
    print("P1. 立ち上がりの瞬間（α = 1、基底の速度 0）、密度比 1000、N = 32：界面の位置 off の走査。半径（モード）〔1 時間あたり〕")
    for mu in ((1.0, 1.0 / 55.0), (1.0, 1.0)):
        for off in (1e-6, 1e-4, 1e-3, 1e-2):
            vals = [worst(32, d, off=off, mu=mu, alpha=1.0, base_flow=False) for d in dts]
            print("   粘度比 %-3g off %-6g " % (mu[0] / mu[1], off) + "  ".join("%.5f (%d)〔%.2f〕" % (v[0], v[1], np.log(v[0]) * 32 / d) for d, v in zip(dts, vals)))
    print("P2. 定常の基底（α = 0）、粘度比 55：密度比と off の走査。半径（モード）〔1 時間あたり〕")
    for n in (32, 64):
        for ratio in (100.0, 300.0, 1000.0):
            for off in (1e-6, 1e-3, 1e-2):
                vals = [worst(n, d, off=off, ratio=ratio) for d in dts]
                print("   N %-3d 密度比 %-5g off %-6g " % (n, ratio, off) + "  ".join("%.6f (%d)〔%+.3f〕" % (v[0], v[1], np.log(v[0]) * n / d) for d, v in zip(dts, vals)))
    print("P3. 8.1 節の模型との突き合わせ（N = 32、密度比 1000、界面が面の上／off = 1e-6、α = 1、基底の速度 0）：1 時間あたりの成長率")
    for dtn in (0.098, 0.0098, 0.00098):
        for m in (1, 2, 4, 8):
            f = 32 / dtn
            ro = np.log(float(np.abs(np.linalg.eigvals(P.mac_step_matrix(32, m, dtn))).max())) * f
            roi = np.log(float(np.abs(np.linalg.eigvals(P.mac_step_matrix(32, m, dtn, viscous=False))).max())) * f
            rn = np.log(float(np.abs(np.linalg.eigvals(step_matrix(32, m, dtn, off=1e-6, alpha=1.0, base_flow=False))).max())) * f
            rni = np.log(float(np.abs(np.linalg.eigvals(step_matrix(32, m, dtn, off=1e-6, alpha=1.0, base_flow=False, mu=(1e-8, 1e-8)))).max())) * f
            print("   Δt N = %-8g モード %d：8.1 節の模型 %.2f（粘性なし %.2f） | 連成の線形化 %.2f（粘性なし %.2f）" % (dtn, m, ro, roi, rn, rni))


if __name__ == "__main__":
    import sys
    if "--post" in sys.argv:
        post()
        sys.exit(0)
    dts = (0.031, 0.098, 0.29, 1.0)
    print("(L1) 粘度比 1・密度比 1000・定常の基底：スペクトル半径 − 1 の最大（モード）")
    top = 0.0
    for n in (32, 64):
        for off in (0.01, 0.3):
            vals = [worst(n, d, off=off, mu=(1.0, 1.0)) for d in dts]
            top = max(top, max(v[0] for v in vals))
            print("   N = %-3d off = %-4g " % (n, off) + "  ".join("Δt N = %g：%+.2e (%d)" % (d, v[0] - 1, v[1]) for d, v in zip(dts, vals)))
    print("   最大 − 1 = %.2e" % (top - 1))
    print("(L2) 立ち上がりの瞬間（α = 1、基底の速度 0）・密度比 1000：半径（モード）、1 時間あたりの成長率")
    for n in (32, 64):
        for mu in ((1.0, 1.0 / 55.0), (1.0, 1.0)):
            vals = [worst(n, d, off=0.01, mu=mu, alpha=1.0, base_flow=False) for d in dts]
            print("   N = %-3d 粘度比 %-3g " % (n, mu[0] / mu[1]) + "  ".join("Δt N = %g：%.5f (%d)〔%.2f〕" % (d, v[0], v[1], np.log(v[0]) * n / d) for d, v in zip(dts, vals)))
    print("(L3) 粘度比 55・密度比 1000・定常の基底：半径（モード）、1 時間あたりの成長率")
    for n in (32, 64, 128):
        for off in (0.01, 0.3):
            vals = [worst(n, d, off=off) for d in (0.0031,) + dts]
            print("   N = %-3d off = %-4g " % (n, off) + "  ".join("Δt N = %g：%.6f (%d)〔%+.3f〕" % (d, v[0], v[1], np.log(v[0]) * n / d) for d, v in zip((0.0031,) + dts, vals)))
    print("   密度比 1・粘度比 55（定常の基底）：")
    for n in (32, 64):
        vals = [worst(n, d, off=0.01, ratio=1.0) for d in dts]
        print("   N = %-3d " % n + "  ".join("Δt N = %g：%.6f (%d)〔%+.3f〕" % (d, v[0], v[1], np.log(v[0]) * n / d) for d, v in zip(dts, vals)))
