"""design/319 の 5 節の確認：主の候補（固定 MAC、T = I）での、時間積分の段の問題（陰的な粘性 + 発散 0 の拘束）。
小さい行列だけ（ソルバーは動かさない）。粘性と発散の行列は 319_mac_viscous.py のもの。

  段の問題（後退 Euler、幅 τ）  (M/τ + K) u' + D^T λ = M u/τ + F,   D u' = 0
  連成      ：そのまま解く
  分割・持ち越し ：u2 = (M/τ + K)^{-1}(M u/τ + F − g)、u3 = u2 + τ M^{-1} g、u' = Π u3、g' = D^T μ/τ
              （g は、前のステップの圧力の力。現行の方式の型）
  分割・0   ：同じで g = 0（圧力を持ち越さない）
  定常の Stokes  K u + D^T λ = F,  D u = 0

予測（実行の前に固定）
  (S1) 定常の不動点（箱、4 辺が粘着壁、上の行に滑らかな接線の力、一様密度、n = 8、ν τ/h² = 0.1・1・10）：
       連成と、分割・持ち越しの不動点は、定常の Stokes の解と丸めで一致する（相対 1e-8 以下。τ に依らない）。
       分割・0 の不動点は、ν τ/h² = 1 で、定常の解から相対 1e-4 以上ずれ、τ を 1/10 にすると 1/5〜1/15 になる。
       二層（下半分が重い相、密度比 1e3、粘度比 55）でも同じ。
  (S2) 段の問題の圧力の Schur 補行列 S = D (M/τ + K_L)^{-1} D^T（K_L は一様な粘度のラプラシアンの形）に対する
       前処理 P^{-1} = (1/τ)(D M^{-1} D^T)^{-1} + (μ/ρ)(セルの体積)^{-1}·ρ … の固有値（S P^{-1}、定数を除く）：
       周期・一様密度では全て 1（1e-8 以内）。壁の箱では、ν τ/h² = 0.1〜100 で、最小 0.2 以上・最大 1.3 以下。

実行：python design/checks/319_mac_time.py        （numpy。数秒）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_viscous", pathlib.Path(__file__).with_name("319_mac_viscous.py"))
_vs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vs)


def setup(n, periodic, layered):
    g = _vs.Grid(n, periodic)
    h = g.h
    if layered:
        rho = np.where(np.arange(n)[None, :] < n // 2, 1.0, 1e-3) * np.ones((n, 1))
        mu_c = np.where(np.arange(n)[None, :] < n // 2, 1.0, 1.0 / 55.0) * np.ones((n, 1))
        mu_n = {(i, j): (1.0 if j < n // 2 else (1.0 / 55.0 if j > n // 2 else 2.0 / 56.0)) for i in range(n + 1) for j in range(n + 1)}
    else:
        rho, mu_c = np.ones((n, n)), np.ones((n, n))
        mu_n = {(i, j): 1.0 for i in range(n + 1) for j in range(n + 1)}
    K, _, _ = _vs.stiffness(g, mu_c, mu_n)
    m = g.dual_mass(rho)
    D = g.div() * h * h                                        # volume-integrated divergence (so that D^T is the pressure force)
    return g, K, m, D, rho


def affine_fixed_point(step, size):
    """Fixed point of an affine map x -> A x + b, the map given as a function."""
    b = step(np.zeros(size))
    A = np.column_stack([step(e) - b for e in np.eye(size)])
    return np.linalg.solve(np.eye(size) - A, b)


def steady_table(n, layered, kappas=(0.1, 1.0, 10.0)):
    g, K, m, D, rho = setup(n, False, layered)
    nf, nc, h = g.nf, n * n, g.h
    F = np.zeros(nf)
    for (i, j), k in g.iu.items():
        if j == n - 1:
            x = i * h
            F[k] = 16.0 * x**2 * (1.0 - x) ** 2 * h * h
    pin = np.zeros(nc)
    pin[0] = 1.0

    def saddle(A, rhs):
        big = np.block([[A, D.T, np.zeros((nf, 1))], [D, np.zeros((nc, nc)), pin[:, None]], [np.zeros((1, nf)), pin[None, :], np.zeros((1, 1))]])
        sol = np.linalg.solve(big, np.concatenate([rhs, np.zeros(nc + 1)]))
        return sol[:nf], sol[nf:nf + nc]

    u_ref, _ = saddle(K, F)
    out = []
    nu = float((np.diag(K) / m).max() * h * h / 4.0)           # the scale of the largest kinematic viscosity
    for kappa in kappas:
        tau = kappa * h * h / nu
        A = np.diag(m) / tau + K
        Ainv = np.linalg.inv(A)

        def coupled(u):
            return saddle(A, m * u / tau + F)[0]

        def split(x, stored):
            u, gf = x[:nf], x[nf:]
            gg = gf if stored else np.zeros(nf)
            u3 = Ainv @ (m * u / tau + F - gg) + tau * gg / m
            up, lam = saddle(np.diag(m), m * u3)               # the M-orthogonal projection of u3
            return np.concatenate([up, D.T @ lam / tau])

        uc = affine_fixed_point(coupled, nf)
        us = affine_fixed_point(lambda x: split(x, True), 2 * nf)[:nf]
        u0 = affine_fixed_point(lambda x: split(x, False), 2 * nf)[:nf]
        ref = np.abs(u_ref).max()
        out.append((kappa, np.abs(uc - u_ref).max() / ref, np.abs(us - u_ref).max() / ref, np.abs(u0 - u_ref).max() / ref))
    return out


def schur_spectrum(n, periodic, kappa):
    """Eigenvalues of S P^-1 off the constants: S = D (M/tau + K_L)^-1 D^T, uniform density and viscosity (nu = 1)."""
    g, K, m, D, rho = setup(n, periodic, False)
    h = g.h
    KL = -g.laplacian() * h * h                                # the Laplacian form (mu V = h^2)
    tau = kappa * h * h
    S = D @ np.linalg.solve(np.diag(m) / tau + KL, D.T)
    Lp = D @ (D.T / m[:, None])                                # D M^-1 D^T
    nc = n * n
    Q = np.linalg.svd(np.ones((1, nc)))[2][1:].T               # an orthonormal basis of the zero-mean pressures
    Sq, Lq = Q.T @ S @ Q, Q.T @ Lp @ Q
    Pinv = np.linalg.inv(Lq) / tau + np.eye(nc - 1) / (h * h)  # (1/tau) (D M^-1 D^T)^-1 + nu / V
    ev = np.linalg.eigvals(Sq @ Pinv).real
    return float(ev.min()), float(ev.max())


if __name__ == "__main__":
    for layered in (False, True):
        print("(S1) 定常の不動点と、定常の Stokes の解の差（相対。箱、n = 8、%s）" % ("二層：密度比 1e3・粘度比 55" if layered else "一様"))
        tab = steady_table(8, layered)
        for kappa, a, b, c in tab:
            print("   ν τ/h² = %-5g 連成 %.1e   分割・持ち越し %.1e   分割・0 %.1e" % (kappa, a, b, c))
        print("   分割・0 の、τ を 1/10 にしたときの比：%.1f（ν τ/h² 1 → 0.1）、%.1f（10 → 1）" % (tab[1][3] / tab[0][3], tab[2][3] / tab[1][3]))
    print("(S2) 前処理つきの Schur 補行列の固有値の範囲（一様密度、n = 8）")
    for periodic in (True, False):
        r = [schur_spectrum(8, periodic, kappa) for kappa in (0.1, 1.0, 10.0, 100.0)]
        print("   %s ν τ/h² = 0.1・1・10・100：%s" % ("周期" if periodic else "壁  ", "  ".join("[%.3f, %.3f]" % x for x in r)))
    r = [min(schur_spectrum(nn, False, kappa)[0] for kappa in (0.1, 1.0, 10.0, 100.0, 1000.0)) for nn in (8, 12, 16)]
    print("   壁：格子への依存（実行の後に足した。ν τ/h² = 0.1〜1000 の最小の固有値）：n = 8・12・16 で %.3f・%.3f・%.3f" % tuple(r))
    print("ok（予測との照合は 5 節）")
