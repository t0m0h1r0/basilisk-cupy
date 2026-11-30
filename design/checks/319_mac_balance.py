"""design/319 の 4 節の確認：固定 MAC（候補 1）での、界面の力と圧力の釣り合い。箱（4 辺が壁）、小さい行列だけ。

力は、双対の制御体積に働く力 F_F（面ごと）。射影の後に残る加速度 a = P M^{-1} F を見る（0 なら、圧力と厳密に釣り合う）。

  (B1) 勾配の形の力 F_F = S_F (q_L − q_R)（q はセルの量）は、どんな q・どんな質量（密度比 1e3 の乱数）でも a = 0。
       表面張力（CSF の形）F_F = σ κ_F S_F (f_R − f_L)：κ が一定なら勾配の形で a = 0。面ごとの κ_F に相対 ε の乱れを入れると、a は ε に比例。
  (B2) 斜めの平面の界面（法線が角度 θ、重力は界面に垂直、下が重い相、密度比 1e3）の静水圧。体積率は平面の厳密な面積。
       素の形   F_F = m_F g_n（双対の制御体積の重さ）
       跳びの形 F_F = −S_F [ (ρ Φ)_R − (ρ Φ)_L ] + S_F Φ_Γ (ρ_R − ρ_L)、Φ = −g·x（セルの中心）、Φ_Γ = 界面の上の値（厳密な定数）
       予測（実行の前に固定）：跳びの形は、どの角度でも a = 0（丸め）。素の形は、0°・90° と 45° で a = 0、
       その他の角度（15°・30°・37°）では a が g の 1e-2 以上で、格子を細かくしても 0 に近づかない（N = 16 → 64 で半分以下にならない）。
       （最初の実行は N = 16・32・64 で、予測どおりだった。密な最小二乗が遅い（数分）ので、解き方を替え、N = 16・32・48 にした。値は同じ）

  (B3) 主の候補で T が恒等でない場合（M 節。周期、T の係数は乱数、行の和 1）：圧力の力は T^T D_0^T W p。
       予測（実行の前に固定）：勾配の形の力を、同じ T^T を通して入れる（F = T^T F_0）と a = 0（丸め）。
       T^T を通さずに入れる（F = F_0）と、a が力の加速度の 1e-3 以上残る。

実行：python design/checks/319_mac_balance.py        （numpy。数秒）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_primary", pathlib.Path(__file__).with_name("319_mac_primary.py"))
_pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pr)


def box(n):
    """Unknown faces of an n x n box with walls: index maps and the divergence (per unit volume)."""
    h = 1.0 / n
    iu = {(i, j): k for k, (i, j) in enumerate((i, j) for i in range(1, n) for j in range(n))}
    iv = {(i, j): k + len(iu) for k, (i, j) in enumerate((i, j) for i in range(n) for j in range(1, n))}
    nf = len(iu) + len(iv)
    D = np.zeros((n * n, nf))
    for (i, j), k in iu.items():                               # x-face between cells (i - 1, j) and (i, j)
        D[(i - 1) * n + j, k] += 1 / h
        D[i * n + j, k] -= 1 / h
    for (i, j), k in iv.items():
        D[i * n + j - 1, k] += 1 / h
        D[i * n + j, k] -= 1 / h
    return h, iu, iv, nf, D


def face_fields(n, iu, iv, nf, cell):
    """For a cell field: (left/below value, right/above value) on every unknown face."""
    lo, hi = np.zeros(nf), np.zeros(nf)
    for (i, j), k in iu.items():
        lo[k], hi[k] = cell[i - 1, j], cell[i, j]
    for (i, j), k in iv.items():
        lo[k], hi[k] = cell[i, j - 1], cell[i, j]
    return lo, hi


def residual(D, m, F):
    """a = P M^-1 F (the pressure is fixed in one cell: the constant is the only null vector)."""
    S = (D / m) @ D.T
    S[0, :] = 0.0
    S[0, 0] = 1.0
    rhs = D @ (F / m)
    rhs[0] = 0.0
    lam = np.linalg.solve(S, rhs)
    return F / m - (D.T @ lam) / m


def plane_fraction(n, theta, d):
    """Exact area fractions of the half plane n.x < d in each cell (n = (sin theta, cos theta)); clipping of the square."""
    h = 1.0 / n
    nx, ny = np.sin(theta), np.cos(theta)
    f = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            poly = [(i * h, j * h), ((i + 1) * h, j * h), ((i + 1) * h, (j + 1) * h), (i * h, (j + 1) * h)]
            out = []
            for a, b in zip(poly, poly[1:] + poly[:1]):
                sa, sb = nx * a[0] + ny * a[1] - d, nx * b[0] + ny * b[1] - d
                if sa <= 0:
                    out.append(a)
                if sa * sb < 0:
                    t = sa / (sa - sb)
                    out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            area = 0.0
            for a, b in zip(out, out[1:] + out[:1]) if len(out) > 2 else []:
                area += a[0] * b[1] - a[1] * b[0]
            f[i, j] = 0.5 * abs(area) / (h * h)
    return f


def gravity(n, theta, ratio=1e3, g=1.0, d=None):
    h, iu, iv, nf, D = box(n)
    nx, ny = np.sin(theta), np.cos(theta)
    d = 0.5 * (nx + ny) + 0.013 if d is None else d            # through the box, off the centre
    f = plane_fraction(n, theta, d)
    rho = 1.0 / ratio + (1.0 - 1.0 / ratio) * f
    lo, hi = face_fields(n, iu, iv, nf, rho)
    m = 0.5 * (lo + hi) * h * h
    gn = np.concatenate([np.full(len(iu), -g * nx), np.full(len(iv), -g * ny)])   # gravity -g n on the faces' normals
    xc = (np.arange(n) + 0.5) * h
    Phi = g * (nx * xc[:, None] + ny * xc[None, :])            # Phi = -g.x with g = -g n
    plo, phi_ = face_fields(n, iu, iv, nf, rho * Phi)
    S = h
    plain = m * gn
    jump = -S * (phi_ - plo) + S * (g * d) * (hi - lo)
    return (np.abs(residual(D, m, plain)).max() / g, np.abs(residual(D, m, jump)).max() / g)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 12
    h, iu, iv, nf, D = box(n)
    rho = np.where(rng.random((n, n)) < 0.5, 1.0, 1e-3)
    lo, hi = face_fields(n, iu, iv, nf, rho)
    m = 0.5 * (lo + hi) * h * h
    q = rng.standard_normal((n, n))
    qlo, qhi = face_fields(n, iu, iv, nf, q)
    a = residual(D, m, h * (qlo - qhi))
    ref = np.abs(h * (qlo - qhi) / m).max()
    print("(B1) 勾配の形の力（乱数の q、密度比 1e3 の乱数の配置）：残る加速度 / 力の加速度 = %.1e" % (np.abs(a).max() / ref))
    assert np.abs(a).max() < 1e-9 * ref
    f = rng.random((n, n))
    flo, fhi = face_fields(n, iu, iv, nf, f)
    res = []
    for eps in (0.0, 1e-4, 1e-2):
        kappa = 1.0 + eps * rng.standard_normal(nf)
        F = kappa * h * (fhi - flo)
        res.append(np.abs(residual(D, m, F)).max() / np.abs(F / m).max())
    print("     表面張力（CSF の形、乱数の体積率）：曲率の乱れ ε = 0・1e-4・1e-2 で、残る加速度 / 力の加速度 = %.1e・%.1e・%.1e" % tuple(res))
    assert res[0] < 1e-9 and 30 < res[2] / res[1] < 300
    nper = 8
    Dp, mp_, nxp, hp, rhop = _pr._mp.mac(nper, True, rng)
    nb, _ = _pr.lines(nper, True)
    T = _pr.transform(nb, rng.uniform(-0.05, 0.05, len(mp_)))
    Bm = Dp @ T
    F0 = -(Dp.T * hp * hp) @ rng.standard_normal(nper * nper)       # a gradient-form force on the dual volumes
    def res_T(F):
        S = (Bm / mp_) @ Bm.T
        lam = np.linalg.lstsq(S, Bm @ (F / mp_), rcond=None)[0]
        return np.abs(F / mp_ - (Bm.T @ lam) / mp_).max() / np.abs(F0 / mp_).max()
    b3 = (res_T(T.T @ F0), res_T(F0))
    print("(B3) T が恒等でない場合：勾配の形の力を T^T を通して入れると %.1e、通さずに入れると %.1e（残る加速度 / 力の加速度）" % b3)
    assert b3[0] < 1e-9 and b3[1] > 1e-3
    print("(B2) 斜めの平面の界面の静水圧（密度比 1e3）。残る加速度の最大 / g")
    print("     %-8s %-34s %s" % ("角度", "素の形（N = 16・32・48）", "跳びの形（N = 16・32・48）"))
    for deg in (0, 15, 30, 37, 45, 90):
        r = [gravity(nn, np.radians(deg)) for nn in (16, 32, 48)]
        assert max(x[1] for x in r) < 1e-7 and (max(x[0] for x in r) < 1e-7 if deg in (0, 45, 90) else min(x[0] for x in r) > 1e-2)
        print("     %-8d %-34s %s" % (deg, "  ".join("%.2e" % x[0] for x in r), "  ".join("%.1e" % x[1] for x in r)))
    print("ok（予測との照合は 4 節）")
