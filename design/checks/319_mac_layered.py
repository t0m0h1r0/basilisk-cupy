"""design/319 の 4 節の確認 (Y1)：層の二相（密度が y だけに依る、y は周期、x は Fourier のモード）の、密度で加重した
Helmholtz 射影の厳密解と、固定 MAC（候補 1：集中の算術の質量）の射影の比較。ノート108 の 2 節と同じ問題を、自分で組み直した
（旧い方式のコードは使わない）。小さい行列だけ（ソルバーは動かさない）。

問題   w = (0, cos 2πy) e^{ikx}（k = 2πm）。 u = w − ∇p/ρ、 ∇·u = 0。重い相（ρ = 1）が a ≤ y < b、軽い相（1/r）がその外。
厳密解 層ごとに p = ρ A sin 2πy + α e^{k y} + β e^{−k y}、A = 2π/(4π² + k²)。界面で p と p'/ρ が連続（4 × 4 の連立）。
       射影の後：接線 u_x = −i k p/ρ（界面で跳ぶ）、法線 u_y = cos 2πy − p'/ρ。
離散   x の面（接線の成分。行 j）：質量は、その行のセルの密度（体積率の算術）。y の面（法線の成分）：上下のセルの密度の平均。
       入力は、w の厳密な面の平均。比べる相手は、射影の後の速度の厳密な面の平均。x の格子幅は h（θx = k h）。

予測（F.6 節の (Y1)。実行の前に固定：コミット 27e9b72）
  (i)  界面が格子の面の上：接線・法線とも収束する（最大の誤差の次数 1.5 以上）。
  (ii) 界面がセルを切る：切断セルの行の接線の速度の最大の誤差は O(1) で、収束しない（密度比 1e3 と 1e6 で同じ程度）。
       RMS の次数は 0.3〜0.7、法線の RMS の次数は 0.8〜1.2。

(Y1) の後に足した比較（予測は固定していない。大きさの記録）：計量の作り方を替える（関数 run の metric）
  "algebraic"  候補 1：接線 = 行の算術、法線 = 上下のセルの密度の平均
  "geometric"  法線だけ、セルの中心を結ぶ線分の上の実際の割合の算術（GFM の面の係数と同じ値）。接線は行の算術
  "sharp"      法線は geometric、接線は、行の中心（面の中心）の相の密度（鋭い形。GFM の接線の面にあたる）
  "harmonic"   法線は geometric、接線は、行の調和平均（並列の移動度。ノート108 の候補 M にあたる）
切られた行の接線の速度は、厳密な面の平均 (ii) と、面の中心の点の値 (i) の両方と比べる。

実行：python design/checks/319_mac_layered.py        （numpy。数秒）
"""

import numpy as np


def exact(a, b, ratio, m=1):
    """Returns p(y), dp(y), rho(y) for the layered problem (heavy in [a, b), periodic in y with period 1)."""
    k = 2 * np.pi * m
    A = 2 * np.pi / (4 * np.pi**2 + k**2)
    rH, rL = 1.0, 1.0 / ratio
    # unknowns: (alpha_H, beta_H) on [a, b], (alpha_L, beta_L) on [b, a + 1]
    def basis(y):
        return np.array([np.exp(k * (y - 0.5)), np.exp(-k * (y - 0.5))])
    def dbasis(y):
        return np.array([k * np.exp(k * (y - 0.5)), -k * np.exp(-k * (y - 0.5))])
    S, dS = lambda y: A * np.sin(2 * np.pi * y), lambda y: A * 2 * np.pi * np.cos(2 * np.pi * y)   # noqa: E731
    Mx, rhs = np.zeros((4, 4)), np.zeros(4)
    # interface b: heavy (at b) = light (at b)
    Mx[0, :2], Mx[0, 2:] = basis(b), -basis(b)
    rhs[0] = -(rH - rL) * S(b)
    Mx[1, :2], Mx[1, 2:] = dbasis(b) / rH, -dbasis(b) / rL
    rhs[1] = 0.0                                               # the particular parts: rho A S' / rho are equal
    # interface a (periodic): light at a + 1 = heavy at a
    Mx[2, :2], Mx[2, 2:] = basis(a), -basis(a + 1.0)
    rhs[2] = -(rH - rL) * S(a)
    Mx[3, :2], Mx[3, 2:] = dbasis(a) / rH, -dbasis(a + 1.0) / rL
    c = np.linalg.solve(Mx, rhs)

    def fields(y):
        """y in [a, a + 1). Returns p, p', rho."""
        y = np.asarray(y, float)
        heavy = y < b
        cc = np.where(heavy[..., None], c[:2], c[2:])
        e = np.stack([np.exp(k * (y - 0.5)), np.exp(-k * (y - 0.5))], axis=-1)
        rho = np.where(heavy, rH, rL)
        p = rho * S(y) + (cc * e).sum(-1)
        dp = rho * dS(y) + k * (cc * e * np.array([1.0, -1.0])).sum(-1)
        return p, dp, rho
    return fields, k


def run(n, a, b, ratio, m=1, metric="algebraic"):
    """(max, rms) errors of the tangential and of the normal face velocities after the discrete projection."""
    fields, k = exact(a, b, ratio, m)
    h = 1.0 / n
    th = k * h
    wrap = lambda y: a + np.mod(y - a, 1.0)                   # noqa: E731
    q, wq = np.polynomial.legendre.leggauss(12)
    # rows j: cells [j h, (j + 1) h); the heavy share of each row and the exact row average of u_x = -i k p / rho
    c = np.zeros(n)
    ux = np.zeros(n, complex)
    for j in range(n):
        cuts = [j * h, (j + 1) * h]
        for edge in (a, b, a + 1.0, b + 1.0, a - 1.0, b - 1.0):
            if j * h < edge < (j + 1) * h:
                cuts.append(edge)
        cuts.sort()
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            y = 0.5 * (lo + hi) + 0.5 * (hi - lo) * q
            p, dp, rho = fields(wrap(y))
            ux[j] += (-1j * k * p / rho * wq).sum() * 0.5 * (hi - lo) / h
            c[j] += (rho > 0.5).mean() * (hi - lo) / h
    rho_c = 1.0 / ratio + (1.0 - 1.0 / ratio) * c
    yc = (np.arange(n) + 0.5) * h
    pc, _, rhoc_pt = fields(wrap(yc))
    ux_point = -1j * k * pc / rhoc_pt                          # the point value at the row centre
    yf = np.arange(n) * h                                     # y-faces below row j
    eps = 1e-12
    pf, dpf, rhof = fields(wrap(yf + eps))
    sinc = np.sin(th / 2) / (th / 2)
    uy = (np.cos(2 * np.pi * yf) - dpf / rhof) * sinc
    # unknowns: [u_x (n rows), u_y (n faces)], amplitudes with the phase of the cell centre in x for u_y and of the face for u_x
    dx = 2j * np.sin(th / 2) / h
    D = np.zeros((n, 2 * n), complex)
    for j in range(n):
        D[j, j] = dx
        D[j, n + (j + 1) % n] += 1 / h
        D[j, n + j] -= 1 / h
    m_t, m_n = rho_c, 0.5 * (rho_c + np.roll(rho_c, 1))
    if metric != "algebraic":                                 # the true heavy share of the segment between the row centres
        seg = np.zeros(n)
        for j in range(n):
            lo, hi = (j - 0.5) * h, (j + 0.5) * h
            for s0 in (-1.0, 0.0, 1.0):
                seg[j] += max(0.0, min(hi, b + s0) - max(lo, a + s0)) / h
        m_n = 1.0 / ratio + (1.0 - 1.0 / ratio) * seg
    if metric == "sharp":
        m_t = rhoc_pt
    if metric == "harmonic":
        m_t = 1.0 / (c + (1.0 - c) * ratio)
    mass = np.concatenate([m_t, m_n])
    w = np.concatenate([np.zeros(n), np.cos(2 * np.pi * yf) * sinc]).astype(complex)
    S = (D / mass) @ D.conj().T
    lam = np.linalg.solve(S, D @ w)
    u = w - (D.conj().T @ lam) / mass
    assert np.abs(D @ u).max() < 1e-8 * n
    et, en = np.abs(u[:n] - ux), np.abs(u[n:] - uy)
    ept = np.abs(u[:n] - ux_point)
    cut = (c > 1e-9) & (c < 1 - 1e-9)
    return dict(t_max=et.max(), t_rms=np.sqrt((et**2).mean()), n_max=en.max(), n_rms=np.sqrt((en**2).mean()),
                t_max_cut=et[cut].max() if cut.any() else 0.0, t_max_pure=et[~cut].max(), scale=np.abs(ux).max(),
                t_cut_point=ept[cut].max() if cut.any() else 0.0)


def order(v):
    return float(np.log(v[0] / v[-1]) / np.log(NS[-1] / NS[0]))


NS = (16, 32, 64, 128, 256)

if __name__ == "__main__":
    print("(i) 界面が格子の面の上（a = 0.25、b = 0.75）。入力の大きさ 1")
    for ratio in (1.0, 1e3, 1e6):
        r = [run(n, 0.25, 0.75, ratio) for n in NS]
        print("   密度比 %-6g 接線・最大 %s（次数 %.2f）  法線・最大 %s（次数 %.2f）   厳密な接線の速度の最大 %.2e"
              % (ratio, " ".join("%.1e" % x["t_max"] for x in r), order([x["t_max"] for x in r]),
                 " ".join("%.1e" % x["n_max"] for x in r), order([x["n_max"] for x in r]), r[-1]["scale"]))
    print("(ii) 界面がセルを切る（3 つの位置の最悪値）")
    positions = ((0.2137, 0.7411), (0.2531, 0.7453), (0.3183, 0.6817))
    for ratio in (1.0, 1e3, 1e6):
        rr = [[run(n, a, b, ratio) for a, b in positions] for n in NS]
        worst = lambda key: [max(x[key] for x in row) for row in rr]   # noqa: E731
        print("   密度比 %-6g 接線・最大 %s（次数 %.2f）  うち切られていない行 %s（次数 %.2f）"
              % (ratio, " ".join("%.1e" % x for x in worst("t_max")), order(worst("t_max")),
                 " ".join("%.1e" % x for x in worst("t_max_pure")), order(worst("t_max_pure"))))
        print("   %-12s 接線・RMS %s（次数 %.2f）  法線・最大 %s（次数 %.2f）  法線・RMS %s（次数 %.2f）"
              % ("", " ".join("%.1e" % x for x in worst("t_rms")), order(worst("t_rms")),
                 " ".join("%.1e" % x for x in worst("n_max")), order(worst("n_max")),
                 " ".join("%.1e" % x for x in worst("n_rms")), order(worst("n_rms"))))
    print("(iii) 計量の作り方の比較（界面がセルを切る、同じ 3 つの位置の最悪値、密度比 1e3。次数は N = 16 → 256）")
    for metric in ("algebraic", "geometric", "sharp", "harmonic"):
        rr = [[run(n, a, b, 1e3, metric=metric) for a, b in positions] for n in NS]
        worst = lambda key: [max(x[key] for x in row) for row in rr]   # noqa: E731
        print("   %-10s 法線・最大 %s（%.2f）  接線・切られていない行 %s（%.2f）"
              % (metric, " ".join("%.1e" % x for x in worst("n_max")), order(worst("n_max")),
                 " ".join("%.1e" % x for x in worst("t_max_pure")), order(worst("t_max_pure"))))
        print("   %-10s 接線・切られた行：面の平均との差 %s   面の中心の点の値との差 %s（%.2f）"
              % ("", " ".join("%.1e" % x for x in worst("t_max_cut")), " ".join("%.1e" % x for x in worst("t_cut_point")), order(worst("t_cut_point"))))
    print("ok（予測との照合は M.5 節）")
