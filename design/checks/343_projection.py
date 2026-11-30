"""design/343 の 2 本目の確認：相ごとの圧力で流束を作る形が、design/319 の射影の性質（要求 1・3）をどこまで保つか。
層の二相（design/checks/343_cut_face.py と同じ配置）、x は Fourier のモード。小さい行列だけ。

細かい空間：x の面は、切られていない行では 1 つ、切られた行では相ごとに 2 つ（下・上。面積 s・1 − s、質量 ρ_下 s・ρ_上 (1 − s)）。
            y の面は 1 つずつ（質量は、行の中心を結ぶ線分の上の相の割合での算術平均）。質量の計量 M_f は対角。
発散        D_f u = ∂_x (Σ 面積 × 相ごとの速度) + (v_上 − v_下)/h      （体積の流束の、厳密な有限体積の発散）
勾配（3 通り）
  adjoint ：−M_f^{-1} D_f^H p   （発散の随伴。切られた行の 2 つの相は、どちらも行の圧力で加速される = cut_face.py の node）
  phase   ：切られた行の相ごとの圧力を、同じ相の側の行から延長（cut_face.py の phase。随伴でない）
射影        Π = I − G (D_f G)^{-1} D_f

候補 B（状態は質量平均の速度 q だけ）：q を両方の相に配る（Pr）→ Π → 質量平均に戻す（R）。 Π_B = R Π Pr

予測と、読みの基準（実行の前に固定）
  (Q1) adjoint：D_f Π = 0、Π² = Π、Π^H M_f = M_f Π（直交）、M_f のノルムは 1。精度は cut_face.py の node のとおり（O(1) の誤差）。
  (Q2) phase：D_f Π = 0 と Π² = Π は丸めで成り立つ（斜めの射影）。直交性は成り立たない。
  (Q3) phase の M_f のノルム ‖M_f^{1/2} Π M_f^{-1/2}‖_2：1 を超える。大きさは予測しない。**読みの基準**：
       全ての場合（密度比 1e3・1e6、波数 1・4・16、界面の位置 23 通り、N = 64）で 1.1 以下なら「ほぼ直交」。
       密度比 1e3 → 1e6 で 2 倍以上に増えるなら「密度比に頑健でない」（要求 3 のエネルギーの性質を崩す）。その間は記録。
  (Q4) 候補 B：Π_B は冪等でない（‖Π_B² − Π_B‖ が 1e-2 以上）。Π_B の後の q から作り直した流束には、発散が残る
       （乱数の q で、元の発散の 1e-2 以上）。
  (Q5) phase の圧力の行列を、adjoint の圧力の行列（対称）で前処理したときの固有値の範囲：密度比とともに広がる
       （1e3 → 1e6 で、最大 ÷ 最小が 2 倍以上）。対称な前処理だけでは、密度比に頑健に解けない、という見込み。

実行：python design/checks/343_projection.py        （numpy。約 1 分）
      python design/checks/343_projection.py --scan （実行の後に追加した、原因の切り分け。約 1 分）
"""

import numpy as np


def setup(n, a, b, ratio, m):
    """Rows j = cells [j h, (j + 1) h); heavy phase in [a, b) (periodic). Returns the fine-space operators for the mode m."""
    h = 1.0 / n
    k = 2 * np.pi * m
    th = k * h
    rH, rL = 1.0, 1.0 / ratio
    heavy = lambda y: (np.mod(y - a, 1.0) < (b - a))          # noqa: E731
    s = np.ones(n)
    rlo, rup = np.zeros(n), np.zeros(n)
    for j in range(n):
        lo, hi = j * h, (j + 1) * h
        edges = [e for e in (a, b, a + 1.0, b + 1.0, a - 1.0, b - 1.0) if lo < e < hi]
        assert len(edges) <= 1
        rlo[j] = rH if heavy(lo + 1e-9) else rL
        rup[j] = rH if heavy(hi - 1e-9) else rL
        if edges:
            s[j] = (edges[0] - lo) / h
    cut = s < 1.0 - 1e-12
    rho_th = np.array([np.where(heavy((j - 0.5 + (np.arange(400) + 0.5) / 400) * h), rH, rL).mean() for j in range(n)])
    # fine x-unknowns: list of (row, area, density, which)
    xs = []
    for j in range(n):
        if cut[j]:
            xs.append((j, s[j], rlo[j], "lo"))
            xs.append((j, 1.0 - s[j], rup[j], "up"))
        else:
            xs.append((j, 1.0, rlo[j], "all"))
    nx = len(xs)
    nf = nx + n
    dx = 2j * np.sin(th / 2) / h
    D = np.zeros((n, nf), complex)
    mass = np.zeros(nf)
    for i, (j, area, rho, _) in enumerate(xs):
        D[j, i] = dx * area
        mass[i] = rho * area
    for j in range(n):
        D[j, nx + (j + 1) % n] += 1 / h
        D[j, nx + j] -= 1 / h
        mass[nx + j] = rho_th[j]
    # phase-wise pressure extension E[i, :] for every fine x-unknown (same-phase rows, one-sided)
    E = np.zeros((nx, n))
    for i, (j, area, rho, which) in enumerate(xs):
        jm, jp, jmm, jpp = (j - 1) % n, (j + 1) % n, (j - 2) % n, (j + 2) % n
        sj = s[j]
        if which == "all":
            E[i, j] = 1.0
        elif sj > 0.5:                                        # the row's node is in the lower phase
            if which == "lo":
                o = sj / 2 - 0.5
                E[i, j], E[i, jm] = 1 + o, -o
            else:
                dist = 1.0 - sj / 2
                E[i, jp], E[i, jpp] = 1 + dist, -dist
        else:                                                 # the node is in the upper phase
            if which == "up":
                o = sj / 2
                E[i, j], E[i, jp] = 1 - o, o
            else:
                dist = 0.5 + sj / 2
                E[i, jm], E[i, jmm] = 1 + dist, -dist
    Gadj = (D.conj().T) / mass[:, None]                        # u_new = u - Gadj lam
    Gph = Gadj.copy()
    for i, (j, area, rho, which) in enumerate(xs):
        Gph[i, :] = np.conj(dx) * E[i, :] / rho               # the same sign convention as the adjoint, pressure extended
    # candidate B: prolongation (q -> both phases) and restriction (mass average)
    rows_x = [j for (j, _, _, _) in xs]
    Pr = np.zeros((nf, 2 * n))
    R = np.zeros((2 * n, nf))
    rho_bar = np.zeros(n)
    for i, (j, area, rho, _) in enumerate(xs):
        rho_bar[j] += rho * area
    for i, (j, area, rho, _) in enumerate(xs):
        Pr[i, j] = 1.0
        R[j, i] = rho * area / rho_bar[j]
    for j in range(n):
        Pr[nx + j, n + j] = 1.0
        R[n + j, nx + j] = 1.0
    mq = np.concatenate([rho_bar, rho_th])
    return dict(D=D, mass=mass, Gadj=Gadj, Gph=Gph, Pr=Pr, R=R, mq=mq, nf=nf)


def projector(D, G):
    return np.eye(D.shape[1]) - G @ np.linalg.solve(D @ G, D)


def measures(n, a, b, ratio, m, rng):
    o = setup(n, a, b, ratio, m)
    D, mass = o["D"], o["mass"]
    sq = np.sqrt(mass)
    out = {}
    for name, G in (("adjoint", o["Gadj"]), ("phase", o["Gph"])):
        Pi = projector(D, G)
        out[name + " D Π"] = np.abs(D @ Pi).max() / np.abs(D).max()
        out[name + " Π² − Π"] = np.abs(Pi @ Pi - Pi).max()
        out[name + " 直交性"] = np.abs(Pi.conj().T * mass - mass[:, None] * Pi).max() / mass.max()
        out[name + " ノルム"] = np.linalg.norm(sq[:, None] * Pi / sq[None, :], 2)
    # candidate B
    Pi = projector(D, o["Gph"])
    PB = o["R"] @ Pi @ o["Pr"]
    sqq = np.sqrt(o["mq"])
    out["B Π_B² − Π_B（質量のノルム）"] = np.linalg.norm(sqq[:, None] * (PB @ PB - PB) / sqq[None, :], 2)
    out["B ノルム"] = np.linalg.norm(sqq[:, None] * PB / sqq[None, :], 2)
    q = rng.standard_normal(2 * n) + 1j * rng.standard_normal(2 * n)
    out["B 残る発散 / 元の発散"] = np.abs(D @ o["Pr"] @ (PB @ q)).max() / np.abs(D @ o["Pr"] @ q).max()
    # preconditioned spectrum
    ev = np.linalg.eigvals(np.linalg.solve(D @ o["Gadj"], D @ o["Gph"]))
    out["前処理：固有値の実部の最小"] = ev.real.min()
    out["前処理：固有値の実部の最大"] = ev.real.max()
    out["前処理：虚部の最大"] = np.abs(ev.imag).max()
    return out


def norm_scan():
    """実行の後に追加（2 本目の結果を見てから。ノルムが増える原因の切り分け。予測は無い：記録だけ）。
    phase の射影の質量のノルムを、界面の位置・密度比・波数・N で走査し、最大の特異ベクトルが、どの未知数に集まるかを見る。"""
    def info(n, fr, ratio, m):
        h = 1.0 / n
        o = setup(n, (int(0.21 * n) + 0.37) * h, (int(0.74 * n) + fr) * h, ratio, m)
        D, mass = o["D"], o["mass"]
        sq = np.sqrt(mass)
        U, S, Vh = np.linalg.svd(sq[:, None] * projector(D, o["Gph"]) / sq[None, :])
        v, u = np.abs(Vh[0]) ** 2, np.abs(U[:, 0]) ** 2
        return S[0], S[1], v.max(), mass[v.argmax()], u.max(), mass[u.argmax()]
    print("上の界面の位置 fr（下の界面は 0.37 に固定。軽い相の部分：下の界面 0.37、上の界面 1 − fr）。N = 64、波数 4")
    print("  fr     ノルム(1e3) 2 番目   入力の集中・その質量     出力の集中・その質量     ノルム(1e6)  1e6/1e3")
    for fr in (0.001, 0.05, 0.2, 0.37, 0.5, 0.63, 0.75, 0.8, 0.95, 0.999):
        a, b = info(64, fr, 1e3, 4), info(64, fr, 1e6, 4)
        print("  %.3f  %.3f      %.3f    %.2f  %.2e      %.2f  %.2e      %7.2f     %.1f" % (fr, a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[0] / a[0]))
    print("密度比（fr = 0.5、N = 64、波数 4）：ノルムと、10 倍ごとの指数")
    prev = None
    for r in (1e1, 1e2, 1e3, 1e4, 1e5, 1e6):
        s0 = info(64, 0.5, r, 4)[0]
        print("  %-7g %8.3f %s" % (r, s0, "" if prev is None else "%.2f" % np.log10(s0 / prev)))
        prev = s0
    print("波数と N（fr = 0.5、密度比 1e6）：ノルム、ノルム ÷ (2 sin(kh/2) √(r × 0.37 × 0.13))")
    for n, m in ((64, 1), (64, 2), (64, 4), (64, 8), (64, 16), (32, 4), (128, 4), (256, 4)):
        s0 = info(n, 0.5, 1e6, m)[0]
        print("  N = %-4d 波数 %-3d %8.2f   %.3f" % (n, m, s0, s0 / (2 * np.sin(np.pi * m / n) * np.sqrt(1e6 * 0.37 * 0.13))))


if __name__ == "__main__":
    import sys
    if "--scan" in sys.argv:
        norm_scan()
        sys.exit(0)
    rng = np.random.default_rng(0)
    n = 64
    h = 1.0 / n
    fracs = [kk / 20.0 for kk in range(1, 20)] + [0.001, 0.01, 0.99, 0.999]
    for ratio in (1e3, 1e6):
        for m in (1, 4, 16):
            res = [measures(n, (int(0.21 * n) + 0.37) * h, (int(0.74 * n) + fr) * h, ratio, m, rng) for fr in fracs]
            keys = list(res[0].keys())
            print("密度比 %-6g 波数 %-2d（界面の位置 23 通りの最大。固有値の最小は最小）" % (ratio, m))
            for kname in keys:
                vals = [r[kname] for r in res]
                v = min(vals) if "最小" in kname else max(vals)
                print("    %-34s %.3e" % (kname, v))
    print("ok（予測との照合は design/343）")
