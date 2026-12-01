"""design/319 の 17 節（V-3 の Y1）：斜めの層の二相の、密度で加重した Helmholtz 射影の厳密解（参照解）。ソルバーは動かさない。
`319_mac_layered.py`（格子に平行な層）の問題を、界面の法線 n = (a, b)（整数）の向きに回したもの。

問題   z = a x + b y（mod 1）、s = −b x + a y、L² = a² + b²。密度は z だけに依る：重い相（ρ = 1）が α ≤ z < β、軽い相（1/r）がその外。
       w = (n/L) cos(2π z) e^{iκ s}（κ = 2π m）。 u = w − ∇p/ρ、 ∇·u = 0。単位の正方形で周期。
厳密解 ∇ = n ∂_z + t ∂_s（t = (−b, a)）、∇² = L² (∂_zz + ∂_ss) なので、層ごとに p_zz − κ² p = −(2π ρ/L) sin 2πz。
       これは、平行な層の式（k = κ）の右辺を 1/L 倍したもので、界面の条件（p と p_z/ρ の連続）も同じ形：
       **p(z) = p_平行(z)/L**（`319_mac_layered.exact` の p。k = κ）。したがって、
         法線の成分（n/L の向き） U_n(z) = cos 2πz − p_平行′(z)/ρ      （平行な層の法線の速度と同じ関数）
         接線の成分（t/L の向き） U_t(z) = −i κ p_平行(z)/ρ            （同じく接線。界面で r 倍跳ぶ）
       u = [(n/L) U_n(z) + (t/L) U_t(z)] e^{iκ s}。実部を使う。
参照の値  格子の面の上の、法線の速度の面積の平均（13.3 節の「自分の変数の厳密な値」）：x の面（x = x_i、y ∈ [y_j, y_j + h]）の u_x の平均、
       y の面の u_y の平均。接線の成分が界面で跳ぶので、面を、界面と交わる点で区切って、区間ごとに Gauss の求積（8 点）。
       入力 w の面の平均も、同じ関数で出す（w は滑らか）。

自己試験（この参照解が正しいことの確かめ。実行の前に、通る条件を固定：このコミットを push してから流す）
  (S1) 離散の発散：厳密な面の平均の、セルごとの和（Gauss の定理で厳密に 0）が、1e-12 以下。n = (0, 1)・(1, 1)・(1, 2)、位置 3 通り、
       N = 16・32・64、密度比 1e3・1e6、m = 1。**界面で跳ぶ接線の成分の、面の平均の作り方の確かめ**（区切りを誤ると、0 にならない）。
  (S2) n = (0, 1) で、`319_mac_layered.py` の厳密解から作った面の平均と、1e-12 以下で一致（同じ問題の、別の実装）。
  (S3) 乱数の 200 点（界面から 1e-3 以内は除く）で、(i) 点の値の ρ (w − u) = ∇p（∇p = n p_z + t iκ p。差 1e-12 以下：成分の組み立ての確かめ）、
       (ii) 層の中の式 L² (p_zz − κ² p)/ρ = −2π L sin 2πz（p_zz は p_z の中心差分。相対の残差 1e-5 以下：「p = p_平行/L」の確かめ）。
  (S4) 界面の条件：z = α・β の両側（±1e-12）で、法線の成分 U_n が連続（差 1e-9 以下）、接線の成分 U_t の比が密度比（相対の差 1e-8 以下）。
  どれかが通らなければ、この参照解は使わない（直して、流し直す）。

最初の実行（コミット 54b66cd）の結果と、(S4) の直し（**値を見た後の直しである。そのまま書く**）
  (S1) 5.0e-15、(S2) 2.3e-15、(S3) 1.1e-15・6.5e-10：通った。(S4) 法線の差 6.3e-12：通った。**接線の比は 3.4e-06（密度比 1e6）で、通らなかった。**
  診断：ずれは、界面からずらした幅 ε に比例した（ε = 1e-12・1e-14 で 3.43e-06・3.43e-08〔密度比 1e6〕、3.43e-09・3.43e-11〔1e3〕）。
        界面の上の p は軽い相の大きさ（1.6e-07〔1e6〕）で、傾き p′ は重い相の大きさなので、ε だけずらすと、p が相対で 2ε|p′/p| 変わる。
        **試験の作り方の誤り**（界面からずらした 2 点で、相対の比を測った）で、参照解の誤りではない、と読んだ。
        隣り合う浮動小数点数（ε → 0）で測ると、比のずれは 7.6e-11〜4.2e-10（1e6）、1.5e-13〜4.1e-13（1e3）。
  直した (S4′)（このコミットで固定。上の診断の値を見た後である）：界面 z = α・β の、**隣り合う浮動小数点数の 2 点**で、
        (a) p の差 ÷ 全域の max|p| ≤ 1e-12、(b) p_z/ρ の差 ÷ 全域の max|p_z/ρ| ≤ 1e-12（法線の速度の連続）、
        (c) 記録：接線の成分の比 ÷ 密度比 − 1（1e-8 以下を見込む。合否にしない）。第 1 版の (S4) の値も、記録として出す。

実行：python design/checks/319_v3_oblique_layer_reference.py        （numpy。数秒）

質量で重みづけた平均の参照（監修・品質保証の軽微で足した：13.3 節・17.4 節の Y1 は、面の平均との差と、質量で重みづけた平均との差の両方を記録する）
  定義   面 f の**幾何の**双対の制御体積 Ω_f（x の面：[x_i − h/2, x_i + h/2] × [y_j, y_j + h]。y の面：[x_i, x_i + h] × [y_j − h/2, y_j + h/2]）の、
         厳密な運動量 ÷ 厳密な質量：ū^m_f = ∫_Ω ρ u_成分 dA / ∫_Ω ρ dA。試作の算術の質量（両側のセルの質量の平均）とは別の量で、厳密解の側の定義。
  作り方 内側の向きに、界面と交わる点で区切った Gauss（8 点）。外側の向きは、界面が制御体積の角を通る位置で区切った Gauss（8 点）。
  自己試験（`--mass`。期待は、実行の前に固定：このコミットを push してから流す）
  (Q1) 双対の質量の総和（x の面・y の面のそれぞれ）が、厳密な全質量 ρ_重 (β − α) + ρ_軽 (1 − β + α) と、相対 1e-12 以下で一致。
  (Q2) 全運動量：Σ_f（質量 × ū^m_f）が 0（モード m = 1 の解は、s の向きの積分が 0）。|Σ| ÷（全質量 × 速度の最大）≤ 1e-12。
  (Q3) n = (0, 1) の y の面：1 次元の、界面で区切った別の積分（`319_mac_layered` の解）と、1e-12 以下で一致。
  (Q4) 密度比 1：区切らない 16 × 16 点の Gauss の面積の平均と、1e-11 以下で一致（解は滑らか）。
  (Q5) 密度比 1e3：界面が通らない制御体積では、区切らない 16 × 16 点の Gauss の面積の平均と、1e-11 以下で一致。
  配置：(Q1)(Q2)(Q5) は n = (0, 1)・(1, 1)・(1, 2)、位置 3 通り、N = 16・32、密度比 1e3（(Q1)(Q2) は 1e6 も）。(Q4) は同じ n・N = 16。

第 2 版（品質保証の軽微、PR #398：(Q1)〜(Q5) は、斜めの界面が切る制御体積の誤り〔外側の向きの区切りを外す変異〕を捕まえない。
         期待は、実行の前に固定：このコミットを push してから流す）
  (Q6) **界面が切る制御体積を、1 個ずつ、別の方法と比べる**：長方形を、界面の直線（z = α + k、β + k）で凸多角形に切り分け、
       多角形ごとに三角形に分けて、三角形の上の Gauss（Duffy の写像、12 × 12 点）で ∫ρu と ∫ρ を出す（`dual` と別の積分の作り方）。
       n = (1, 1)・(1, 2)、位置 3 通り、N = 16、密度比 1e3・1e6 の、界面が切る全ての制御体積（x の面・y の面）で、
       ū^m の差 ≤ 1e-11、質量の相対の差 ≤ 1e-11。
  (Q7) **試験が誤りを捕まえることの確かめ**：`dual` の外側の向きの区切りを外した変異（`outer_cuts=False`）で、同じ比べを行うと、
       ū^m の差の最大が 1e-5 以上になる（(Q6) が、この変異を落とす）。n = (1, 2)、位置 0.3 h、N = 16、密度比 1e3。
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("lay", pathlib.Path(__file__).with_name("319_mac_layered.py"))
LAY = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LAY)

GQ, GW = np.polynomial.legendre.leggauss(8)
GQ, GW = 0.5 * (GQ + 1.0), 0.5 * GW


class ObliqueLayer:
    def __init__(self, n=(1, 1), alpha=0.25, beta=0.75, ratio=1000.0, m=1):
        self.a, self.b = int(n[0]), int(n[1])
        self.L = float(np.hypot(self.a, self.b))
        self.alpha, self.beta, self.ratio, self.kappa = alpha, beta, ratio, 2 * np.pi * m
        self._fields, _ = LAY.exact(alpha, beta, ratio, m)

    def profiles(self, z):
        """U_n(z), U_t(z) (complex), rho(z), p(z) and p_z(z) (the oblique pressure amplitude), for any real z."""
        zz = self.alpha + np.mod(np.asarray(z, float) - self.alpha, 1.0)
        p, dp, rho = self._fields(zz)
        return np.cos(2 * np.pi * zz) - dp / rho, -1j * self.kappa * p / rho, rho, p / self.L, dp / self.L

    def velocity(self, x, y, field="u"):
        """The real velocity (ux, uy) at points; field 'w' gives the input."""
        z, s = self.a * x + self.b * y, -self.b * x + self.a * y
        ph = np.exp(1j * self.kappa * s)
        if field == "w":
            Un, Ut = np.cos(2 * np.pi * z), 0.0
        else:
            Un, Ut, _, _, _ = self.profiles(z)
        ux = (self.a * Un - self.b * Ut) / self.L * ph
        uy = (self.b * Un + self.a * Ut) / self.L * ph
        return np.real(ux), np.real(uy)

    def _breaks(self, z0, z1):
        """Parameters t in (0, 1) where z0 + t (z1 - z0) crosses an interface (z = alpha or beta mod 1)."""
        out = []
        if z1 == z0:
            return out
        lo, hi = min(z0, z1), max(z0, z1)
        for c in (self.alpha, self.beta):
            k0 = int(np.ceil(lo - c - 1e-14))
            k = k0
            while c + k <= hi + 1e-14:
                t = (c + k - z0) / (z1 - z0)
                if 1e-13 < t < 1.0 - 1e-13:
                    out.append(t)
                k += 1
        return sorted(out)

    def _segment(self, p0, p1, comp, field):
        """The average of the component comp (0: ux, 1: uy) over the segment p0 -> p1."""
        z0, z1 = self.a * p0[0] + self.b * p0[1], self.a * p1[0] + self.b * p1[1]
        ts = [0.0] + (self._breaks(z0, z1) if field == "u" else []) + [1.0]
        tot = 0.0
        for t0, t1 in zip(ts[:-1], ts[1:]):
            t = t0 + (t1 - t0) * GQ
            if field == "u":                       # stay strictly inside the piece (the tangential part jumps at its ends)
                t = np.clip(t, t0 + 1e-15, t1 - 1e-15)
            x, y = p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])
            tot += (t1 - t0) * float((GW * self.velocity(x, y, field)[comp]).sum())
        return tot

    def _weighted(self, p0, p1, comp, field):
        """(the average of rho * component, the average of rho) over the segment p0 -> p1 (split at the interfaces)."""
        z0, z1 = self.a * p0[0] + self.b * p0[1], self.a * p1[0] + self.b * p1[1]
        ts = [0.0] + self._breaks(z0, z1) + [1.0]
        mom = mass = 0.0
        for t0, t1 in zip(ts[:-1], ts[1:]):
            t = np.clip(t0 + (t1 - t0) * GQ, t0 + 1e-15, t1 - 1e-15)
            x, y = p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])
            rho = self.profiles(self.a * x + self.b * y)[2]
            mom += (t1 - t0) * float((GW * rho * self.velocity(x, y, field)[comp]).sum())
            mass += (t1 - t0) * float((GW * rho).sum())
        return mom, mass

    def faces(self, N, field="u"):
        """Face averages: U[i, j] on the x-face (x = i h, y in [j h, (j + 1) h]); V[i, j] on the y-face (y = j h)."""
        h = 1.0 / N
        U, V = np.zeros((N, N)), np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                U[i, j] = self._segment((i * h, j * h), (i * h, (j + 1) * h), 0, field)
                V[i, j] = self._segment((i * h, j * h), ((i + 1) * h, j * h), 1, field)
        return U, V


def _rect(ex, x0, x1, y0, y1, comp, field="u", outer_cuts=True):
    """∫ ρ u_comp dA and ∫ ρ dA over the rectangle, split along the interfaces."""
    a, b = ex.a, ex.b
    if b != 0:                                    # inner: along y; outer: along x
        cuts = [0.0, 1.0]
        if a != 0 and outer_cuts:
            for ye in (y0, y1):
                for c in (ex.alpha, ex.beta):
                    z0, z1 = a * x0 + b * ye, a * x1 + b * ye
                    lo, hi = min(z0, z1), max(z0, z1)
                    k = int(np.ceil(lo - c - 1e-14))
                    while c + k <= hi + 1e-14:
                        t = (c + k - z0) / (z1 - z0)
                        if 1e-13 < t < 1.0 - 1e-13:
                            cuts.append(t)
                        k += 1
        cuts = sorted(cuts)
        mom = mass = 0.0
        for t0, t1 in zip(cuts[:-1], cuts[1:]):
            for g, w in zip(GQ, GW):
                x = x0 + (t0 + (t1 - t0) * g) * (x1 - x0)
                m1, m0 = ex._weighted((x, y0), (x, y1), comp, field)
                mom += w * (t1 - t0) * m1
                mass += w * (t1 - t0) * m0
        area = (x1 - x0) * (y1 - y0)
        return mom * area, mass * area
    cuts = [0.0, 1.0]                             # b == 0: the density depends on x only; inner along x
    mom = mass = 0.0
    for g, w in zip(GQ, GW):
        y = y0 + g * (y1 - y0)
        m1, m0 = ex._weighted((x0, y), (x1, y), comp, field)
        mom += w * m1
        mass += w * m0
    area = (x1 - x0) * (y1 - y0)
    return mom * area, mass * area


def dual(ex, N, field="u", outer_cuts=True):
    """Mass-weighted averages on the geometric dual control volumes and their masses: (Um, Vm, Mu, Mv)."""
    h = 1.0 / N
    Um, Vm, Mu, Mv = (np.zeros((N, N)) for _ in range(4))
    for i in range(N):
        for j in range(N):
            p, m = _rect(ex, (i - 0.5) * h, (i + 0.5) * h, j * h, (j + 1) * h, 0, field, outer_cuts)
            Um[i, j], Mu[i, j] = p / m, m
            p, m = _rect(ex, i * h, (i + 1) * h, (j - 0.5) * h, (j + 0.5) * h, 1, field, outer_cuts)
            Vm[i, j], Mv[i, j] = p / m, m
    return Um, Vm, Mu, Mv


def _clip(poly, a, b, level, keep_above):
    """Sutherland–Hodgman: the part of the convex polygon with a x + b y >= level (keep_above) or <= level."""
    out = []
    n = len(poly)
    for q in range(n):
        p0, p1 = poly[q], poly[(q + 1) % n]
        d0, d1 = a * p0[0] + b * p0[1] - level, a * p1[0] + b * p1[1] - level
        if not keep_above:
            d0, d1 = -d0, -d1
        if d0 >= 0:
            out.append(p0)
        if (d0 > 0 and d1 < 0) or (d0 < 0 and d1 > 0):
            t = d0 / (d0 - d1)
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
    return out


_G12, _W12 = np.polynomial.legendre.leggauss(12)
_G12, _W12 = 0.5 * (_G12 + 1.0), 0.5 * _W12


def polygon_average(ex, x0, x1, y0, y1, comp):
    """(the mass-weighted average, the mass, the number of pieces): the rectangle is cut into convex polygons by the interface
    lines; each polygon is a fan of triangles, integrated with the Duffy map (12 x 12 Gauss points). Independent of `dual`."""
    a, b = ex.a, ex.b
    rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    zs = [a * p[0] + b * p[1] for p in rect]
    lo, hi = min(zs), max(zs)
    levels = sorted(c + k for c in (ex.alpha, ex.beta) for k in range(int(np.floor(lo)) - 2, int(np.ceil(hi)) + 2) if lo + 1e-13 < c + k < hi - 1e-13)
    bounds = [None] + levels + [None]
    mom = mass = 0.0
    U, V = np.meshgrid(_G12, _G12, indexing="ij")
    W = _W12[:, None] * _W12[None, :]
    for l0, l1 in zip(bounds[:-1], bounds[1:]):
        poly = rect
        if l0 is not None:
            poly = _clip(poly, a, b, l0, True)
        if l1 is not None and len(poly) >= 3:
            poly = _clip(poly, a, b, l1, False)
        if len(poly) < 3:
            continue
        cx, cy = sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)
        rho = float(ex.profiles(a * cx + b * cy)[2])
        for q in range(1, len(poly) - 1):
            A, B, C = poly[0], poly[q], poly[q + 1]
            jac = abs((B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1]))
            if jac < 1e-300:
                continue
            X = A[0] + U * (B[0] - A[0]) + U * V * (C[0] - B[0])           # Duffy: (u, v) -> A + u (B − A) + u v (C − B)
            Y = A[1] + U * (B[1] - A[1]) + U * V * (C[1] - B[1])
            Xc = cx + (X - cx) * (1.0 - 1e-13)                               # stay strictly inside the piece
            Yc = cy + (Y - cy) * (1.0 - 1e-13)
            f = ex.velocity(Xc, Yc)[comp]
            mom += rho * jac * float((W * U * f).sum())
            mass += rho * jac * float((W * U).sum())
    return mom / mass, mass, len(levels) + 1


def cut_test():
    worst_u = worst_m = 0.0
    count = 0
    for n in ((1, 1), (1, 2)):
        N = 16
        h = 1.0 / N
        for off in (0.0, 0.5, 0.3):
            for ratio in (1e3, 1e6):
                ex = ObliqueLayer(n, 0.25 + off / N, 0.75 + off / N, ratio)
                Um, Vm, Mu, Mv = dual(ex, N)
                for i in range(N):
                    for j in range(N):
                        for (x0, x1, y0, y1), comp, val, m in ((((i - 0.5) * h, (i + 0.5) * h, j * h, (j + 1) * h), 0, Um[i, j], Mu[i, j]),
                                                              ((i * h, (i + 1) * h, (j - 0.5) * h, (j + 0.5) * h), 1, Vm[i, j], Mv[i, j])):
                            ref, mref, pieces = polygon_average(ex, x0, x1, y0, y1, comp)
                            if pieces > 1:
                                count += 1
                                worst_u = max(worst_u, abs(val - ref))
                                worst_m = max(worst_m, abs(m / mref - 1.0))
    print("(Q6) 界面が切る制御体積 %d 個：ū^m の差の最大 %.2e（1e-11 以下）、質量の相対の差の最大 %.2e（1e-11 以下）" % (count, worst_u, worst_m))
    ex = ObliqueLayer((1, 2), 0.25 + 0.3 / 16, 0.75 + 0.3 / 16, 1e3)
    Um, Vm, Mu, Mv = dual(ex, 16, outer_cuts=False)
    h = 1.0 / 16
    mut = 0.0
    for i in range(16):
        for j in range(16):
            ref, _, pieces = polygon_average(ex, (i - 0.5) * h, (i + 0.5) * h, j * h, (j + 1) * h, 0)
            if pieces > 1:
                mut = max(mut, abs(Um[i, j] - ref))
    print("(Q7) 外側の向きの区切りを外した変異：ū^m の差の最大 %.2e（1e-5 以上：(Q6) が、この変異を落とす）" % mut)
    ok = worst_u <= 1e-11 and worst_m <= 1e-11 and mut >= 1e-5 and count > 0
    print("切られた制御体積の自己試験：" + ("全て通った" if ok else "通らない項目がある"))
    return ok


def _plain(ex, x0, x1, y0, y1, comp):
    g, w = np.polynomial.legendre.leggauss(16)
    g, w = 0.5 * (g + 1.0), 0.5 * w
    X, Y = np.meshgrid(x0 + g * (x1 - x0), y0 + g * (y1 - y0), indexing="ij")
    return float((w[:, None] * w[None, :] * ex.velocity(X, Y)[comp]).sum())


def mass_test():
    ok = True
    q1 = q2 = q3 = q4 = q5 = 0.0
    for n in ((0, 1), (1, 1), (1, 2)):
        for N in (16, 32):
            h = 1.0 / N
            for off in (0.0, 0.5, 0.3):
                al, be = 0.25 + off / N, 0.75 + off / N
                for ratio in (1e3, 1e6):
                    ex = ObliqueLayer(n, al, be, ratio)
                    Um, Vm, Mu, Mv = dual(ex, N)
                    mtot = 1.0 * (be - al) + (1.0 / ratio) * (1.0 - be + al)
                    q1 = max(q1, abs(Mu.sum() / mtot - 1.0), abs(Mv.sum() / mtot - 1.0))
                    umax = max(np.abs(Um).max(), np.abs(Vm).max())
                    q2 = max(q2, abs((Mu * Um).sum()) / (mtot * umax), abs((Mv * Vm).sum()) / (mtot * umax))
                    if ratio == 1e3:
                        zc = lambda x, y: ex.a * x + ex.b * y                    # noqa: E731
                        for i in range(N):
                            for j in range(N):
                                for kind, (x0, x1, y0, y1), comp, val in (("u", ((i - 0.5) * h, (i + 0.5) * h, j * h, (j + 1) * h), 0, Um[i, j]),
                                                                           ("v", (i * h, (i + 1) * h, (j - 0.5) * h, (j + 0.5) * h), 1, Vm[i, j])):
                                    zs = [zc(x, y) for x in (x0, x1) for y in (y0, y1)]
                                    lo, hi = min(zs), max(zs)
                                    cut = any(np.floor(hi - c) != np.floor(lo - c) or abs((lo - c) % 1.0) < 1e-12 or abs((hi - c) % 1.0) < 1e-12 for c in (al, be))
                                    if not cut:
                                        q5 = max(q5, abs(val - _plain(ex, x0, x1, y0, y1, comp)))
                        if n == (0, 1):
                            f, _ = LAY.exact(al, be, ratio, 1)
                            for j in range(N):
                                y0, y1 = (j - 0.5) * h, (j + 0.5) * h
                                pts = sorted({y0, y1} | {c + k for c in (al, be) for k in (-1, 0, 1) if y0 < c + k < y1})
                                num = den = 0.0
                                for a0, a1 in zip(pts[:-1], pts[1:]):
                                    yy = a0 + (a1 - a0) * GQ
                                    yy = np.clip(yy, a0 + 1e-15, a1 - 1e-15)
                                    yw = al + np.mod(yy - al, 1.0)
                                    p, dp, rho = f(yw)
                                    un = np.cos(2 * np.pi * yw) - dp / rho
                                    num += (a1 - a0) * float((GW * rho * un).sum())
                                    den += (a1 - a0) * float((GW * rho).sum())
                                for i in range(N):
                                    avg = (np.sin(ex.kappa * (i + 1) * h) - np.sin(ex.kappa * i * h)) / (ex.kappa * h)
                                    q3 = max(q3, abs(Vm[i, j] - num / den * avg))
        ex1 = ObliqueLayer(n, 0.25 + 0.3 / 16, 0.75 + 0.3 / 16, 1.0)
        Um, Vm, Mu, Mv = dual(ex1, 16)
        h = 1.0 / 16
        for i in range(16):
            for j in range(16):
                q4 = max(q4, abs(Um[i, j] - _plain(ex1, (i - 0.5) * h, (i + 0.5) * h, j * h, (j + 1) * h, 0)),
                         abs(Vm[i, j] - _plain(ex1, i * h, (i + 1) * h, (j - 0.5) * h, (j + 0.5) * h, 1)))
    print("(Q1) 双対の質量の総和 ÷ 厳密な全質量 − 1 の最大：%.2e（1e-12 以下）" % q1)
    print("(Q2) 全運動量 ÷（全質量 × 速度の最大）の最大：%.2e（1e-12 以下）" % q2)
    print("(Q3) n = (0, 1) の y の面：1 次元の別の積分との差の最大：%.2e（1e-12 以下）" % q3)
    print("(Q4) 密度比 1：区切らない 16 × 16 点の面積の平均との差の最大：%.2e（1e-11 以下）" % q4)
    print("(Q5) 密度比 1e3・界面が通らない制御体積：同じ差の最大：%.2e（1e-11 以下）" % q5)
    ok = q1 <= 1e-12 and q2 <= 1e-12 and q3 <= 1e-12 and q4 <= 1e-11 and q5 <= 1e-11
    print("質量で重みづけた平均の自己試験：" + ("全て通った" if ok else "通らない項目がある（この参照は使わない）"))
    return ok


def divergence(U, V):
    return (np.roll(U, -1, 0) - U) + (np.roll(V, -1, 1) - V)       # times h: the net flux out of each cell / h


def self_test():
    ok = True
    worst1 = 0.0
    for n in ((0, 1), (1, 1), (1, 2)):
        for N in (16, 32, 64):
            for off in (0.0, 0.5, 0.3):
                for ratio in (1e3, 1e6):
                    ex = ObliqueLayer(n, 0.25 + off / N, 0.75 + off / N, ratio)
                    U, V = ex.faces(N)
                    worst1 = max(worst1, float(np.abs(divergence(U, V)).max()))
    print("(S1) 離散の発散の最大：%.2e（通る条件 1e-12 以下）" % worst1)
    ok &= worst1 <= 1e-12
    worst2 = 0.0
    for N in (16, 32):
        for off in (0.0, 0.5, 0.3):
            a, b = 0.25 + off / N, 0.75 + off / N
            ex = ObliqueLayer((0, 1), a, b, 1e3)
            U, V = ex.faces(N)
            f, _ = LAY.exact(a, b, 1e3, 1)
            h = 1.0 / N
            for j in range(N):                       # the parallel problem: u_y(y) = cos 2πy − p'/ρ at the y-face y = j h, times the x-average of cos(κ x)
                yy = a + np.mod(j * h - a, 1.0)
                p, dp, rho = f(np.array([yy]))
                un = float(np.cos(2 * np.pi * yy) - dp[0] / rho[0])
                for i in range(N):                   # s = −x for n = (0, 1): Re e^{−iκx} averaged over [i h, (i + 1) h]
                    avg = (np.sin(ex.kappa * (i + 1) * h) - np.sin(ex.kappa * i * h)) / (ex.kappa * h)
                    worst2 = max(worst2, abs(V[i, j] - un * avg))
    print("(S2) n = (0, 1) の法線の面の平均と、319_mac_layered の厳密解の差の最大：%.2e（1e-12 以下）" % worst2)
    ok &= worst2 <= 1e-12
    rng = np.random.default_rng(0)
    worst3, worst3b = 0.0, 0.0
    for n in ((1, 1), (1, 2)):
        ex = ObliqueLayer(n, 0.25, 0.75, 1e3)
        x, y = rng.random(200), rng.random(200)
        z = ex.a * x + ex.b * y
        d = np.minimum(np.abs(np.mod(z - 0.25 + 0.5, 1.0) - 0.5), np.abs(np.mod(z - 0.75 + 0.5, 1.0) - 0.5))
        keep = d > 1e-3
        x, y, z = x[keep], y[keep], z[keep]
        s = -ex.b * x + ex.a * y
        Un, Ut, rho, p, pz = ex.profiles(z)
        ph = np.exp(1j * ex.kappa * s)
        gx = np.real((ex.a * pz - ex.b * 1j * ex.kappa * p) * ph)          # ∇p = n p_z + t iκ p
        gy = np.real((ex.b * pz + ex.a * 1j * ex.kappa * p) * ph)
        ux, uy = ex.velocity(x, y)
        wx, wy = ex.velocity(x, y, "w")
        worst3 = max(worst3, float(np.abs(rho * (wx - ux) - gx).max()), float(np.abs(rho * (wy - uy) - gy).max()))
        eps = 1e-5                                                          # the equation inside the layers: L² (p_zz − κ² p)/ρ = −2π L sin 2πz
        pzp, pzm = ex.profiles(z + eps)[4], ex.profiles(z - eps)[4]
        res = ex.L**2 * ((pzp - pzm) / (2 * eps) - ex.kappa**2 * p) / rho + 2 * np.pi * ex.L * np.sin(2 * np.pi * z)
        worst3b = max(worst3b, float(np.abs(res).max()) / (2 * np.pi * ex.L))
    print("(S3) 点の値での ρ (w − u) − ∇p の最大：%.2e（1e-12 以下）。層の中の式の残差（相対。p_zz は中心差分）：%.2e（1e-5 以下）" % (worst3, worst3b))
    ok &= worst3 <= 1e-12 and worst3b <= 1e-5
    worst4n, worst4t = 0.0, 0.0                       # the first edition's (S4): two points shifted by ±1e-12 (recorded; see the docstring)
    w4a, w4b, w4c = 0.0, 0.0, 0.0
    zs = np.linspace(0.0, 1.0, 4001)
    for ratio in (1e3, 1e6):
        ex = ObliqueLayer((1, 2), 0.25, 0.75, ratio)
        allp = ex.profiles(zs)
        pmax, fmax = float(np.abs(allp[3]).max()), float(np.abs(allp[4] / allp[2]).max())
        for c in (0.25, 0.75):
            Unm, Utm, rm = ex.profiles(c - 1e-12)[:3]
            Unp, Utp, rp = ex.profiles(c + 1e-12)[:3]
            worst4n = max(worst4n, abs(Unm - Unp))
            heavy_t, light_t = (Utm, Utp) if rm > rp else (Utp, Utm)
            worst4t = max(worst4t, abs(abs(light_t / heavy_t) / ratio - 1.0))
            lo, hi = ex.profiles(np.nextafter(c, 0.0)), ex.profiles(c)
            w4a = max(w4a, abs(lo[3] - hi[3]) / pmax)
            w4b = max(w4b, abs(lo[4] / lo[2] - hi[4] / hi[2]) / fmax)
            ht, lt = (lo[1], hi[1]) if lo[2] > hi[2] else (hi[1], lo[1])
            w4c = max(w4c, abs(abs(lt / ht) / ratio - 1.0))
    print("(S4′) 界面の隣り合う浮動小数点数の 2 点：p の差 ÷ max|p| = %.2e（1e-12 以下）、p_z/ρ の差 ÷ max = %.2e（1e-12 以下）。記録：接線の比のずれ %.2e" % (w4a, w4b, w4c))
    print("      第 1 版の (S4)（±1e-12 ずらした 2 点。記録）：法線の差 %.2e、接線の比のずれ %.2e（第 1 版の線 1e-8 は外れ：試験の作り方の誤り）" % (worst4n, worst4t))
    ok &= w4a <= 1e-12 and w4b <= 1e-12
    print("自己試験：" + ("全て通った" if ok else "通らない項目がある（この参照解は使わない）"))
    return ok


if __name__ == "__main__":
    import sys
    if "--cut" in sys.argv:
        cut_test()
    elif "--mass" in sys.argv:
        mass_test()
    else:
        self_test()
