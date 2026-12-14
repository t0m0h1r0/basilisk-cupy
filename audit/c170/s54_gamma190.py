"""D の順 190（#482 7684101703）の確かめ：定理 190-1 の γ（1 次の場の上のエネルギーの率）を、定義の式から数値で（質量 μ_i(t)・読みの位置 ξ_i(t) を C が組み、時間微分は中心差分）。
γ ＝ ½(Σ_W μ_i y_i²)′ − ½(F_上流 y_上流² − F_下流 y_下流²) + c Δ² (F_上流 − F_下流)、y ＝ 位置 − X（X ＝ 界面）。α₀・α₁（質量・1 次のモーメントの率の整合）も数える。
前の縁（重い側が上流＝左）。Δ ＝ 1・U ＝ 1。"""
import math, sys
import numpy as np
RH, RL, U = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0, 1.0, 1.0
def dens_int(a, b, xs, f=lambda x: 1.0):
    """∫_a^b ρ(x) w の数値積分用：ρ(x) ＝ RH（x < xs）・RL（x ≥ xs）。f は重み（区分多項式：Gauss で折れ目ごとに厳密）。"""
    pts = sorted(set([a, b] + ([xs] if a < xs < b else [])))
    tot = 0.0
    xg, wg = np.polynomial.legendre.leggauss(6)
    for p, q in zip(pts[:-1], pts[1:]):
        rho = RH if 0.5 * (p + q) < xs else RL
        for t, w in zip(xg, wg):
            x = 0.5 * (p + q) + 0.5 * (q - p) * t
            tot += rho * f(x) * 0.5 * (q - p) * w
    return tot
def b2(z):
    z = abs(z)
    return 0.75 - z * z if z <= 0.5 else (0.5 * (1.5 - z) ** 2 if z <= 1.5 else 0.0)
def hat(z):
    z = abs(z); return 1 - z if z <= 1 else 0.0
def breakpoints_integral(i, xs, kernel, support):
    """μ_i ＝ ∫ρ kernel(x − i)：kernel の折れ目（B₂：±½・±3/2、hat：0・±1）と界面で区切る。"""
    lo, hi = i - support, i + support
    knots = sorted(set([lo, hi] + [xs] + [i + k for k in kernel_knots(kernel)] if lo < xs < hi else [lo, hi] + [i + k for k in kernel_knots(kernel)]))
    knots = [k for k in knots if lo <= k <= hi]
    xg, wg = np.polynomial.legendre.leggauss(6); tot = 0.0
    for p, q in zip(knots[:-1], knots[1:]):
        if q - p < 1e-15: continue
        rho = RH if 0.5 * (p + q) < xs else RL
        for t, w in zip(xg, wg):
            x = 0.5 * (p + q) + 0.5 * (q - p) * t
            tot += rho * kernel(x - i) * 0.5 * (q - p) * w
    return tot
def kernel_knots(kernel):
    return (-1.5, -0.5, 0.5, 1.5) if kernel is b2 else (-1.0, 0.0, 1.0)
def masses(xs, kind, nodes):
    """μ_i と ξ_i（読みの位置）。kind：'exact'（セルの厳密な質量・重心）・'hat'・'b2'（読みは節点）。"""
    mu = np.zeros(len(nodes)); xi = np.zeros(len(nodes))
    for k, i in enumerate(nodes):
        if kind == 'exact':
            a, b = i - 0.5, i + 0.5
            m = dens_int(a, b, xs); c = dens_int(a, b, xs, lambda x: x); mu[k] = m; xi[k] = c / m
        else:
            ker, sup = (hat, 1.0) if kind == 'hat' else (b2, 1.5)
            mu[k] = breakpoints_integral(i, xs, ker, sup); xi[k] = i
    return mu, xi
def gamma(xs, kind, c, dt=1e-5):
    nodes = list(range(int(math.floor(xs)) - 4, int(math.floor(xs)) + 6))
    X = lambda t: xs + U * t
    def S(t):
        mu, xi = masses(xs + U * t, kind, nodes); return np.sum(mu * (xi - X(t)) ** 2), np.sum(mu), np.sum(mu * (xi - X(t)))
    Sp, Sm = S(dt), S(-dt)
    S2p = (Sp[0] - Sm[0]) / (2 * dt); S0p = (Sp[1] - Sm[1]) / (2 * dt); S1p = (Sp[2] - Sm[2]) / (2 * dt)
    # 窓の両端の面（左・右）：界面から ±4.5 の面。F ＝ ρ U（左は重い・右は軽い）
    yu, yd = (nodes[0] - 0.5) - xs, (nodes[-1] + 0.5) - xs
    Fu, Fd = RH * U, RL * U
    gam = 0.5 * S2p - 0.5 * (Fu * yu ** 2 - Fd * yd ** 2) + c * (Fu - Fd)
    a0 = 0.5 * (S0p - (Fu - Fd)); a1 = S1p - (Fu * yu - Fd * yd)
    return gam, a0, a1
if __name__ == "__main__":
    print("== 基の数 c：中心の差分 d_k から c ＝ 1/24 ＋ (1/6) Σ d_k k³（2 点：d_1 ＝ 1/2、4 次：d_1 ＝ 2/3・d_2 ＝ −1/12、6 次：d_1 ＝ 3/4・d_2 ＝ −3/20・d_3 ＝ 1/60）")
    for nm, d in (("2 点", {1: 0.5}), ("4 次", {1: 2 / 3, 2: -1 / 12}), ("6 次", {1: 3 / 4, 2: -3 / 20, 3: 1 / 60})):
        norm = sum(2 * k * v for k, v in d.items())
        # 数値：線形の場 u_j ＝ g (j + ½ − x_face)・エネルギーの流束 Φ_{i+½}（面 i+½ の左右にまたがる積の和）から c を読む
        g = 1.0
        def u(j): return g * (j + 0.5)         # 面 i+½ ＝ 0 の位置に、i ＝ 0 → u(−1)＝−½・u(0)＝½ …（面は j+½ と読む）
        Phi = 0.0
        for k, v in d.items():
            for j in range(k):
                Phi += v * u(0 - j) * u(0 - j + k) if False else 0.0
        # Φ_{i+½} ＝ F Σ_k d_k Σ_{j=0}^{k−1} u_{i−j} u_{i−j+k}、i ＝ −1（面 ＝ −½+½＝0 の位置）
        ii = -1; Phi = sum(v * sum(g * ((ii - j) + 0.5) * g * ((ii - j + k) + 0.5) for j in range(k)) for k, v in d.items())
        uface = 0.0
        c_num = -Phi / (g * g)                  # Φ ＝ F(½ u_面² − c g² Δ²)、u_面 ＝ 0（面の位置）
        c_formula = 1 / 24 + sum(v * k ** 3 for k, v in d.items()) / 6
        print("%s：Σ2k d_k ＝ %.3f、c（流束から数値）＝ %.6f、式 1/24 ＋ (1/6)Σd_k k³ ＝ %.6f" % (nm, norm, c_num, c_formula))
    for c, nm in ((1 / 8, "2 点（c ＝ 1/8）"), (1 / 24, "4 次（c ＝ 1/24）")):
        print("== γ ÷ ((ρ_h − ρ_l) U Δ²)（前の縁。基：%s）、ρ_h/ρ_l ＝ %g。界面の位置 x_s ＝ 0.5 ＋ θ（θ はセル内の位置）、α₀・α₁ ÷ (ρ_h−ρ_l)" % (nm, RH / RL))
        for kind in ("exact", "hat", "b2"):
            thetas = np.linspace(0.02, 0.98, 25); vals = []; a0s = []; a1s = []
            for th in thetas:
                g_, a0, a1 = gamma(10.0 + th - 0.5 + 0.5, kind, c)      # 界面 ＝ セル 10 の左端 9.5 から 10.5 まで：x_s ＝ 9.5 + th
                vals.append(g_ / ((RH - RL) * U)); a0s.append(a0 / ((RH - RL) * U)); a1s.append(a1 / ((RH - RL) * U))
            v = np.array(vals); th5 = (0.1, 0.3, 0.5, 0.7, 0.9)
            pick = [v[np.argmin(abs(thetas - t))] for t in th5]
            print("  %-5s：γ（θ ＝ 0.1・0.3・0.5・0.7・0.9）＝ %s | θ の平均 ＝ %.4f（式 c − 1/24 ＝ %.4f）| γ の範囲 [%.3f, %.3f] | max|α₀| ＝ %.1e max|α₁| ＝ %.1e" % (kind, " ".join("%+.4f" % p for p in pick), v.mean(), c - 1 / 24, v.min(), v.max(), np.abs(a0s).max(), np.abs(a1s).max()))
    # (あ) の式：前の縁 γ ＝ U(ρ_h−ρ_l)[cΔ² − ½(x_s − x_cm)²]
    print("== (あ) 厳密な重なり・重心の読み：γ ÷ ((ρ_h−ρ_l)UΔ²) と、式 c − ½(x_s − x_cm)² の比べ（x_cm ＝ 切れたセルの質量の重心）")
    for c in (1 / 8, 1 / 24):
        for th in (0.1, 0.3, 0.5, 0.7, 0.9):
            xs = 9.5 + th
            m = dens_int(10 - 0.5, 10 + 0.5, xs); xcm = dens_int(9.5, 10.5, xs, lambda x: x) / m
            g_, a0, a1 = gamma(xs, "exact", c)
            print("  c＝%.4f θ＝%.1f：γ ＝ %+.5f、式 ＝ %+.5f、差 ＝ %.1e（x_s − x_cm ＝ %+.4f）" % (c, th, g_ / ((RH - RL) * U), c - 0.5 * (xs - xcm) ** 2, abs(g_ / ((RH - RL) * U) - (c - 0.5 * (xs - xcm) ** 2)), xs - xcm))
