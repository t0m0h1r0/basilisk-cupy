"""S-δ5（#640：D が主。C の独立の確かめ）：命題 δ5-1（2 行目 r²_i の 4/3 倍が、ĝ の差）・δ5-2（散逸 −Σu z² = Σ(z¹)² + Σρ²）。方式の名：CCD（ライブラリの周期・一様の内部の連立）。
δ5-1 は、私が先に導いた：ĝ_{i+½} = a(u_{i+1}−u_i) + b(z¹_i+z¹_{i+1}) + c(z²_{i+1}−z²_i) として、z²_i − (ĝ_{i+½} − ĝ_{i−½}) = κ r²_i の係数合わせ：κ = 4/3、a = 4、b = −3/2、c = 1/6。"""
import sys, numpy as np, sympy as sp
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices, PERIODIC
R = sp.Rational
# δ5-1：記号で
um, u0, up, z1m, z10, z1p, z2m, z20, z2p = sp.symbols('um u0 up z1m z10 z1p z2m z20 z2p')
r2 = z20 - R(1, 8) * (z2m + z2p) + R(9, 8) * (z1p - z1m) - 3 * (up - 2 * u0 + um)
g = lambda ua, ub, z1a, z1b, z2a, z2b: 4 * (ub - ua) - R(3, 2) * (z1a + z1b) + R(1, 6) * (z2b - z2a)
gp = g(u0, up, z10, z1p, z20, z2p); gm = g(um, u0, z1m, z10, z2m, z20)
print("δ5-1：z²_i − (ĝ_{i+½} − ĝ_{i−½}) − (4/3) r²_i =", sp.expand(z20 - (gp - gm) - R(4, 3) * r2))
# 係数合わせ（私の導出）：a, b, c, κ を未知として解く
a, b, c, k = sp.symbols('a b c k')
gpp = a * (up - u0) + b * (z10 + z1p) + c * (z2p - z20); gmm = a * (u0 - um) + b * (z1m + z10) + c * (z20 - z2m)
eq = sp.Poly(sp.expand(z20 - (gpp - gmm) - k * r2), um, u0, up, z1m, z10, z1p, z2m, z20, z2p).coeffs()
print("  係数合わせの解：", sp.solve(eq, [a, b, c, k], dict=True))
# δ5-2：ρ の記号の式・乱数の場での恒等式
th = sp.symbols('theta', real=True); cs = sp.cos(th); q = 2 * cs ** 2 + 20 * cs + 23; k2 = 3 * (1 - cs) * (19 + 11 * cs) / q
rho_hat = sp.sqrt(15) * (R(11, 45) * (2 * cs - 2) - R(29, 135) * (-k2) - R(2, 135) * (2 * cs) * (-k2))      # u → 1、z² → −κ₂、(z²_{i−1}+z²_{i+1}) → 2c(−κ₂)
print("δ5-2：ρ̂(θ)² − 15(1−c)⁴/q² =", sp.simplify(sp.expand(rho_hat ** 2) - 15 * (1 - cs) ** 4 / q ** 2))
n = 24; rng = np.random.default_rng(3)
D1, D2 = [np.asarray(x, float) for x in ccd_matrices(n, 1.0, PERIODIC, PERIODIC)[:2]]
u = rng.normal(size=n); z1 = D1 @ u; z2 = D2 @ u; sh = lambda v, s: np.roll(v, -s)
rho = np.sqrt(15) * (11 / 45 * (sh(u, 1) - 2 * u + sh(u, -1)) - 29 / 135 * z2 - 2 / 135 * (sh(z2, -1) + sh(z2, 1)))
print("  乱数の場（n = 24・ライブラリの D₁・D₂）：−Σ u z² = %.10f、Σ(z¹)² + Σρ² = %.10f、差 %.1e" % (-(u * z2).sum(), (z1 ** 2).sum() + (rho ** 2).sum(), abs(-(u * z2).sum() - (z1 ** 2).sum() - (rho ** 2).sum())))
# 1 次式の係数は 1 つに決まるか：ρ の一般の形 √15[α₁Δ²u + α₂z² + α₃(z²_{i−1}+z²_{i+1})] で、恒等式が成り立つ (α₁, α₂, α₃) の個数（符号を除く）：記号 |ρ̂|² = R の解を数値で
from scipy.optimize import least_squares
thv = np.linspace(0.05, np.pi, 40); cv = np.cos(thv); qv = 2 * cv ** 2 + 20 * cv + 23; k2v = 3 * (1 - cv) * (19 + 11 * cv) / qv; Rv = 15 * (1 - cv) ** 4 / qv ** 2
f = lambda p: np.abs(np.sqrt(15) * (p[0] * (2 * cv - 2) + p[1] * k2v + p[2] * 2 * cv * k2v)) ** 2 - Rv
sols = []
for sd in range(60):
    p0 = np.random.default_rng(sd).normal(size=3); s = least_squares(f, p0, xtol=1e-14, ftol=1e-14)
    if np.abs(s.fun).max() < 1e-9: sols.append(np.round(np.sign(s.x[0]) * s.x, 5))
sols = np.unique(np.array(sols), axis=0); print("  |ρ̂|² = R を満たす実数の (α₁, α₂, α₃)（符号を除く：α₁ > 0 に揃える）：", sols.tolist())
