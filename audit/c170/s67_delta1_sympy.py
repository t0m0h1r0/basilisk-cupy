"""S-δ1（#640）の独立の確かめ：周期・一様の CCD の 2×2 の塊の連立を sympy で解き、κ₁・κ₂・κ₂−κ₁² の式を照らす。定数はライブラリ `ccd.py` の `ALPHA1, A1, B1, BETA2, A2, B2`。
D の導出は見ていない（式の主張だけを照らす）。"""
import sympy as sp
th = sp.symbols('theta', real=True); c, s = sp.cos(th), sp.sin(th)
al, B1, be, B2 = sp.Rational(7, 16), sp.Rational(1, 16), sp.Rational(-1, 8), sp.Rational(-9, 8)
A1, A2 = sp.Rational(15, 16), sp.Integer(3)
M = sp.Matrix([[1 + 2 * al * c, -2 * sp.I * B1 * s], [-2 * sp.I * B2 * s, 1 + 2 * be * c]])
rhs = sp.Matrix([2 * sp.I * A1 * s, 2 * A2 * (c - 1)])
sol = sp.simplify(M.LUsolve(rhs)); k1 = sp.simplify(sol[0] / sp.I); k2 = sp.simplify(-sol[1]); q = 2 * c ** 2 + 20 * c + 23
print("κ1 − 9s(c+4)/q =", sp.simplify(k1 - 9 * s * (c + 4) / q))
print("κ2 − 3(1−c)(19+11c)/q =", sp.simplify(k2 - 3 * (1 - c) * (19 + 11 * c) / q))
print("κ2−κ1² − 15(1−c)⁴/q² =", sp.simplify(k2 - k1 ** 2 - 15 * (1 - c) ** 4 / q ** 2))
x = sp.symbols('x')
print("恒等式 3(19+11x)q − 81(1+x)(x+4)² − 15(1−x)³ =", sp.expand(3 * (19 + 11 * x) * (2 * x ** 2 + 20 * x + 23) - 81 * (1 + x) * (x + 4) ** 2 - 15 * (1 - x) ** 3))
print("q の x ∈ [−1,1] での最小（頂点 x = −5 は外）：q(−1) =", (2 * x ** 2 + 20 * x + 23).subs(x, -1), "＝", "（q は x で単調増加：導関数 4x+20 > 0）")
sn2 = 1 - x ** 2
w1 = sp.Rational(3, 2) * sp.sqrt(sn2) / (1 + x / 2); w2 = 2 * sp.Rational(6, 5) * (1 - x) / (1 + x / 5)
print("Padé4 の対：κ2−κ1² − 3(1−c)³/((5+c)(2+c)²) =", sp.simplify(w2 - w1 ** 2 - 3 * (1 - x) ** 3 / ((5 + x) * (2 + x) ** 2)))
w1 = (sp.Rational(14, 9) * sp.sqrt(sn2) + sp.Rational(1, 9) * sp.sqrt(sn2) * x) / (1 + sp.Rational(2, 3) * x)
w2 = (2 * sp.Rational(12, 11) * (1 - x) + sp.Rational(3, 22) * (1 - (2 * x ** 2 - 1))) / (1 + sp.Rational(4, 11) * x)
print("Padé6（Lele）の対：κ2−κ1² =", sp.factor(sp.simplify(w2 - w1 ** 2)))
print("小さい θ：15(1−c)⁴/q² ≈ θ⁸/", sp.Rational(1) / (sp.Rational(15, 16) / 45 ** 2))
