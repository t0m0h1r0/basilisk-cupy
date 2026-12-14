"""S-ε1 の独立の確かめ：命題 ε-7（恒等式）・ε-8（有理数の Λ。記号で）。D の文書の式を、ライブラリの係数（ALPHA1=7/16, A1=15/16, B1=1/16, BETA2=−1/8, A2=3, B2=−9/8）から別に確かめる。
方式の名：CCD（周期・一様・1 次元の連立 𝒜z = ℬu を、持ち上げた変数 y = (u, z¹, z²) で）。"""
import sympy as sp
# ε-7：節点 i−1, i, i+1 の u, z1, z2 を独立の記号に
um, u0, up, z1m, z10, z1p, z2m, z20, z2p = sp.symbols('um u0 up z1m z10 z1p z2m z20 z2p')
r1 = z10 + sp.Rational(7, 16) * (z1m + z1p) - sp.Rational(1, 16) * (z2p - z2m) - sp.Rational(15, 16) * (up - um)
# û_{i+½} は節点 i, i+1 の量、û_{i−½} は節点 i−1, i の量
uhat_p = sp.Rational(1, 2) * (u0 + up) + sp.Rational(7, 30) * (z10 - z1p) + sp.Rational(1, 30) * (z20 + z2p)
uhat_m = sp.Rational(1, 2) * (um + u0) + sp.Rational(7, 30) * (z1m - z10) + sp.Rational(1, 30) * (z2m + z20)
print("ε-7：z1_i − (û_{i+½} − û_{i−½}) − (8/15) r1_i =", sp.expand(z10 - (uhat_p - uhat_m) - sp.Rational(8, 15) * r1))
# 1 次の場での û = 面の値：u = g x, z1 = g h, z2 = 0（h = 1, 節点 x_i = i, 面 x = i + ½）
g = sp.symbols('g'); i = 0
u_ = lambda k: g * k
uh = sp.Rational(1, 2) * (u_(0) + u_(1)) + sp.Rational(7, 30) * (g - g) + 0
print("1 次の場の上で û_{i+½} − g(i + ½) =", sp.simplify(uh - g * sp.Rational(1, 2)))
# ε-8：Q0 + ΛC + (ΛC)ᴴ = 0（記号）
th = sp.symbols('theta', real=True); E = sp.exp(sp.I * th)
c, s = sp.cos(th), sp.sin(th)
# r = C y（y = (u, z1, z2)）
C = sp.Matrix([[-sp.Rational(15, 8) * sp.I * s, 1 + sp.Rational(7, 8) * c, -sp.I * s / 8],
               [6 * (1 - c), sp.Rational(9, 4) * sp.I * s, 1 - c / 4]])
R = sp.Rational
L = {-1: sp.Matrix([[R(46, 15), -R(1, 25)], [-R(544, 375), R(2, 225)], [R(236, 1125), 0]]),
     0: sp.Matrix([[-R(32, 5), 0], [0, R(8, 75)], [-R(176, 375), 0]]),
     1: sp.Matrix([[R(46, 15), R(1, 25)], [R(544, 375), R(2, 225)], [R(236, 1125), 0]])}
Lth = sum((L[j] * sp.exp(sp.I * j * th) for j in L), sp.zeros(3, 2))
Q0 = sp.Matrix([[0, R(1, 2), 0], [R(1, 2), 0, 0], [0, 0, 0]])
H = Q0 + Lth * C + (Lth * C).H
H = H.applyfunc(lambda x: sp.simplify(sp.expand_trig(sp.expand(x.rewrite(sp.cos)))))
print("ε-8：Q0 + ΛC + (ΛC)ᴴ（記号、全ての θ）=", H.tolist())
import numpy as np
f = sp.lambdify(th, Q0 + Lth * C + (Lth * C).H, "numpy"); mx = max(np.abs(np.array(f(t), dtype=complex)).max() for t in np.linspace(0, 2 * np.pi, 41)); print("  数値（41 点）の最大 |成分| =", mx)
# 半幅 0 では無い：Λ₀ だけでは零にならない事
L0 = L[0]; H0 = Q0 + L0 * C + (L0 * C).H; f0 = sp.lambdify(th, H0, "numpy"); print("  Λ₀ だけ（半幅 0）の最大 |成分| =", max(np.abs(np.array(f0(t), dtype=complex)).max() for t in np.linspace(0, 2 * np.pi, 41)))
# c = 1/24：1 次の場の上の G：G = ½u_面² − c g²h²（定義：u_i z1_i = G_{i+½} − G_{i−½}、拘束の上で）。1 次の場の u = g x, z1 = g, z2 = 0 の上で、u_i z1_i の和
# u_i z1_i = g² i；G_{i+½} − G_{i−½} = ½g²((i+½)² − (i−½)²) = g² i ⇒ c は差に出ない（定数）：c は、G の定数部分で、境界の取り方で決まる：D の定義（面の値 û と G の差）で確かめる

# ---- c = 1/24：G の局所の 2 次形式を、恒等式から解き、1 次の場の上の G を読む ----
R = sp.Rational
names = {}
def Y(k):                                   # 節点 k のずれの (u, z1, z2)
    return [sp.Symbol('u%+d' % k), sp.Symbol('a%+d' % k), sp.Symbol('b%+d' % k)]
def rvec(k):                                # 節点 k のずれの (r1, r2)
    um_, z1m_, z2m_ = Y(k - 1); u0_, z10_, z20_ = Y(k); up_, z1p_, z2p_ = Y(k + 1)
    r1_ = z10_ + R(7, 16) * (z1m_ + z1p_) - R(1, 16) * (z2p_ - z2m_) - R(15, 16) * (up_ - um_)
    r2_ = z20_ - R(1, 8) * (z2m_ + z2p_) + R(9, 8) * (z1p_ - z1m_) - 3 * (up_ - 2 * u0_ + um_)
    return sp.Matrix([r1_, r2_])
y0 = sp.Matrix(Y(0))
dens = Y(0)[0] * Y(0)[1] + 2 * (y0.T * sum((L[j] * rvec(j) for j in (-1, 0, 1)), sp.zeros(3, 1)))[0]
nodes_G = lambda s: [s - 1, s, s + 1, s + 2]            # G_{i+½+s} が読む節点（面 s+½ の両隣とその外側 1 つずつ）
vars_G = [v for k in nodes_G(0) for v in Y(k)]
mons = [(a, b) for ai, a in enumerate(vars_G) for b in vars_G[ai:]]
coef = sp.symbols('g0:%d' % len(mons))
def Gform(s):
    sub = {v: Y(k + s)[idx] for k in nodes_G(0) for idx, v in enumerate(Y(k))}
    return sum(cf * a.subs(sub, simultaneous=True) * b.subs(sub, simultaneous=True) for cf, (a, b) in zip(coef, mons))
eq = sp.expand(Gform(0) - Gform(-1) - dens)
allv = sorted(eq.free_symbols - set(coef), key=str)
poly = sp.Poly(eq, *allv); eqs = [cf for cf in poly.coeffs()]
sol = sp.solve(eqs, coef, dict=True)
print("G の局所の 2 次形式の解（恒等式）：", "在る（自由度 %d）" % (len(coef) - len(sol[0]) if sol else -1) if sol else "無い")
if sol:
    Gs = Gform(0).subs(sol[0])
    free = sorted(Gs.free_symbols & set(coef), key=str)
    g_ = sp.Symbol('gg')
    lin = {}
    for k in nodes_G(0):
        u, a, b = Y(k); lin[u] = g_ * k; lin[a] = g_; lin[b] = 0
    Gl = sp.simplify(Gs.subs(lin))                       # 面 ½ の位置：u_面 = g/2
    cval = sp.simplify(R(1, 2) * (g_ / 2) ** 2 - Gl) / g_ ** 2
    print("1 次の場の上の G（節点 −1…2、面 ½）：G =", sp.simplify(Gl), "｜c = (½u_面² − G)/g² =", sp.simplify(cval), "（自由な係数が残れば、それに依るか：自由 %s）" % free[:3])
