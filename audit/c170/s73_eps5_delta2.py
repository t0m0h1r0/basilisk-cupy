"""S-ε1 の独立の確かめ（続き）：命題 ε-5 の例の代数・節点の入る時の整合、および S-δ2 の足し：別々のコンパクト差分の対は「両隣の持ち上げた変数だけの流束」を持つか。"""
import sympy as sp
R = sp.Rational
th, k = sp.symbols('theta kappa')
H = sp.Matrix([[1 + k + th ** 3 / 3 - th / 12, R(1, 8) - k - th ** 2 / 2 - th ** 3 / 3 + th / 12],
               [R(1, 8) - k - th ** 2 / 2 - th ** 3 / 3 + th / 12, R(1, 4) + k + 11 * th / 12 + th ** 2 + th ** 3 / 3]])
t = sp.Matrix([-th, 1 + th]); d = sp.Matrix([-1, 1])
print("ε-5：∂H_g/∂θ − (t tᵀ − d dᵀ/12) =", sp.simplify(H.diff(th) - (t * t.T - d * d.T / 12)))
print("  det H(0) =", sp.factor(H.subs(th, 0).det()), "（κ > −5/32 で正）、κ = 1/8：H(0) =", H.subs({th: 0, k: R(1, 8)}).tolist())
e = sp.Matrix([[-1, 2]]); E = sp.Matrix.vstack(sp.eye(2), e)
big = sp.diag(1, H.subs(th, 0))                     # h ⊕ H_g(0)
print("  節点が入る時：H_g(1) − Eᵀ(h ⊕ H_g(0))E =", sp.simplify(H.subs(th, 1) - E.T * big * E), "（κ に依らず 0 か）")
# ε-5 の率：M = ρH(X)、u̇ = −U H⁻¹Q u：Ė（E = ½uᵀMu）= ½ρU uᵀ(∂H/∂X − (Q+Qᵀ))u（D の文書の式は ½ が無い）
Q = sp.Matrix(2, 2, sp.symbols('q11 q12 q21 q22')); Hs = sp.Matrix(2, 2, sp.symbols('h11 h12 h12 h22')); Hd = sp.Matrix(2, 2, sp.symbols('d11 d12 d12 d22')); u = sp.Matrix(sp.symbols('u1 u2'))
rho, U = sp.symbols('rho U')
Edot = (u.T * (rho * Hs) * (-U * Hs.inv() * Q * u))[0] + R(1, 2) * (u.T * (rho * U * Hd) * u)[0]
claim = R(1, 2) * rho * U * (u.T * (Hd - (Q + Q.T)) * u)[0]
print("  Ė − ½ρU uᵀ(∂H/∂X − (Q+Qᵀ))u =", sp.simplify(sp.expand(Edot - claim)), "｜D の式（½ なし）との差 =", sp.simplify(sp.expand(Edot - rho * U * (u.T * (Hd - (Q + Q.T)) * u)[0])) != 0)
# S-δ2：別々の Padé の第 1 階：両隣の (u, z¹) だけの流束 û_{i+½} が在るか（z¹_i − (û_{i+½} − û_{i−½}) = κ r¹_i）
um2, um1, u0, up1, up2, zm, z0, zp = sp.symbols('um2 um1 u0 up1 up2 zm z0 zp')
def test(alpha, a, b, name):
    # r_i = z_i + α(z_{i−1} + z_{i+1}) − a/2 (u_{i+1} − u_{i−1}) − b/4 (u_{i+2} − u_{i−2})
    r = z0 + alpha * (zm + zp) - a / 2 * (up1 - um1) - b / 4 * (up2 - um2)
    c0, c1, kap = sp.symbols('c0 c1 kap')
    # 両隣だけ：û_{i+½} = c0(u_i + u_{i+1}) + c1(z_i − z_{i+1})（対称な面の値）
    uh_p = c0 * (u0 + up1) + c1 * (z0 - zp); uh_m = c0 * (um1 + u0) + c1 * (zm - z0)
    eq = sp.Poly(sp.expand(z0 - (uh_p - uh_m) - kap * r), um2, um1, u0, up1, up2, zm, z0, zp).coeffs()
    sol = sp.solve(eq, [c0, c1, kap], dict=True)
    print("  %s：両隣の (u, z¹) だけの流束 → %s" % (name, sol if sol else "無い"))
    # 4 節点の u を許す：û = c0(u_i+u_{i+1}) + c2(u_{i−1}+u_{i+2}) + c1(z_i − z_{i+1})
    c2 = sp.symbols('c2'); uh_p = c0 * (u0 + up1) + c2 * (um1 + up2) + c1 * (z0 - zp); uh_m = c0 * (um1 + u0) + c2 * (um2 + up1) + c1 * (zm - z0)
    eq = sp.Poly(sp.expand(z0 - (uh_p - uh_m) - kap * r), um2, um1, u0, up1, up2, zm, z0, zp).coeffs()
    sol = sp.solve(eq, [c0, c2, c1, kap], dict=True); print("  %s：u を 4 節点（i−1…i+2）まで許す → %s" % (name, sol if sol else "無い"))
test(R(1, 4), R(3, 2), 0, "Padé 4 次（α=1/4, a=3/2, b=0）")
test(R(1, 3), R(14, 9), R(1, 9), "Padé 6 次（Lele：α=1/3, a=14/9, b=1/9）")
