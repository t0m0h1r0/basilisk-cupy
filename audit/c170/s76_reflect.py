"""S-α1 の反射率の 1 点（#640：B 7704117678 の (2)）：Dirichlet の閉じ方の D₁（n = 128・h = 1）の、単位の計量でのエネルギーの反射率 |R|² = |b|²|v_g(θ′)|/(|a|²v_g(θ))。
D₁ の固有ベクトル（固有値 iΩ）の、壁から離れた本体（j ∈ [25, n−25]）を、2 つの進む波 a e^{iθ₁j} + b e^{iθ₂j}（κ₁(θ) = Ω の 2 根：θ₁ は群速度 > 0、θ₂ は群速度 < 0）で当てる。
本体の振幅は、右の壁の入射（θ₁）と反射（θ₂）：群速度の重み付きの比が |R|²。D の数（κ = 0.06・0.80・1.54・1.84・2.07 で 0.3745・0.2991・0.1332・0.0850・0.2729）は、私の計算の後に照らす。"""
import sys, numpy as np
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices, DIRICHLET
n = 128; D1 = np.asarray(ccd_matrices(n, 1.0, DIRICHLET, DIRICHLET)[0], float)
kap = lambda t: 9 * np.sin(t) * (np.cos(t) + 4) / (2 * np.cos(t) ** 2 + 20 * np.cos(t) + 23)
th = np.linspace(1e-6, np.pi, 2000001); kv = kap(th); imax = np.argmax(kv); thmax = th[imax]
vg = lambda t: (kap(t + 1e-6) - kap(t - 1e-6)) / 2e-6
w, V = np.linalg.eig(D1)
rows = []
for Om in (0.06, 0.40, 0.80, 1.20, 1.54, 1.84, 2.07):
    k = np.argmin(abs(w - 1j * Om)); Omk = w[k].imag; v = V[:, k]
    # 2 根
    t1 = th[:imax][np.argmin(abs(kv[:imax] - Omk))]; t2 = th[imax:][np.argmin(abs(kv[imax:] - Omk))]
    # 精密化（2 分法）
    def root(a, b):
        for _ in range(60):
            m = 0.5 * (a + b)
            if (kap(a) - Omk) * (kap(m) - Omk) <= 0: b = m
            else: a = m
        return 0.5 * (a + b)
    t1 = root(max(t1 - 1e-5, 1e-9), min(t1 + 1e-5, thmax)); t2 = root(max(t2 - 1e-5, thmax), min(t2 + 1e-5, np.pi))
    j = np.arange(25, n - 25)
    A = np.column_stack([np.exp(1j * t1 * j), np.exp(1j * t2 * j)]); coef, res, *_ = np.linalg.lstsq(A, v[j], rcond=None)
    fit = np.linalg.norm(A @ coef - v[j]) / np.linalg.norm(v[j])
    a, b = coef; R2 = abs(b) ** 2 * abs(vg(t2)) / (abs(a) ** 2 * vg(t1))
    rows.append((Omk, t1, t2, fit, R2))
    print("Ω = %.4f：θ₁ = %.4f（v_g = %+.3f）、θ₂ = %.4f（v_g = %+.3f）、本体の当て方の残り %.1e、|b/a|² = %.4f、|R|²（右の壁）= %.4f、その逆数（左の壁）= %.3f" % (Omk, t1, vg(t1), t2, vg(t2), fit, abs(b / a) ** 2, R2, 1 / R2))
