"""S-α1b（#640：D が主。C の独立の自前の計算：D の式・数を見る前に）：流入に Dirichlet・流出に外挿（ライブラリの `extrapolate`）の CCD の `D₁`：−D₁ の固有値の実部と、外挿の端の反射率。
方式の名：CCD（ライブラリの `ccd_matrices(n, 1, "dirichlet", "extrapolate")`：1 次元・一様・データ 0）。移流 u_t = −D₁u（右向き）。"""
import sys, numpy as np, scipy.linalg as sl
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices
print("=== −D₁ の固有値：最大の実部 × n、核・Jordan、‖exp(−tD₁)‖（過渡）")
for n in (16, 32, 64, 128, 256):
    D1 = np.asarray(ccd_matrices(n, 1.0, "dirichlet", "extrapolate")[0], float); w = np.linalg.eigvals(-D1)
    re = w.real.max(); k = np.argmax(w.real)
    gs = [np.linalg.norm(sl.expm(-t * D1), 2) for t in (n / 4, n, 4 * n)]
    sv = np.linalg.svd(D1, compute_uv=False)
    print("  n=%3d：max Re λ(−D₁) = %+.3e（× n = %+.4f）、そのときの Im = %+.3f、min|Re| = %+.2e、σ_min(D₁) = %.2e、‖exp(−tD₁)‖₂（t = n/4, n, 4n）= %s" % (n, re, re * n, w[k].imag, w.real.min(), sv[-1], np.round(gs, 2)))
print("=== 外挿の端の反射：固有ベクトルの本体を 2 つの進む波で当てる（実根）。|R|² = |b|²|v_g(θ₂)|/(|a|²v_g(θ₁))（外挿の端＝右）")
kap = lambda t: 9 * np.sin(t) * (np.cos(t) + 4) / (2 * np.cos(t) ** 2 + 20 * np.cos(t) + 23)
th = np.linspace(1e-6, np.pi, 2000001); kv = kap(th); imax = np.argmax(kv); thmax = th[imax]
vg = lambda t: (kap(t + 1e-6) - kap(t - 1e-6)) / 2e-6
for n in (128, 256):
    D1 = np.asarray(ccd_matrices(n, 1.0, "dirichlet", "extrapolate")[0], float); w, V = np.linalg.eig(D1)   # D₁ v = λ v、λ ≈ iΩ + 小さい実部
    print("  n=%d" % n)
    for Om in (0.3, 0.8, 1.2, 1.54, 1.84, 2.0):
        k = np.argmin(abs(w.imag - Om) + 5 * abs(w.real)); Omk = w[k].imag; v = V[:, k]
        def root(a, b):
            for _ in range(60):
                m = 0.5 * (a + b)
                if (kap(a) - Omk) * (kap(m) - Omk) <= 0: b = m
                else: a = m
            return 0.5 * (a + b)
        t1 = th[:imax][np.argmin(abs(kv[:imax] - Omk))]; t2 = th[imax:][np.argmin(abs(kv[imax:] - Omk))]
        t1 = root(max(t1 - 1e-4, 1e-9), min(t1 + 1e-4, thmax)); t2 = root(max(t2 - 1e-4, thmax), min(t2 + 1e-4, np.pi))
        j = np.arange(25, n - 25); A = np.column_stack([np.exp(1j * t1 * j), np.exp(1j * t2 * j)]); coef = np.linalg.lstsq(A, v[j], rcond=None)[0]
        fit = np.linalg.norm(A @ coef - v[j]) / np.linalg.norm(v[j]); a, b = coef
        print("    Ω = %.4f（Re λ = %+.2e）：残り %.1e、|b/a|² = %.4f、|R|²（外挿の端）= %.4f" % (Omk, w[k].real, fit, abs(b / a) ** 2, abs(b) ** 2 * abs(vg(t2)) / (abs(a) ** 2 * vg(t1))))

print("=== 追加：実部が正の固有値の数／向きを逆（流入に外挿・流出に Dirichlet）の最大の実部")
for n in (32, 64, 128, 256):
    D1 = np.asarray(ccd_matrices(n, 1.0, "dirichlet", "extrapolate")[0], float); w = np.linalg.eigvals(-D1)
    D2 = np.asarray(ccd_matrices(n, 1.0, "extrapolate", "dirichlet")[0], float); w2 = np.linalg.eigvals(-D2)
    print("  n=%d：Re > 1e-9 の固有値の数 %d（n/4 = %d）、最大の Re × n = %.4f｜逆向き：最大の Re = %+.3f（Re > 1e-9 の数 %d）" % (n, int((w.real > 1e-9).sum()), n // 4, w.real.max() * n, w2.real.max(), int((w2.real > 1e-9).sum())))
