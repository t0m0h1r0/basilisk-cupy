"""S-γ0（#640：D が主。C は抜き取り）：D の表の行を、私の記号の式で別に確かめる。κ₁・κ₂ は S-δ1 の式（sympy で確認済み）。方式の名：(A) CCD の D₁（周期）／(B)(C2) CCD から導いた面の作用素（T₄・T₆）。周期・一様・記号だけ。"""
import sys, numpy as np
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices, PERIODIC
th = np.linspace(1e-6, np.pi, 400001); c, s = np.cos(th), np.sin(th); q = 2 * c ** 2 + 20 * c + 23
k1 = 9 * s * (c + 4) / q; k2 = 3 * (1 - c) * (19 + 11 * c) / q; s2 = np.sin(th / 2)
T4 = 1 + k2 / 24; T6 = 15 / 8 - 7 / 16 * k1 / np.tan(th / 2) - k2 / 32
print("T₄ の範囲 [%.4f, %.4f]（D：[1, 1.4]）、T₆ の範囲 [%.4f, %.4f]（D：[1, 1.575]）" % (T4.min(), T4.max(), T6.min(), T6.max()))
print("θ = π：κ₁ = %.1e、κ₂ − κ₁² = %.4f（D：48/5 = %.4f）、面の勾配の記号の大きさ 2 sin(θ/2)T：T₄ %.3f（D：2.80）・T₆ %.3f（D：3.15）" % (k1[-1], (k2 - k1 ** 2)[-1], 48 / 5, 2 * T4[-1], 2 * T6[-1]))
R4 = k2 - (2 * s2 * T4) ** 2; R6 = k2 - (2 * s2 * T6) ** 2
print("R = κ₂ − (2 sin(θ/2)T)²：T₄ の範囲 [%.3f, %.3f]（D：[0, 1.76]、半正定値か：%s）、T₆ の範囲 [%.3f, %.4f]（D：[−0.32, 0.006]）" % (R4.min(), R4.max(), bool(R4.min() > -1e-12), R6.min(), R6.max()))
for nm, R, k in (("R4", R4, 6), ("R6", R6, 8)):
    t = np.array([0.2, 0.4]); i = [np.argmin(abs(th - x)) for x in t]; print("  %s の小さい θ の冪（θ = 0.2→0.4）：%.2f（次数 %d の主要部なら θ^%d）、θ = 0.2 での値 %.3e" % (nm, np.log2(R[i[1]] / R[i[0]]), k, k, R[i[0]]))
print("  係数：R4/θ⁶ → %.5f（D：7/2880 = %.5f）、R6/θ⁸ → %.6f（D：1/13824 = %.6f）" % (R4[np.argmin(abs(th - 0.05))] / 0.05 ** 6, 7 / 2880, R6[np.argmin(abs(th - 0.3))] / 0.3 ** 8, 1 / 13824))
# (A) の勾配の核：2^d 次元（周期の D₁ の核は、θ ∈ {0, π}：n 偶数で 2）
for d, n in ((1, 8), (2, 8)):
    D1 = np.asarray(ccd_matrices(n, 1.0, PERIODIC, PERIODIC)[0], float)
    I = np.eye(n)
    G = D1.T if d == 1 else np.vstack([np.kron(D1, I).T, np.kron(I, D1).T]).T      # 発散 D = [D1⊗I, I⊗D1]、勾配 = Dᵀ：核は {p : Dᵀp = 0}
    M = D1.T if d == 1 else np.vstack([np.kron(D1, I), np.kron(I, D1)])             # (∇p) の成分：D1^{(x)}p と D1^{(y)}p が両方 0 になる p
    sv = np.linalg.svd(M, compute_uv=False); print("  (A) d = %d・n = %d：勾配（Dᵀ）の核の次元 = %d（D：2^d = %d）" % (d, n, int((sv < 1e-10).sum()) if d == 1 else n * n - int((sv > 1e-10).sum()), 2 ** d))
