"""D の順 188（#482 7683643356）の確かめ：命題 188-4（4 点の対称な面の値＋2 点の散逸、流束 1 と ε：密度比 約 146 の境）の数と、定理 188-1（1 区間のエネルギーの式・必要性）・補題 188-2（中点則）。"""
import sys, math
import numpy as np
# ---------------- 命題 188-4：環・流束 1 が半分・ε が半分・全ての面が提供側の値（β=0）・4 点の対称な面の値
def K_ring(n, eps, beta=0.0):
    F = np.where(np.arange(n) < n // 2, 1.0, eps)      # 面 f（CV f → f+1）の流束
    T = np.zeros((n, n)); Mp = np.zeros((n, n))
    for f in range(n):
        L, R = f, (f + 1) % n; Lm, Rp = (f - 1) % n, (f + 2) % n
        w = np.zeros(n)
        w[L] += 7 / 12; w[R] += 7 / 12; w[Lm] -= 1 / 12; w[Rp] -= 1 / 12              # 4 点
        w[R] += -(0.5 - beta); w[L] += (0.5 - beta)                                     # 2 点の散逸 −(½−β)(u_R − u_L)
        T[R] += F[f] * w; T[L] -= F[f] * w
        Mp[R, R] += F[f]; Mp[L, L] -= F[f]
    return T - 0.5 * Mp, F
def lam_max(n, ratio, beta=0.0):
    K, F = K_ring(n, 1.0 / ratio, beta)
    return float(np.linalg.eigvalsh(0.5 * (K + K.T)).max())
def threshold(n, beta=0.0):
    lo, hi = 2.0, 2000.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if lam_max(n, mid, beta) > 1e-12: hi = mid
        else: lo = mid
    return hi
if __name__ == "__main__":
    print("== 命題 188-4：流束 1（半分）・ε（半分）の環、全ての面 β = 0、sym(K) の最大の固有値（丸めの床 ≈ 1e-15）")
    for n in (16, 64, 256):
        print("面 %d 個：" % n, " ".join("1/ε=%g：%.1e" % (r, lam_max(n, r)) for r in (10, 100, 140, 146, 150, 200, 1000)), "｜ 正になる最初の密度比（二分法・>1e-12）：%.2f" % threshold(n))
    root = 73 - math.sqrt(73 ** 2 - 1)
    print("2×2 の主小行列の境（D の式 144ε ≥ (1−ε)²）：ε = %.6f ＝ 密度比 %.3f" % (root, 1 / root))
    # 散逸の β を弱めた時（β = ¼）：境が動くか
    print("β = 1/4（散逸を半分）：正になる最初の密度比 面 64：%.2f" % threshold(64, 0.25), "｜ β = ½（散逸なし）：面 64：密度比 10 での最大固有値 %.2e" % lam_max(64, 10, 0.5))
