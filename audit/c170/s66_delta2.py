"""S-δ2（#640：C が主）：CCD（ライブラリの周期・一様の `D₁`・`D₂`）と、別々のコンパクト差分の対（Padé：Lele の 3 重対角 6 次の対／4 次の対）の記号の比べ。
方式の名：CCD（1 階・2 階を 1 つの陰な連立で解く物）＝ライブラリの `ccd_matrices` の周期・一様／比較の模型＝Lele の 3 重対角の対（別々の連立）。
D の S-δ1 の式は見ていない（主の側が結果を出すまで見ない：その 139）。記号は ω₁(θ)（D₁ の固有値 = i ω₁）・ω₂(θ)（D₂ の固有値 = −ω₂ ≤ 0 の側）で、h = 1。"""
import sys, numpy as np
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices, PERIODIC
n = 4096; th = 2 * np.pi * np.arange(n) / n
D1m, D2m = ccd_matrices(n, 1.0, PERIODIC, PERIODIC)[:2] if n <= 1024 else (None, None)
n = 512; th = 2 * np.pi * np.arange(n) / n
D1m, D2m = [np.asarray(x, float) for x in ccd_matrices(n, 1.0, PERIODIC, PERIODIC)[:2]]
# 記号：循環行列の先頭行の FFT（eigenvalue of shift k：e^{iθk}）
def symbol(M):
    r = M[0]; k = np.arange(n); k = np.where(k > n // 2, k - n, k)
    return np.array([(r * np.exp(1j * t * k)).sum() for t in th])
S1c, S2c = symbol(D1m), symbol(D2m)
w1c, w2c = S1c.imag, -S2c.real           # D₁ の記号 = i w1、D₂ の記号 = −w2
print("CCD：|Re S1| 最大 %.1e（歪対称）、|Im S2| 最大 %.1e（対称）" % (abs(S1c.real).max(), abs(S2c.imag).max()))
def lele(alpha1, a1, b1, alpha2, a2, b2):
    w1 = (a1 * np.sin(th) + 0.5 * b1 * np.sin(2 * th)) / (1 + 2 * alpha1 * np.cos(th))
    w2 = (2 * a2 * (1 - np.cos(th)) + 0.5 * b2 * (1 - np.cos(2 * th))) / (1 + 2 * alpha2 * np.cos(th))
    return w1, w2
L6 = lele(1 / 3, 14 / 9, 1 / 9, 2 / 11, 12 / 11, 3 / 11)     # 第 1 階 α=1/3, a=14/9, b=1/9（6 次）；第 2 階 α=2/11, a=12/11, b=3/11（6 次）
L4 = lele(1 / 4, 3 / 2, 0.0, 1 / 10, 6 / 5, 0.0)              # 第 1 階 α=1/4, a=3/2（4 次）；第 2 階 α=1/10, a=6/5（4 次）
sets = {"CCD": (w1c, w2c), "Padé6 対": L6, "Padé4 対": L4}
exact1, exact2 = th, th ** 2
def lead(w, p, k):   # 誤差 w − th^p の主要部：w(θ) − θ^p ≈ c θ^k：小さい θ で c = (w − θ^p)/θ^k
    t = np.array([0.1, 0.15, 0.2]); i = [np.argmin(abs(th - x)) for x in t]
    out = [(w[j] - th[j] ** p) / th[j] ** k for j in i]; return out
print("\n〔次数と主要部〕θ≈0.1,0.15,0.2 での (ω − θ^p)/θ^k（k が次数+1 のとき一定に近い）")
for name, (a, b) in sets.items():
    # 次数を、θ = 0.1 と 0.2 の誤差の比から
    e = lambda w, p, x: abs(w[np.argmin(abs(th - x))] - x ** p)
    x1, x2 = th[np.argmin(abs(th - 0.2))], th[np.argmin(abs(th - 0.4))]
    o1 = np.log2(e(a, 1, x2) / e(a, 1, x1)); o2 = np.log2(e(b, 2, x2) / e(b, 2, x1))
    print("  %-9s D₁ の誤差の冪 %.2f（次数 = 冪 − 1）、D₂ の誤差の冪 %.2f（次数 = 冪 − 2）" % (name, o1, o2))
print("\n〔解像度：相対誤差 1e-3 を超える最初の θ（D₁・D₂）、θ=π/2 での相対誤差〕")
for name, (a, b) in sets.items():
    r1 = abs(a / np.where(th == 0, 1, th) - 1)[1:n // 2]; r2 = abs(b / np.where(th == 0, 1, th ** 2) - 1)[1:n // 2]
    f1 = th[1:n // 2][np.argmax(r1 > 1e-3)]; f2 = th[1:n // 2][np.argmax(r2 > 1e-3)]
    j = np.argmin(abs(th - np.pi / 2)); print("  %-9s D₁ %.2f D₂ %.2f｜π/2 で D₁ %.1e D₂ %.1e｜θ=π での ω₁ %.2f（0 なら不感）・ω₂ %.2f（正確値 π² = 9.87）" % (name, f1, f2, abs(a[j] / th[j] - 1), abs(b[j] / th[j] ** 2 - 1), a[n // 2], b[n // 2]))
print("\n〔最大値（剛性・CFL）〕max ω₁、max ω₂")
for name, (a, b) in sets.items(): print("  %-9s max ω₁ %.3f（θ=%.2f）　max ω₂ %.3f" % (name, a.max(), th[np.argmax(a)], b.max()))
print("\n〔整合：ω₂ − ω₁²（= −D₂ − D₁ᵀD₁ の記号）の符号・小さい θ での主要部・最小値〕")
for name, (a, b) in sets.items():
    d = b - a ** 2; j = np.argmin(abs(th - 0.2)); jj = np.argmin(abs(th - 0.4))
    kk = np.log2(abs(d[jj]) / abs(d[j]))
    print("  %-9s 最小 %.3e（θ=%.2f）、最大 %.3f、θ=0.2 で %.3e、θ=0.4 で %.3e（冪 %.2f）、負になる θ の数 %d" % (name, d.min(), th[np.argmin(d)], d.max(), d[j], d[jj], kk, int((d < -1e-12).sum())))
print("\n〔暗黙の連立の条件数（記号の最小固有値の大きさ）〕")
d1 = lambda al: 1 + 2 * al * np.cos(th)
print("  Padé6 第 1 階の分母 1+(2/3)cosθ の最小 %.3f／第 2 階 1+(4/11)cosθ の最小 %.3f／Padé4 第 1 階 %.3f・第 2 階 %.3f" % ((d1(1 / 3)).min(), (d1(2 / 11)).min(), d1(1 / 4).min(), d1(1 / 10).min()))
print("  CCD は 2×2 の塊（f′・f″）：ライブラリの塊の記号を、下で直接測る")
print("\n〔局所性：D₁ の有効な台の裾の比（隣のセル同士）〕")
for name, M in (("CCD D₁", D1m), ("CCD D₂", D2m)):
    r = np.abs(M[n // 2])[n // 2 + 1:n // 2 + 12]; print("  %-8s" % name, " ".join("%.2e" % x for x in r), " 比 %.3f" % (r[8] / r[7]))
# Lele の有効な台
for name, (al, key) in (("Padé6 D₁", (1 / 3, 1)), ("Padé6 D₂", (2 / 11, 2)), ("Padé4 D₁", (1 / 4, 1)), ("Padé4 D₂", (1 / 10, 2))):
    w = (L6 if "6" in name else L4)[key - 1]
    sym = (1j * w if key == 1 else -w).astype(complex); row = np.fft.ifft(sym).real if key == 2 else None
    row = np.fft.ifft(sym); r = np.abs(row)[1:12]
    print("  %-8s" % name, " ".join("%.2e" % x for x in r), " 比 %.3f" % (r[8] / r[7]))

print("\n〔CCD の 2×2 の塊の記号〕M(θ) = [[1+2α cosθ, −2i B₁ sinθ], [−2i B₂ sinθ, 1+2β cosθ]]（h=1。α=7/16, B₁=1/16, β=−1/8, B₂=−9/8：ライブラリの定数）")
al, B1, be, B2 = 7 / 16, 1 / 16, -1 / 8, -9 / 8
sv = []
for t in th:
    M = np.array([[1 + 2 * al * np.cos(t), -2j * B1 * np.sin(t)], [-2j * B2 * np.sin(t), 1 + 2 * be * np.cos(t)]]); s = np.linalg.svd(M, compute_uv=False); sv.append((s.min(), s.max(), np.linalg.det(M)))
sv = np.array(sv); print("  最小特異値の最小 %.3f（θ=%.2f）、最大特異値の最大 %.3f、条件数の最大 %.2f、|det| の最小 %.3f" % (sv[:, 0].min(), th[np.argmin(sv[:, 0])], sv[:, 1].max(), (sv[:, 1] / sv[:, 0]).max(), abs(sv[:, 2]).min()))
print("  Padé6 第 1 階の分母の比 max/min = %.2f、第 2 階 = %.2f、Padé4：%.2f・%.2f" % ((d1(1/3)).max() / d1(1/3).min(), d1(2/11).max() / d1(2/11).min(), d1(1/4).max() / d1(1/4).min(), d1(1/10).max() / d1(1/10).min()))
# 主要な誤差の係数
for name, (a, b) in sets.items():
    j = np.argmin(abs(th - 0.2)); x = th[j]
    print("  %-9s (ω₁ − θ)/θ^7 = %+.4f、(ω₂ − θ²)/θ^8 = %+.4f（θ=0.2）" % (name, (a[j] - x) / x ** 7, (b[j] - x ** 2) / x ** 8))
