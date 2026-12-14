"""D 順 192 命題 192-3 の独立の確かめ（#482 7690850461）：分けた形 K = −(h/2)(D f + f D)・μ′ = −h D f に整合する質量の、核の最小。
f_m(X) = ρ_l + (ρ_h−ρ_l) s_m(X)（s ＝ 縁 X の前後のならした密度の割合）。h = U = 1。(D f)_j = Σ_k r_k f_{j+k}（r ＝ D の行）。
重い側が左（縁の前）：μ_j(X) = ρ_l + Δρ·κ_j(X)、κ_j(X) = −Σ_k r_k C2(X − j − k)、C2(z) = ∫^z s（鋭い：max(z,0)・B₂：∫cum_B₂）。
質量が正 ⇔ ρ_l + Δρ·min κ > 0 ⇔ ρ_h/ρ_l − 1 < 1/|min κ|。D の主張：CCD −0.0259（B₂）・−0.169（鋭い）、陽な 6 次 −0.0255・−0.117、密度比 約 39。"""
import sys
import numpy as np
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices, PERIODIC
def ccd_row(K=60, n=256):
    D1 = np.asarray(ccd_matrices(n, 1.0, PERIODIC, PERIODIC)[0], float)[n // 2]
    return np.arange(-K, K + 1), np.array([D1[(n // 2 + k) % n] for k in range(-K, K + 1)])
def explicit6():
    ks = np.arange(-3, 4); d = {1: 0.75, 2: -0.15, 3: 1 / 60}
    return ks, np.array([0.0 if k == 0 else (d[abs(k)] if k > 0 else -d[abs(k)]) for k in ks])
def cum_b2(z):
    z = np.asarray(z, float)
    return np.where(z <= -1.5, 0.0, np.where(z <= -0.5, (z + 1.5) ** 3 / 6, np.where(z <= 0.5, 1 / 6 + 0.75 * (z + 0.5) - (z ** 3 + 0.125) / 3, np.where(z <= 1.5, 1 - (1.5 - z) ** 3 / 6, 1.0))))
ZZ = np.linspace(-3.0, 80.0, 830001); CC = cum_b2(ZZ)
C2G = np.concatenate([[0.0], np.cumsum(0.5 * (CC[1:] + CC[:-1]) * np.diff(ZZ))])
def C2(z, kind):
    z = np.asarray(z, float)
    if kind == "sharp": return np.maximum(z, 0.0)
    return np.where(z <= ZZ[0], 0.0, np.interp(np.minimum(z, ZZ[-1]), ZZ, C2G))
def kappa(ks, r, kind, X):
    return np.array([-(r * C2(x - ks, kind)).sum() for x in X])
X = np.linspace(-6.0, 6.0, 2401)       # 縁の位置（セルの中心 j = 0 の周り。j の違いは X の平行移動）
print("核 κ_j(X) の最小・最大（重い側が左＝質量が増える側の縁。κ: 0 → 1）")
for name, (ks, r) in (("CCD(ライブラリ 周期 D₁)", ccd_row()), ("陽な 6 次", explicit6())):
    for kind in ("B2", "sharp"):
        k = kappa(ks, r, kind, X)
        print("  %-24s %-6s 最小 %+.4f 最大 %+.4f → 質量が正になる密度比 ρ_h/ρ_l < %.1f（1 − 最大 側：%.1f）" % (name, kind, k.min(), k.max(), 1 + 1 / abs(k.min()), 1 + 1 / max(k.max() - 1, 1e-12)))
