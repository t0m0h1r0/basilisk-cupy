import sys, numpy as np
import s55_dist as D
N = 64; D.RHO_H = 1000.0; sc = (D.RHO_H - 1.0) * D.U
def mk(zero):
    m = D.Model(N, 0.5, "6pt", dband=True, dflux=True); m.wcells = 3
    if zero: m.zeromom = [3, 4, 5]
    return m
h = 1.0 / N
# 縁の位置が節点の中間を通る時刻：x_edge = N/8+phi... 後ろの縁 xb = (N/8 + .5)h + t：t = k h/2 の倍数（節点の中間 = (i+½)h）
xb0 = (N / 8 + 0.5) * h
for name, zero in (("S なし", False), ("S あり", True)):
    m = mk(zero)
    # 縁が (i+1/2)h → xb0 = (8.5) h：既に中間。次の通過は t = h の整数倍
    t0 = 1.0 * h
    for eps in (1e-3, 1e-5, 1e-7):
        K1 = m.K(t0 - eps * h)[0]; K2 = m.K(t0 + eps * h)[0]
        print("%s：t = h ± %.0e h：max|K(+) − K(−)|/sc = %.3e" % (name, eps, np.abs(K2 - K1).max() / sc))
m0, m1 = mk(False), mk(True)
for eps in (1e-3, 1e-7):
    a = (m1.K(t0 + eps * h)[0] - m0.K(t0 + eps * h)[0]) - (m1.K(t0 - eps * h)[0] - m0.K(t0 - eps * h)[0])
    b = np.abs(m1.K(t0 + eps * h)[0] - m0.K(t0 + eps * h)[0]).max()
    print("S だけの跳び（S あり − S なし の差の差）：eps %.0e：max|ΔS|/sc＝%.3e（S 自身の大きさ %.3e）" % (eps, np.abs(a).max() / sc, b / sc))
