import math, sys
import numpy as np
import s55_dist as D, s58_fast as FST
# T1：密度比 1・N=128・位相 0.5：L∞ ÷ 2 sin(δ/2)
D.RHO_H = 1.0
N = 128; th = 2 * math.pi / N; times = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
m, out = FST.run_times_fast2(N, 0.5, times)
print("T1（密度比 1・N=128・位相 0.5）：")
ok1 = True; lin = []
for t in times:
    u, mu, xb = out[t]; e = np.abs(u - np.sin(2 * math.pi * (m.x - t))).max()
    delta = N * t * (th - (8 * math.sin(th) - math.sin(2 * th)) / 6)
    r = e / (2 * math.sin(delta / 2)); lin.append(e); ok1 &= (0.99 <= r <= 1.001)
    print("  t=%g：L∞ %.6e 式 2sin(δ/2) %.6e 比 %.5f" % (t, e, 2 * math.sin(delta / 2), r))
sl = [math.log2(lin[i + 1] / lin[i]) for i in range(len(lin) - 1)]
print("  時刻の指数（隣の対）：", " ".join("%.3f" % x for x in sl), "→ T1 %s" % ("通る" if ok1 else "外れ"))
# T3：t=1/8・N=128・ρ=1e3：L∞
D.RHO_H = 1000.0
ref = {0.2: 3.0554e-02, 0.5: 2.9731e-02, 0.8: 2.7687e-02}; ok3 = True
for phi, r0 in ref.items():
    m, out = FST.run_times_fast2(128, phi, [0.125]); u, mu, xb = out[0.125]; e = np.abs(u - np.sin(2 * math.pi * (m.x - 0.125))).max()
    ok3 &= abs(e / r0 - 1) <= 1e-3; print("T3 phi=%.1f：L∞ %.4e（s55 の %.4e）相対差 %.1e" % (phi, e, r0, abs(e / r0 - 1)))
print("T3 %s" % ("通る" if ok3 else "外れ"))
# T2：許容 1e-10 と 1e-12、N=128・位相 0.5・時刻 ≤ 1/2
a = FST.run_times_fast2(128, 0.5, [0.125, 0.25, 0.5], rtol=1e-10)[1]; b = FST.run_times_fast2(128, 0.5, [0.125, 0.25, 0.5], rtol=1e-12, atol=1e-14)[1]
ok2 = True
for t in (0.125, 0.25, 0.5):
    ex = np.sin(2 * math.pi * (FST.Fast2(128, 0.5, "4pt").x - t)); ua, mua, _ = a[t]; ub, mub, _ = b[t]
    ma = math.sqrt(np.sum(mua * (ua - ex) ** 2) / np.sum(mua * ex * ex)); mb = math.sqrt(np.sum(mub * (ub - ex) ** 2) / np.sum(mub * ex * ex))
    ok2 &= abs(ma / mb - 1) <= 1e-6; print("T2 t=%g：質量のノルム %.6e と %.6e 相対差 %.1e" % (t, ma, mb, abs(ma / mb - 1)))
print("T2 %s" % ("通る" if ok2 else "外れ"))
