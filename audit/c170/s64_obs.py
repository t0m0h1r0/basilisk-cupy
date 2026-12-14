"""結果を見た後の観測（語に使わない）：S6 と N6 の閉じ方の大きさ、時間平均の m_k（k=0..9）。N = 128・位相 0.5・縁が 1 セル進む間の 100 点。"""
import numpy as np, s64_fast6 as F, s55_dist as D
D.RHO_H = 1000.0; sc = 999.0
N = 128; h = 1.0 / N; ts = np.linspace(0.0301 * h, 1.0301 * h, 101)[:-1]
mS = F.Fast6(N, 0.5, "6pt", (3, 4, 5, 6), 3); mN = F.Fast6(N, 0.5, "6pt", (), 3)
def moms(m, t, edge, km=9):
    A, K, mu, dmu = m.Ks(t); xe = m.edges(t)[edge]; W, d = m.window(xe); yc = d / h
    tau = (K @ yc ** 2)[W] - (0.5 * dmu * yc ** 2 - 2 * D.U / h * mu * yc)[W]
    return np.array([(yc[W] ** k * tau).sum() for k in range(km + 1)]) / sc, K, W
a = {k: [] for k in ("S", "N")}; nrm = []
for t in ts:
    for name, m in (("S", mS), ("N", mN)):
        mm, K, W = moms(m, t, 0); a[name].append(mm)
        if name == "S":
            _, K0, _ = moms(mN, t, 0); nrm.append((np.linalg.norm((K - K0).toarray()[np.ix_(W, W)]), np.linalg.norm(K0.toarray()[np.ix_(W, W)])))
for name in ("S", "N"):
    x = np.array(a[name]); print(name, "時間平均 m0..m9：", " ".join("%+.2e" % v for v in x.mean(0)), "\n  max|m_k|：", " ".join("%.1e" % v for v in np.abs(x).max(0)))
nr = np.array(nrm); print("‖S‖_F / ‖Z+基‖_F（窓の中）の最大・中央値：%.2f・%.2f、‖S‖_F の最大 %.2e（sc で割る前）" % ((nr[:, 0] / nr[:, 1]).max(), np.median(nr[:, 0] / nr[:, 1]), nr[:, 0].max() / sc))
