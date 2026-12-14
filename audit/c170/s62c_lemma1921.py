"""D 順 192 補題 192-1 の独立の確かめ：6 点の基・窓 ±3 / ±4・S = a v₂ᵀ − v₂ aᵀ で m₃,m₄,m₅（と m₆）を各時刻に 0 に。制約・m̄₀..m̄₂・界面の位置についての連なり。
使い方：python s62c_lemma1921.py <窓 ±> <kmax:5|6>"""
import sys, numpy as np
import s55_dist as D
R = int(sys.argv[1]); kmax = int(sys.argv[2]); N = 64; D.RHO_H = 1000.0; sc = (D.RHO_H - 1.0) * D.U
def mk(zero):
    m = D.Model(N, 0.5, "6pt", dband=True, dflux=True); m.wcells = R
    if zero: m.zeromom = list(range(3, kmax + 1))
    return m
def mom(m, t, edge):
    h = m.h; K, mu, dmu, mex, info, Kb = m.K(t, diag=True)
    xe = m.edges(t)[edge]; W, d = m.window(xe); yc = d / h
    tau = (K @ yc ** 2)[W] - (0.5 * dmu * yc ** 2 - 2 * D.U / h * mu * yc)[W]
    return np.array([(yc[W] ** k * tau).sum() for k in range(0, 7)]) / sc, K, mu, dmu, W, yc
m0, m1 = mk(False), mk(True); h = m0.h
ts = np.linspace(0.0301 * h, 1.0301 * h, 161)[:-1]
for edge in (0, 1):
    A0 = []; A1 = []; dk = []; cons = []
    for t in ts:
        a, K0, mu, dmu, W, yc = mom(m0, t, edge); b, K1, *_ = mom(m1, t, edge)
        A0.append(a); A1.append(b)
        dk.append(np.abs(0.5 * (K1 + K1.T)).max() / sc)
        one = np.ones(N); cons.append((np.abs(K1.sum(0) - K0.sum(0)).max() / sc, np.abs((K1 - K0) @ one).max() / sc, np.abs((K1 - K0) @ yc).max() / sc))
    A0 = np.array(A0); A1 = np.array(A1)
    print("縁 %d：窓 ±%d・m_k を 0 にする k = 3..%d" % (edge, R, kmax))
    print("   S なし  時間平均 m0..m6：", " ".join("%+.2e" % v for v in A0.mean(0)))
    print("   S あり  時間平均 m0..m6：", " ".join("%+.2e" % v for v in A1.mean(0)))
    print("   S あり  各時刻 max|m_k|（k=0..6）：", " ".join("%.1e" % v for v in np.abs(A1).max(0)))
    print("   S なし  各時刻 max|m_k|（k=0..6）：", " ".join("%.1e" % v for v in np.abs(A0).max(0)))
    print("   max|sym(K)|＝%.1e　S の足しで変わる 列和・K1・Ky の最大＝%.1e %.1e %.1e" % (max(dk), max(c[0] for c in cons), max(c[1] for c in cons), max(c[2] for c in cons)))
# 界面の位置についての連なり：縁が 4 セル進む間、K の変化量（t の細かい刻み）。窓が替わる時刻（縁が節点の中間を通る時）の跳び
ts2 = np.linspace(0.0, 4.0 * h, 4001) + 0.0101 * h
for name, m in (("S なし", m0), ("S あり", m1)):
    Ks = np.array([m.K(t)[0] for t in ts2]); dK = np.abs(np.diff(Ks, axis=0)).reshape(len(ts2) - 1, -1).max(1) / sc
    idx = np.argsort(dK)[::-1][:6]; med = np.median(dK)
    print("%s：隣り合う時刻（Δt = h/1000）の max|ΔK|/sc：中央値 %.2e、最大 %.2e（時刻 index %s）、最大の 8 個のうち大きい跳び（> 100×中央値）の数 %d" % (name, med, dK.max(), sorted(idx.tolist()), int((dK > 100 * med).sum())))
